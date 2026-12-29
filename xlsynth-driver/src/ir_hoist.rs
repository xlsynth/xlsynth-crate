// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::{Arg, ArgMatches, Command, value_parser};
use prost::Message;
use prost_reflect::{DescriptorPool, DynamicMessage};
use xlsynth_pir::block_hoist::{HoistSpec, PortBinding, hoist_paths};
use xlsynth_pir::ir_parser::Parser;

use crate::common::{ir_output_args, parse_ir_format, select_block_top};

mod proto {
    include!(concat!(env!("OUT_DIR"), "/xlsynth.hoist.rs"));
}

/// Define the package-to-package hoisting command.
pub fn command() -> Command {
    Command::new("ir-hoist")
        .about("Hoist named instances from a block IR package")
        .after_help(
            r#"Paths start at the input top. Each step matches all replicas of that source_name.
Bind each non-clock instance_port once. Set hoisted_port to create a named
logic port, even for a feedthrough. Set external: true to wire in the wrapper
without adding a logic port. All hoisted pins on a net must agree on this choice.
Set emit_block to share one generated implementation across the listed paths.
Omit it to supply the implementation externally.

Example hoists.textproto
hoists {
  instance_paths: "red"
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "red_result" }
}"#,
        )
        .args(ir_output_args())
        .arg(
            Arg::new("input")
                .value_name("BLOCK_IR")
                .value_parser(value_parser!(PathBuf))
                .required(true)
                .help("PIR package with named block instantiations"),
        )
        .arg(
            Arg::new("top")
                .long("top")
                .value_name("BLOCK")
                .help("Override the package top or select a block in an unmarked package"),
        )
        .arg(
            Arg::new("logic-top")
                .long("logic-top")
                .required(true)
                .help("Module name for the remaining top-level logic"),
        )
        .arg(
            Arg::new("hoists")
                .long("hoists")
                .required(true)
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .help("xlsynth.hoist.HoistConfig in textproto or binary protobuf (.pb or .proto) format"),
        )
        .arg(
            Arg::new("output-dir")
                .long("output-dir")
                .required(true)
                .value_name("DIR")
                .value_parser(value_parser!(PathBuf))
                .help("Directory for manifest.json and one MODULE.block.ir file per emitted module"),
        )
}

/// Resolve the full set of hoists before exporting any module to XLS.
pub fn run(matches: &ArgMatches) -> Result<()> {
    let input = matches.get_one::<PathBuf>("input").unwrap();
    let spec = matches.get_one::<PathBuf>("hoists").unwrap();
    let logic_top = matches.get_one::<String>("logic-top").unwrap();
    let directory = matches.get_one::<PathBuf>("output-dir").unwrap();
    let contents =
        fs::read(spec).with_context(|| format!("reading hoists from '{}'", spec.display()))?;
    let hoists = parse_hoists(spec, &contents)
        .with_context(|| format!("parsing hoists from '{}'", spec.display()))?;
    let ir = fs::read_to_string(input).with_context(|| format!("reading '{}'", input.display()))?;
    let package = Parser::new(&ir)
        .parse_and_verify_package()
        .with_context(|| format!("parsing block IR from '{}'", input.display()))?;
    let top = select_block_top(&package, matches.get_one::<String>("top"))?;
    let (modules, manifest) = hoist_paths(&package, top, logic_top, &hoists)
        .with_context(|| format!("applying hoists from '{}'", spec.display()))?;

    // Check the entire output set first, including links back to either input.
    for name in modules
        .keys()
        .map(|name| format!("{name}.block.ir"))
        .chain(std::iter::once("manifest.json".to_owned()))
    {
        let output = directory.join(name);
        if output.try_exists()? {
            for source in [input, spec] {
                ensure!(
                    !same_file::is_same_file(source, &output)?,
                    "output '{}' would overwrite an input",
                    output.display()
                );
            }
        }
    }
    fs::create_dir_all(directory).with_context(|| format!("creating '{}'", directory.display()))?;
    let write = |name: &str, contents: String| {
        let path = directory.join(name);
        fs::write(&path, contents).with_context(|| format!("writing '{}'", path.display()))
    };
    let format = parse_ir_format(matches);
    for (name, package) in modules {
        write(&format!("{name}.block.ir"), package.into_ir(format)?)?;
    }
    write(
        "manifest.json",
        serde_json::to_string_pretty(&manifest)? + "\n",
    )
}

/// Decode both formats using the same schema and reject ambiguous bindings.
fn parse_hoists(path: &Path, contents: &[u8]) -> Result<Vec<HoistSpec>> {
    use proto::port_binding::Connection;

    let config = match path.extension().and_then(|ext| ext.to_str()) {
        Some("pb" | "proto") => proto::HoistConfig::decode(contents)?,
        _ => {
            let pool = DescriptorPool::decode(
                include_bytes!(concat!(env!("OUT_DIR"), "/hoist.bin")).as_slice(),
            )?;
            let descriptor = pool
                .get_message_by_name("xlsynth.hoist.HoistConfig")
                .context("missing HoistConfig descriptor")?;
            DynamicMessage::parse_text_format(descriptor, std::str::from_utf8(contents)?)?
                .transcode_to()?
        }
    };
    let mut specs = Vec::with_capacity(config.hoists.len());
    for (i, hoist) in config.hoists.into_iter().enumerate() {
        let mut ports = BTreeMap::new();
        for port in hoist.ports {
            let pin = port.instance_port;
            ensure!(
                !pin.is_empty(),
                "hoists[{i}] requires a nonempty instance_port"
            );
            let binding = match port.connection {
                Some(Connection::HoistedPort(name)) => {
                    ensure!(
                        !name.is_empty(),
                        "hoists[{i}] has an empty hoisted_port for '{pin}'"
                    );
                    PortBinding::Hoisted(name)
                }
                Some(Connection::External(true)) => PortBinding::External,
                Some(Connection::External(false)) | None => {
                    bail!("hoists[{i}] requires hoisted_port or external: true for '{pin}'")
                }
            };
            ensure!(
                !ports.contains_key(&pin),
                "duplicate instance_port '{pin}' in hoists[{i}]"
            );
            ports.insert(pin, binding);
        }
        specs.push(HoistSpec {
            instance_paths: hoist.instance_paths,
            emit_block: hoist.emit_block,
            ports,
        });
    }
    Ok(specs)
}
