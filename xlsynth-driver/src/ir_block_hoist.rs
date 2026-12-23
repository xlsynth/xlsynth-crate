// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use clap::{Arg, ArgMatches, Command, value_parser};
use xlsynth_pir::block_hoist::{HoistSpec, PortBinding, hoist_paths};

use crate::common::{parse_ir_format, select_block_top};
use crate::ir_block_spec;
use crate::ir_block_spec::proto::{HoistConfig, port_binding::Connection};

/// Define the package-to-package hoisting command.
pub fn command() -> Command {
    ir_block_spec::command("ir-block-hoist")
        .about("Hoist named instances from a block IR package")
        .after_help(
            r#"Paths match contiguous named instances anywhere under the selected top.
A scope anchors the first step at each use of the exact PIR block name.
Each hoist takes one target, including all replicas of that source path.
Use separate hoists for distinct paths within the same emitted module.
Bind each non-clock instance_port once. Set hoisted_port to create a named
logic port, even for a feedthrough. Set external: true to wire in the wrapper
without adding a logic port. All hoisted pins on a net must agree on this choice.
Set the same emit_block on multiple hoists to share an implementation.
Omit it to supply the implementation externally.

Example hoists.textproto
hoists {
  target { path: ["red"] }
  ports { instance_port: "x" external: true }
  ports { instance_port: "out" hoisted_port: "red_result" }
}"#,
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
                .help("xlsynth.block_transforms.HoistConfig in textproto or binary protobuf (.pb or .proto) format"),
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
    let hoists =
        parse_hoists(spec).with_context(|| format!("parsing hoists from '{}'", spec.display()))?;
    let package = ir_block_spec::read_package(input)?;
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

fn parse_hoists(path: &Path) -> Result<Vec<HoistSpec>> {
    let config: HoistConfig = ir_block_spec::read_config(path)?;
    let mut specs = Vec::with_capacity(config.hoists.len());
    for (i, hoist) in config.hoists.into_iter().enumerate() {
        let target = hoist
            .target
            .with_context(|| format!("hoists[{i}] missing target"))?;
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
            target: ir_block_spec::target(target),
            emit_block: hoist.emit_block,
            ports,
        });
    }
    Ok(specs)
}
