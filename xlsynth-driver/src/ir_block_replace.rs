// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Arg, ArgAction, ArgGroup, ArgMatches, Command, value_parser};
use xlsynth_pir::block_replace::{Implementation, Replacement, replace_instances};
use xlsynth_pir::instance_path::ScopedInstancePath;

use crate::common::{parse_ir_format, select_block_top, write_stdout};
use crate::ir_block_spec;
use crate::ir_block_spec::proto::{ReplaceConfig, replacement};

/// Define the in-place block replacement command.
pub fn command() -> Command {
    ir_block_spec::command("ir-block-replace")
        .about("Replace named block instantiations and write the resulting package to stdout")
        .arg(
            Arg::new("target")
                .long("target")
                .action(ArgAction::Append)
                .value_name("[BLOCK/]INSTANCE[.CHILD...]")
                .value_parser(value_parser!(ScopedInstancePath))
                .required_unless_present("spec")
                .requires("implementation")
                .help("Instance path to replace. Repeat for multiple targets of one implementation"),
        )
        .arg(
            Arg::new("replacement-block")
                .long("replacement-block")
                .value_name("BLOCK")
                .help("Use a block in the input package for evaluation and RTL"),
        )
        .arg(
            Arg::new("external-module")
                .long("external-module")
                .value_name("MODULE")
                .help("Emit an external RTL module and keep the original model for evaluation"),
        )
        .group(
            ArgGroup::new("implementation").args(["replacement-block", "external-module"]),
        )
        .arg(
            Arg::new("spec")
                .long("spec")
                .conflicts_with_all(["target", "implementation"])
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .help("xlsynth.block_transforms.ReplaceConfig in textproto or binary protobuf (.pb or .proto) format"),
        )
        .after_help(
            r#"Paths match contiguous named instances anywhere under the selected top.
A scope anchors the first step at each use of the exact PIR block name.
Each step matches all replicas of that source_name.

Examples with one implementation
  xlsynth-driver ir-block-replace design.ir --target=channel/step.bias --replacement-block=fast_bias
  xlsynth-driver ir-block-replace design.ir --target=bias --external-module=BiasCell

Use --spec instead of the flags to apply multiple rules in one pass.
Example replace.textproto
replacements {
  targets { scope: "channel" path: ["step", "bias"] }
  replacement_block: "fast_bias"
}"#,
        )
}

/// Verify the entire rewrite and the requested emission format before writing.
pub fn run(matches: &ArgMatches) -> Result<()> {
    let spec = matches.get_one::<PathBuf>("spec");
    let replacements = if let Some(path) = spec {
        parse_replacements(path)
            .with_context(|| format!("parsing replacements from '{}'", path.display()))?
    } else {
        let targets = matches
            .get_many::<ScopedInstancePath>("target")
            .expect("inline replacements require --target")
            .cloned()
            .collect();
        let implementation = match matches.get_one::<String>("replacement-block") {
            Some(block) => Implementation::Block(block.clone()),
            None => Implementation::ExternalModule(
                matches
                    .get_one::<String>("external-module")
                    .expect("an implementation is required")
                    .clone(),
            ),
        };
        vec![Replacement {
            targets,
            implementation,
        }]
    };
    let package = ir_block_spec::read_package(matches.get_one::<PathBuf>("input").unwrap())?;
    let top = select_block_top(&package, matches.get_one::<String>("top"))?;
    let output = replace_instances(&package, top, &replacements)
        .map_err(anyhow::Error::msg)
        .with_context(|| match spec {
            Some(path) => format!("applying replacements from '{}'", path.display()),
            None => "applying replacements".to_owned(),
        })?;
    write_stdout(&output.into_ir(parse_ir_format(matches))?);
    Ok(())
}

/// Require exactly one implementation per rule.
fn parse_replacements(path: &Path) -> Result<Vec<Replacement>> {
    let config: ReplaceConfig = ir_block_spec::read_config(path)?;
    let mut specs = Vec::with_capacity(config.replacements.len());
    for (i, rule) in config.replacements.into_iter().enumerate() {
        let implementation = match rule.implementation {
            Some(replacement::Implementation::ReplacementBlock(block)) => {
                Implementation::Block(block)
            }
            Some(replacement::Implementation::ExternalModule(module)) => {
                Implementation::ExternalModule(module)
            }
            None => bail!("replacements[{i}] requires replacement_block or external_module"),
        };
        specs.push(Replacement {
            targets: rule
                .targets
                .into_iter()
                .map(ir_block_spec::target)
                .collect(),
            implementation,
        });
    }
    Ok(specs)
}
