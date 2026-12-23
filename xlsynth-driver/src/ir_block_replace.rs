// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::{Arg, ArgMatches, Command, value_parser};
use xlsynth_pir::block_replace::{Implementation, Replacement, replace_instances};

use crate::common::{parse_ir_format, select_block_top, write_stdout};
use crate::ir_block_spec;
use crate::ir_block_spec::xlsynth::replace::{ReplaceConfig, replacement};

/// Define the in-place block replacement command.
pub fn command() -> Command {
    ir_block_spec::command("ir-block-replace")
        .about("Replace named block instantiations and write the resulting package to stdout")
        .arg(
            Arg::new("spec")
                .long("spec")
                .required(true)
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .help("xlsynth.replace.ReplaceConfig in textproto or binary protobuf (.pb or .proto) format"),
        )
        .after_help(
            r#"Paths match contiguous named instances anywhere under the selected top.
A scope anchors the first step at each use of that BX block declaration.
Each step matches all replicas of that source_name. Set replacement_block to
a block in the input package, or external_module to supply an RTL module
while keeping the original model for evaluation.

Example replace.textproto
replacements {
  targets { scope { block_name: "channel" } path: ["step", "bias"] }
  replacement_block: "fast_bias"
}"#,
        )
}

/// Verify the entire rewrite and the requested emission format before writing.
pub fn run(matches: &ArgMatches) -> Result<()> {
    let spec = matches.get_one::<PathBuf>("spec").unwrap();
    let replacements = parse_replacements(spec)
        .with_context(|| format!("parsing replacements from '{}'", spec.display()))?;
    let package = ir_block_spec::read_package(matches.get_one::<PathBuf>("input").unwrap())?;
    let top = select_block_top(&package, matches.get_one::<String>("top"))?;
    let output = replace_instances(&package, top, &replacements)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("applying replacements from '{}'", spec.display()))?;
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
