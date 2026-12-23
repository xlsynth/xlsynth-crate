// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

use anyhow::{Result, anyhow};
use clap::{Arg, ArgMatches, Command, value_parser};
use xlsynth_pir::block_cycles::legalize_block_wiring;
use xlsynth_pir::ir_parser::parse_path_to_package;

use crate::common::{emit_ir, ir_output_args, select_block_top, write_stdout};

/// Define the explicit lowering step for whole-node consumers.
pub fn command() -> Command {
    Command::new("block-legalize")
        .about("Flatten a block hierarchy and resolve false cycles through bit wiring")
        .args(ir_output_args())
        .arg(
            Arg::new("input")
                .value_name("BLOCK_IR")
                .value_parser(value_parser!(PathBuf))
                .required(true),
        )
        .arg(
            Arg::new("top")
                .long("top")
                .value_name("BLOCK")
                .help("Select a block, overriding the package top"),
        )
}

/// Write the legalized block and its function dependencies to stdout.
pub fn run(matches: &ArgMatches) -> Result<()> {
    let path = matches.get_one::<PathBuf>("input").expect("required input");
    let package = parse_path_to_package(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    let top = select_block_top(&package, matches.get_one::<String>("top"))?;
    let legalized = legalize_block_wiring(&package, top).map_err(anyhow::Error::msg)?;
    write_stdout(&emit_ir(matches, legalized));
    Ok(())
}
