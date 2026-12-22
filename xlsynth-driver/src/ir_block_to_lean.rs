// SPDX-License-Identifier: Apache-2.0

//! File and CLI adaptation for the library-owned Lean block translation.
//!
//! Input validation and model generation finish before any output is opened.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use clap::ArgMatches;
use xlsynth_lean::block;
use xlsynth_pir::ir_parser::Parser;

/// Select shared block names for either project exporter.
pub(crate) fn block_name_arg() -> clap::Arg {
    clap::Arg::new("block-name")
        .long("block-name")
        .value_name("SYMBOL=NAME")
        .action(clap::ArgAction::Append)
        .requires("project-dir")
        .help("Name a concrete linked block in the shared project (repeatable)")
}

pub(crate) fn project_names(matches: &ArgMatches) -> Result<BTreeMap<String, String>> {
    let mut names = BTreeMap::new();
    for entry in matches
        .get_many::<String>("block-name")
        .into_iter()
        .flatten()
    {
        let (symbol, name) = entry
            .split_once('=')
            .with_context(|| format!("expected --block-name SYMBOL=NAME, got '{entry}'"))?;
        ensure!(
            names.insert(symbol.to_owned(), name.to_owned()).is_none(),
            "multiple --block-name values for '{symbol}'"
        );
    }
    Ok(names)
}

/// Write a single physical model or add a hierarchy to a shared Lean project.
///
/// Parse and verify the entire package with PIR before selecting the block.
/// A selection or emission error also leaves an existing output file untouched.
pub fn handle(matches: &ArgMatches) -> Result<()> {
    let input_path = matches
        .get_one::<String>("input_file")
        .expect("clap requires an input file");
    let input = std::fs::read_to_string(input_path)
        .with_context(|| format!("failed to read block IR file '{input_path}'"))?;
    let top = matches.get_one::<String>("top").map(String::as_str);
    let package = Parser::new(&input)
        .parse_and_validate_package()
        .context("typed PIR package parse/validation")?;
    let selected = block::select_block(&package, top)?;
    if let Some(root) = matches.get_one::<PathBuf>("project-dir") {
        let names = project_names(matches)?;
        block::emit_project_as(&package, selected, &names)?.write_shared(root)
    } else {
        let text = block::emit(&package, selected)?;
        if let Some(path) = matches.get_one::<String>("output") {
            std::fs::write(path, text)
                .with_context(|| format!("failed to write generated Lean file '{path}'"))
        } else {
            std::io::stdout()
                .lock()
                .write_all(text.as_bytes())
                .context("failed to write generated Lean to stdout")
        }
    }
}
