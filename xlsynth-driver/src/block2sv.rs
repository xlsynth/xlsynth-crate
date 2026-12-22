// SPDX-License-Identifier: Apache-2.0

use std::io::Write;

use anyhow::Context;
use clap::ArgMatches;
use xlsynth_codegen::{
    BlockCodegenOptions, Layout, emit_system_verilog, inline_invokes_for_codegen_with_limit,
};
use xlsynth_pir::ir_parser::Parser;

/// An explicit RTL export has an expansion budget only when the caller sets
/// one.
fn max_rtl_expansion_nodes(matches: &ArgMatches) -> usize {
    matches
        .get_one::<usize>("max-rtl-expansion-nodes")
        .copied()
        .unwrap_or(usize::MAX)
}

/// Parses package-form block IR and emits its selected block as SystemVerilog.
pub fn handle_block2sv(matches: &ArgMatches) -> anyhow::Result<()> {
    let input_path = matches
        .get_one::<String>("input_file")
        .expect("clap requires an input file");
    let input = std::fs::read_to_string(input_path)
        .with_context(|| format!("failed to read block IR file '{input_path}'"))?;
    let package = Parser::new(&input)
        .parse_package()
        .map_err(|error| anyhow::anyhow!("failed to parse block IR: {error}"))?;

    let mut options = BlockCodegenOptions::default();
    options.top = matches.get_one::<String>("top").cloned();
    options.module_name = matches.get_one::<String>("module_name").cloned();
    options.layout = match matches
        .get_one::<String>("layout")
        .expect("clap supplies a layout default")
        .as_str()
    {
        "none" => Layout::None,
        "pipeline" => Layout::Pipeline,
        _ => unreachable!("clap validates the layout value"),
    };

    if let Some(value) = matches.get_one::<bool>("array_index_bounds_checking") {
        options.array_index_bounds_checking = *value;
    }
    if let Some(value) = matches.get_one::<bool>("separate_lines") {
        options.separate_lines = *value;
    }
    if let Some(value) = matches.get_one::<usize>("max_inline_depth") {
        options.max_inline_depth = *value;
    }
    if let Some(value) = matches.get_one::<bool>("emit_sv_types") {
        options.emit_sv_types = *value;
    }
    if let Some(value) = matches.get_one::<bool>("emit_asserts") {
        options.emit_asserts = *value;
    }
    if let Some(path) = matches.get_one::<String>("register_codegen_options") {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read register codegen options '{path}'"))?;
        options.register_codegen_options = Some(
            toml::from_str(&text)
                .with_context(|| format!("failed to parse register codegen options '{path}'"))?,
        );
    }

    let package = inline_invokes_for_codegen_with_limit(
        package,
        options.top.as_deref(),
        max_rtl_expansion_nodes(matches),
    )?;
    let output = if let Some(dest) = matches.get_one::<String>("source-map-out") {
        let sources = matches
            .get_one::<String>("source-map-in")
            .map(|path| {
                let bytes = std::fs::read(path)
                    .with_context(|| format!("failed to read source catalog '{path}'"))?;
                serde_json::from_slice(&bytes)
                    .with_context(|| format!("invalid source catalog '{path}'"))
            })
            .transpose()?
            .unwrap_or_default();
        let (output, report) =
            xlsynth_codegen::emit_system_verilog_with_sources(&package, &options, sources)?;
        std::fs::write(dest, serde_json::to_vec_pretty(&report)?)
            .with_context(|| format!("failed to write SV source map '{dest}'"))?;
        output
    } else {
        emit_system_verilog(&package, &options)?
    };
    let stdout = std::io::stdout();
    let mut stdout = stdout.lock();
    stdout.write_all(output.system_verilog.as_bytes())?;
    if !output.system_verilog.ends_with('\n') {
        stdout.write_all(b"\n")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::max_rtl_expansion_nodes;
    use crate::common::max_rtl_expansion_nodes_arg;
    use clap::Command;

    #[test]
    fn block2sv_has_no_implicit_expansion_limit() -> Result<(), clap::Error> {
        let matches = Command::new("block2sv")
            .arg(max_rtl_expansion_nodes_arg(None))
            .try_get_matches_from(["block2sv"])?;
        assert_eq!(max_rtl_expansion_nodes(&matches), usize::MAX);
        Ok(())
    }
}
