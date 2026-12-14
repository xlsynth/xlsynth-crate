// SPDX-License-Identifier: Apache-2.0

use crate::common::{emit_ir, ir_output_error, parse_ir_format};
use clap::ArgMatches;
use xlsynth_pir::{ir, ir_parser::Parser};

/// Implements the "ir-round-trip" subcommand: parse IR and write it back to
/// stdout.
pub fn handle_ir_round_trip(matches: &ArgMatches) {
    let ir_path = std::path::Path::new(matches.get_one::<String>("ir_input_file").unwrap());
    let strip_pos = matches
        .get_one::<String>("strip_pos_attrs")
        .map(|s| s == "true")
        .unwrap_or(false);
    let ir_text = std::fs::read_to_string(ir_path).expect("read IR input should succeed");

    let mut parser = Parser::new(&ir_text);
    if parser.starts_with_package() {
        let mut pkg = parser
            .parse_package()
            .unwrap_or_else(|e| ir_output_error(e));
        if strip_pos {
            pkg.file_table = ir::FileTable::new();
            for member in &mut pkg.members {
                for n in &mut member.graph_mut().nodes {
                    n.pos = None;
                }
            }
        }
        print!("{}", emit_ir(matches, &pkg));
    } else {
        // Treat as a standalone block (allowing outer attributes).
        let (mut block, is_top) = parser
            .parse_block_with_top()
            .unwrap_or_else(|e| ir_output_error(e));
        if strip_pos {
            for n in block.nodes.iter_mut() {
                n.pos = None;
            }
        }
        let block_text = block
            .emit_ir(parse_ir_format(matches), is_top)
            .unwrap_or_else(|e| ir_output_error(e));
        print!("{}", block_text);
    }
}
