// SPDX-License-Identifier: Apache-2.0

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use xlsynth_pir::ir::{FileTable, Node, NodePayload, Pos, Type};
use xlsynth_pir::source_map::{SourceIndex, SourceRange};

/// Independently generated file declarations, source ranges, and node
/// positions.
#[derive(Arbitrary, Debug)]
struct Input {
    files: Vec<(u8, u8)>,
    ranges: Vec<(u8, u8, u8, u8)>,
    positions: Vec<(u8, u8, u8)>,
}

fuzz_target!(|input: Input| {
    // A small coordinate space makes collisions, aliases, and missing entries
    // common.
    let mut files = FileTable::new();
    for (number, name) in input.files.into_iter().take(32) {
        files
            .id_to_path
            .insert((number % 4).into(), format!("file{}", name % 4));
    }
    let catalog: Vec<_> = input
        .ranges
        .into_iter()
        .take(32)
        .map(|(number, name, line, column)| SourceRange {
            file_number: (number % 4).into(),
            file: format!("file{}", name % 4),
            line: (line % 5).into(),
            column: (column % 5).into(),
            end_line: 0,
            end_column: 0,
            start_byte: 0,
            end_byte: 0,
            expression: String::new(),
        })
        .collect();
    let positions: Vec<_> = input
        .positions
        .into_iter()
        .take(32)
        .map(|(number, line, column)| Pos {
            fileno: (number % 4).into(),
            lineno: (line % 4).into(),
            colno: (column % 4).into(),
        })
        .collect();
    let node = Node {
        text_id: 1,
        name: None,
        ty: Type::Bits(1),
        payload: NodePayload::Param,
        pos: Some(positions),
    };

    // Scan the catalog directly: report every matching range once, in catalog
    // order.
    let expected: Vec<_> = catalog
        .iter()
        .enumerate()
        .filter_map(|(id, range)| {
            node.pos
                .iter()
                .flatten()
                .any(|pos| {
                    range.file_number == pos.fileno
                        && files.id_to_path.get(&pos.fileno) == Some(&range.file)
                        && range.line == pos.lineno + 1
                        && range.column == pos.colno + 1
                })
                .then_some(id)
        })
        .collect();
    assert_eq!(SourceIndex::new(&catalog).resolve(&files, &node), expected);
});
