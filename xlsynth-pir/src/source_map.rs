// SPDX-License-Identifier: Apache-2.0

//! Source ranges shared by frontends and consumers of XLS node positions.

use std::collections::HashMap;

use crate::ir::{FileTable, Node};

/// Half-open range in a source snapshot. Lines and UTF-8 byte columns are
/// one-based.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct SourceRange {
    pub file: String,
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub expression: String,
    /// File number in the XLS package produced with this catalog.
    pub file_number: usize,
}

/// Resolves standard XLS positions against a catalog from the same compilation.
/// A start position can denote more than one expression range.
pub struct SourceIndex<'a> {
    catalog: &'a [SourceRange],
    ranges: HashMap<(usize, usize, usize), Vec<usize>>,
}
impl<'a> SourceIndex<'a> {
    pub fn new(catalog: &'a [SourceRange]) -> Self {
        let mut ranges: HashMap<_, Vec<_>> = HashMap::new();
        for (i, s) in catalog.iter().enumerate() {
            let (Some(line), Some(col)) = (s.line.checked_sub(1), s.column.checked_sub(1)) else {
                continue;
            };
            ranges
                .entry((s.file_number, line, col))
                .or_default()
                .push(i);
        }
        Self { catalog, ranges }
    }

    pub fn resolve(&self, files: &FileTable, node: &Node) -> Vec<usize> {
        let mut ids = Vec::new();
        for pos in node.pos.iter().flatten() {
            if let Some(file) = files.id_to_path.get(&pos.fileno)
                && let Some(matches) = self.ranges.get(&(pos.fileno, pos.lineno, pos.colno))
            {
                ids.extend(
                    matches
                        .iter()
                        .copied()
                        .filter(|&id| self.catalog[id].file == *file),
                );
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{NodePayload, Pos, Type};

    #[test]
    fn same_path_at_different_file_numbers_does_not_match() {
        let range = SourceRange {
            file_number: 8,
            file: "design.bx".into(),
            line: 1,
            column: 1,
            end_line: 1,
            end_column: 2,
            start_byte: 0,
            end_byte: 1,
            expression: "x".into(),
        };
        let mut files = FileTable::new();
        files.id_to_path.insert(7, "design.bx".into());
        files.id_to_path.insert(8, "design.bx".into());
        let mut node = Node {
            text_id: 1,
            name: None,
            ty: Type::Bits(1),
            payload: NodePayload::Param,
            pos: Some(vec![Pos {
                fileno: 7,
                lineno: 0,
                colno: 0,
            }]),
        };
        let catalog = [range];
        let index = SourceIndex::new(&catalog);
        assert!(index.resolve(&files, &node).is_empty());
        node.pos.as_mut().unwrap()[0].fileno = 8;
        assert_eq!(index.resolve(&files, &node), [0]);
    }
}
