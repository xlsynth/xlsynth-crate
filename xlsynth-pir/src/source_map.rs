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
}

/// Resolves standard XLS positions against a catalog from the same compilation.
/// A start position can denote more than one expression range.
pub struct SourceIndex<'a> {
    ranges: HashMap<(&'a str, usize, usize), Vec<usize>>,
}
impl<'a> SourceIndex<'a> {
    pub fn new(catalog: &'a [SourceRange]) -> Self {
        let mut ranges: HashMap<_, Vec<_>> = HashMap::new();
        for (i, s) in catalog.iter().enumerate() {
            let (Some(line), Some(col)) = (s.line.checked_sub(1), s.column.checked_sub(1)) else {
                continue;
            };
            ranges
                .entry((s.file.as_str(), line, col))
                .or_default()
                .push(i);
        }
        Self { ranges }
    }

    pub fn resolve(&self, files: &FileTable, node: &Node) -> Vec<usize> {
        let mut ids = Vec::new();
        for pos in node.pos.iter().flatten() {
            if let Some(file) = files.id_to_path.get(&pos.fileno)
                && let Some(matches) = self.ranges.get(&(file.as_str(), pos.lineno, pos.colno))
            {
                ids.extend_from_slice(matches);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}
