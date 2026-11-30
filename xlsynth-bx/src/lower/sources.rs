// SPDX-License-Identifier: Apache-2.0

//! Record BX ranges and allocate XLS file numbers as nodes are built.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use xlsynth_pir::source_map::SourceRange;
use xlsynth_pir::{BuilderError, ir};

use super::SourceTracking;
use crate::ast::{SourceFile, SourceSpan};

/// An XLS file number and the byte offset of each line in the source.
struct FileIndex {
    id: usize,
    line_starts: Vec<usize>,
}

impl FileIndex {
    fn locate(&self, byte: usize) -> (usize, usize) {
        let line = self.line_starts.partition_point(|&start| start <= byte) - 1;
        (line, byte - self.line_starts[line])
    }
}

/// Source files and distinct BX ranges collected during lowering.
#[derive(Default)]
pub(super) struct SourceCatalog {
    files: BTreeMap<PathBuf, FileIndex>,
    ranges: Option<BTreeMap<(usize, usize, usize), SourceRange>>,
    occupied: BTreeSet<usize>,
    next_file: usize,
}

impl SourceCatalog {
    pub(super) fn new(tracking: SourceTracking) -> Self {
        Self {
            ranges: (tracking == SourceTracking::Ranges).then(BTreeMap::new),
            ..Self::default()
        }
    }

    /// Preserve even undeclared file numbers referenced by linked IR.
    pub(super) fn reserve_linked_files(&mut self, package: &ir::Package) {
        self.occupied
            .extend(package.file_table.id_to_path.keys().copied());
        self.occupied
            .extend(crate::import_link::referenced_file_ids(package));
    }

    /// Allocate a file number on first use and optionally retain the full
    /// range.
    pub(super) fn position(
        &mut self,
        table: &mut ir::FileTable,
        source: &SourceFile,
        span: SourceSpan,
    ) -> Result<ir::Pos, BuilderError> {
        let path = source
            .path
            .as_deref()
            .unwrap_or_else(|| Path::new("<input>"));
        let expression = source.text.get(span.start..span.end).ok_or_else(|| {
            BuilderError::InvalidOperation(format!("invalid source range in {}", path.display()))
        })?;
        if !self.files.contains_key(path) {
            while !self.occupied.insert(self.next_file) {
                self.next_file = self
                    .next_file
                    .checked_add(1)
                    .ok_or_else(|| BuilderError::InvalidOperation("file id overflow".into()))?;
            }
            let id = self.next_file;
            table
                .id_to_path
                .insert(id, path.to_string_lossy().into_owned());
            let mut line_starts = vec![0];
            line_starts.extend(source.text.match_indices('\n').map(|(i, _)| i + 1));
            self.files
                .insert(path.to_owned(), FileIndex { id, line_starts });
        }
        let file = &self.files[path];
        let (line, column) = file.locate(span.start);
        if let Some(ranges) = &mut self.ranges {
            ranges
                .entry((file.id, span.start, span.end))
                .or_insert_with(|| {
                    let (end_line, end_column) = file.locate(span.end);
                    SourceRange {
                        file_number: file.id,
                        file: path.to_string_lossy().into_owned(),
                        line: line + 1,
                        column: column + 1,
                        end_line: end_line + 1,
                        end_column: end_column + 1,
                        start_byte: span.start,
                        end_byte: span.end,
                        expression: expression.into(),
                    }
                });
        }
        Ok(ir::Pos {
            fileno: file.id,
            lineno: line,
            colno: column,
        })
    }

    pub(super) fn into_ranges(self) -> Vec<SourceRange> {
        let mut ranges: Vec<_> = self.ranges.unwrap_or_default().into_values().collect();
        ranges.sort();
        ranges
    }
}
