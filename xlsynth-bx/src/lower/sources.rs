// SPDX-License-Identifier: Apache-2.0

//! Resolve checked BX spans as IR nodes are built. XLS positions contain only
//! a start location, so the catalog also saves the full expression range.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use xlsynth_pir::source_map::SourceRange;
use xlsynth_pir::{BuilderError, ir};

use crate::ast::{SourceFile, SourceSpan};
use crate::check::CheckedModule;

/// One source snapshot's XLS file number and byte offset of each line.
struct FileIndex {
    id: usize,
    path: String,
    line_starts: Vec<usize>,
}

impl FileIndex {
    fn locate(&self, byte: usize) -> (usize, usize) {
        let line = self.line_starts.partition_point(|&start| start <= byte) - 1;
        (line, byte - self.line_starts[line])
    }
}

/// Files and distinct ranges recorded during one BX lowering.
#[derive(Default)]
pub(super) struct SourceCatalog {
    files: BTreeMap<PathBuf, FileIndex>,
    ranges: BTreeMap<(usize, usize, usize), SourceRange>,
}

fn path(source: &SourceFile) -> &Path {
    source
        .path
        .as_deref()
        .unwrap_or_else(|| Path::new("<input>"))
}

impl SourceCatalog {
    /// Reserve file numbers before linking DSLX or building any BX nodes.
    pub(super) fn register_files(
        &mut self,
        module: &CheckedModule,
        package: &mut ir::Package,
    ) -> Result<(), String> {
        // Undeclared numbers used by linked IR must remain unresolved.
        let occupied: BTreeSet<_> = package
            .file_table
            .id_to_path
            .keys()
            .copied()
            .chain(crate::import_link::referenced_file_ids(package))
            .collect();
        let mut available = (0..=usize::MAX).filter(|id| !occupied.contains(id));
        let sources = module
            .blocks
            .iter()
            .filter(|b| b.origins.is_some())
            .filter_map(|b| b.source.as_ref())
            .chain(
                module
                    .functions
                    .iter()
                    .filter(|f| f.origins.is_some())
                    .filter_map(|f| f.source.as_ref()),
            );
        for source in sources {
            let path = path(source);
            if self.files.contains_key(path) {
                continue;
            }
            let id = available.next().ok_or("file id overflow")?;
            let name = path.to_string_lossy().into_owned();
            package.file_table.id_to_path.insert(id, name.clone());
            let mut line_starts = vec![0];
            line_starts.extend(source.text.match_indices('\n').map(|(i, _)| i + 1));
            self.files.insert(
                path.to_owned(),
                FileIndex {
                    id,
                    path: name,
                    line_starts,
                },
            );
        }
        Ok(())
    }

    /// Record a range once and return its zero-based XLS position.
    pub(super) fn position(
        &mut self,
        source: &SourceFile,
        span: SourceSpan,
    ) -> Result<ir::Pos, BuilderError> {
        let file = self
            .files
            .get(path(source))
            .ok_or_else(|| BuilderError::InvalidOperation("unregistered BX source file".into()))?;
        let expression = source.text.get(span.start..span.end).ok_or_else(|| {
            BuilderError::InvalidOperation(format!("invalid source range in {}", file.path))
        })?;
        let (line, column) = file.locate(span.start);
        self.ranges
            .entry((file.id, span.start, span.end))
            .or_insert_with(|| {
                let (end_line, end_column) = file.locate(span.end);
                SourceRange {
                    file: file.path.clone(),
                    line: line + 1,
                    column: column + 1,
                    end_line: end_line + 1,
                    end_column: end_column + 1,
                    start_byte: span.start,
                    end_byte: span.end,
                    expression: expression.into(),
                }
            });
        Ok(ir::Pos {
            fileno: file.id,
            lineno: line,
            colno: column,
        })
    }

    pub(super) fn into_ranges(self) -> Vec<SourceRange> {
        let mut ranges: Vec<_> = self.ranges.into_values().collect();
        ranges.sort();
        ranges
    }
}
