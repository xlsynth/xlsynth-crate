// SPDX-License-Identifier: Apache-2.0

//! Turn checked BX spans into standard XLS positions. The JSON catalog
//! keeps the end and the source text for each start recorded in the IR.

use crate::ast::{BodyOrigins, SourceSpan, StatementOrigin};
use crate::check::CheckedModule;
use std::collections::{BTreeMap, BTreeSet};
use xlsynth_pir::ir;

fn statement_positions(
    statements: &[StatementOrigin<SourceSpan>],
    position: &mut impl FnMut(SourceSpan) -> Result<ir::Pos, String>,
) -> Result<Vec<StatementOrigin<ir::Pos>>, String> {
    statements
        .iter()
        .map(|s| {
            Ok(StatementOrigin {
                location: position(s.location)?,
                body: statement_positions(&s.body, position)?,
            })
        })
        .collect()
}

/// Index the source once per file, including across block specializations.
pub(super) fn body_positions(
    module: &CheckedModule,
    package: &mut ir::Package,
    catalog: &mut BTreeSet<ir::SourceRange>,
) -> Result<BTreeMap<String, BodyOrigins<ir::Pos>>, String> {
    // A linked package may reference file numbers with no file declaration.
    // Reserving those numbers keeps its unknown locations unknown.
    let occupied: BTreeSet<_> = package
        .file_table
        .id_to_path
        .keys()
        .copied()
        .chain(crate::import_link::referenced_file_ids(package))
        .collect();
    let mut available = (0..=usize::MAX).filter(|id| !occupied.contains(id));
    let mut indices = BTreeMap::new();
    let mut recorded = BTreeSet::new();
    let mut result = BTreeMap::new();
    for (name, source, origins) in module
        .blocks
        .iter()
        .map(|b| (&b.name, &b.source, &b.origins))
        .chain(
            module
                .functions
                .iter()
                .map(|f| (&f.name, &f.source, &f.origins)),
        )
    {
        let (Some(src), Some(origins)) = (source, origins) else {
            continue;
        };
        let file = src
            .path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "<input>".into());
        if !indices.contains_key(&file) {
            let id = available.next().ok_or("file id overflow")?;
            package.file_table.id_to_path.insert(id, file.clone());
            let mut starts = vec![0];
            starts.extend(src.text.match_indices('\n').map(|(i, _)| i + 1));
            indices.insert(file.clone(), (id, starts));
        }
        let (fileno, starts) = &indices[&file];
        let locate = |byte| {
            let line = starts.partition_point(|&start| start <= byte);
            (line, byte - starts[line - 1] + 1)
        };
        let mut position = |span: SourceSpan| -> Result<ir::Pos, String> {
            let expression = src
                .text
                .get(span.start..span.end)
                .ok_or_else(|| format!("invalid source range in {file} for {name}"))?;
            let (line, column) = locate(span.start);
            if recorded.insert((*fileno, span.start, span.end)) {
                let (end_line, end_column) = locate(span.end);
                catalog.insert(ir::SourceRange {
                    file: file.clone(),
                    line,
                    column,
                    end_line,
                    end_column,
                    start_byte: span.start,
                    end_byte: span.end,
                    expression: expression.into(),
                });
            }
            Ok(ir::Pos {
                fileno: *fileno,
                lineno: line - 1,
                colno: column - 1,
            })
        };
        let positions = BodyOrigins {
            params: origins
                .params
                .iter()
                .copied()
                .map(&mut position)
                .collect::<Result<_, _>>()?,
            statements: statement_positions(&origins.statements, &mut position)?,
            output: position(origins.output)?,
        };
        result.insert(name.clone(), positions);
    }
    Ok(result)
}
