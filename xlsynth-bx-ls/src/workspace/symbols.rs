// SPDX-License-Identifier: Apache-2.0

//! Present the frontend's source index as UTF-16 ranges, document symbols and
//! Markdown hovers for one immutable editor snapshot.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use lsp_types::{Position, Range as LspRange, SymbolKind};
use serde_json::{Value, json};
use xlsynth_bx::ast::{Located, LocationError, Module};
use xlsynth_bx::{
    DeclarationForm, DeclarationRef, SourceBindings, SourceFile, parse_dslx_outline_with_locations,
    parse_module_with_locations,
};

use super::position_reader;

/// A BX parse shared with background reference searches. Construct its
/// navigation index only if a request needs this particular snapshot.
pub(super) struct SourceSnapshot {
    parsed: Result<Located<Module>, LocationError>,
    source: OnceLock<Option<Arc<Source>>>,
}

impl SourceSnapshot {
    pub fn new(parsed: Result<Located<Module>, LocationError>) -> Self {
        Self {
            parsed,
            source: OnceLock::new(),
        }
    }

    pub fn owns(&self, file: &Arc<Source>) -> bool {
        matches!(self.source.get(), Some(Some(source)) if Arc::ptr_eq(source, file))
    }

    pub fn source(&self, path: &Path, text: &str) -> Option<Arc<Source>> {
        self.source
            .get_or_init(|| {
                let bindings = SourceBindings::from_bx(text, &self.parsed).ok()?;
                Some(Arc::new(Source::new(path.to_owned(), bindings)))
            })
            .clone()
    }
}

/// Token IDs address both the parser's byte spans and their LSP ranges.
pub(super) struct Source {
    pub path: PathBuf,
    bindings: SourceBindings,
    ranges: Vec<LspRange>,
}

impl SourceFile for Source {
    fn path(&self) -> &Path {
        &self.path
    }

    fn bindings(&self) -> &SourceBindings {
        &self.bindings
    }
}

impl Source {
    /// Parse a file not already available in a checked BX snapshot.
    pub fn parse(path: PathBuf, text: String) -> Option<Self> {
        let bindings = if path.extension().is_some_and(|e| e == "x") {
            let parsed = parse_dslx_outline_with_locations(&text);
            SourceBindings::from_dslx(text, &parsed)
        } else {
            let parsed = parse_module_with_locations(&text);
            SourceBindings::from_bx(text, &parsed)
        }
        .ok()?;
        Some(Self::new(path, bindings))
    }

    /// Translate token offsets in a single pass over the document.
    fn new(path: PathBuf, bindings: SourceBindings) -> Self {
        let ranges = {
            let mut position = position_reader(bindings.text());
            bindings
                .locations()
                .tokens
                .iter()
                .map(|span| LspRange::new(position(span.start), position(span.end)))
                .collect()
        };
        Self {
            path,
            bindings,
            ranges,
        }
    }

    pub fn text(&self) -> &str {
        self.bindings.text()
    }

    pub fn range(&self, span: Range<usize>) -> LspRange {
        LspRange::new(self.ranges[span.start].start, self.ranges[span.end - 1].end)
    }

    /// Return the identifier under the cursor, excluding comments and gaps.
    pub fn at(&self, position: Position) -> Option<usize> {
        let i = self
            .ranges
            .partition_point(|range| range.start <= position)
            .checked_sub(1)?;
        (position < self.ranges[i].end && self.bindings.name_for_token(i).is_some()).then_some(i)
    }

    /// Declaration ranges include bodies. Selection ranges cover only names.
    fn symbol(&self, decl: DeclarationRef<'_>) -> Value {
        let name = decl.name();
        let id = name.name_token();
        let label = if let Some(target) = decl.impl_target() {
            format!("impl {}", target.text())
        } else if let Some(head) = decl.qualifier() {
            format!("{}::{}", head.text(), name.text())
        } else {
            name.text().to_owned()
        };
        json!({
            "name": label,
            "kind": lsp_kind(decl.form()),
            "range": self.range(decl.extent()),
            "selectionRange": self.range(id..id+1)
        })
    }

    /// Render each written impl separately, with its own methods.
    pub fn document_symbols(&self) -> Value {
        let mut symbols = Vec::new();
        for item in self.bindings.items() {
            let mut symbol = self.symbol(item);
            let children: Vec<_> = item.children().map(|child| self.symbol(child)).collect();
            if !children.is_empty() {
                symbol["children"] = Value::Array(children);
            }
            symbols.push(symbol);
        }
        Value::Array(symbols)
    }
}

/// Show the declaration as written, followed by any adjacent documentation.
pub(super) fn hover(decl: DeclarationRef<'_>) -> String {
    let signature = decl.signature();
    let mut lines = signature.lines();
    let mut header = lines.by_ref().take(12).collect::<Vec<_>>().join("\n");
    if lines.next().is_some() {
        header.push_str("\n…");
    }
    let fence = "`".repeat(3.max(header.split(|c| c != '`').map(str::len).max().unwrap_or(0) + 1));
    let mut content = format!("{fence}bx\n{header}\n{fence}");
    if let Some(comment) = decl.leading_comment()
        && !comment.text.is_empty()
    {
        content.push_str("\n\n");
        content.push_str(&comment.text);
    }
    content
}

fn lsp_kind(form: DeclarationForm) -> SymbolKind {
    match form {
        DeclarationForm::Function
        | DeclarationForm::Block
        | DeclarationForm::Extern
        | DeclarationForm::Test
        | DeclarationForm::Quickcheck
        | DeclarationForm::Invariant => SymbolKind::FUNCTION,
        DeclarationForm::Method => SymbolKind::METHOD,
        DeclarationForm::Impl => SymbolKind::OBJECT,
        DeclarationForm::Struct => SymbolKind::STRUCT,
        DeclarationForm::Enum => SymbolKind::ENUM,
        DeclarationForm::TypeAlias => SymbolKind::CLASS,
        DeclarationForm::Constant => SymbolKind::CONSTANT,
        DeclarationForm::Field => SymbolKind::FIELD,
        DeclarationForm::Variant => SymbolKind::ENUM_MEMBER,
        DeclarationForm::Binding => SymbolKind::VARIABLE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use xlsynth_bx::{ImportOptions, analyze_source};

    #[test]
    fn navigation_reuses_the_checked_source_map_even_after_errors() {
        let path = Path::new("root.bx");
        for text in [
            "fn f() -> u8 { u8:1 }",
            "fn f() -> u8 { true }",
            "fn f() -> u8 { u8:1 } fn unfinished(",
        ] {
            let check = analyze_source(text, path, &ImportOptions::default(), &BTreeMap::new());
            let locations = match &check.parsed {
                Ok(tree) => Arc::clone(&tree.locations),
                Err(error) => Arc::clone(error.locations.as_ref().expect("partial parse")),
            };
            let snapshot = SourceSnapshot::new(check.parsed);
            let file = snapshot.source(path, text).expect("navigable prefix");
            assert!(Arc::ptr_eq(&locations, file.bindings.locations()));
            assert!(Arc::ptr_eq(&file, &snapshot.source(path, text).unwrap()));
        }
    }
}
