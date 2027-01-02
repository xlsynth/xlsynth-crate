// SPDX-License-Identifier: Apache-2.0

//! Present the frontend's source index in editor coordinates. Document symbols,
//! folds and selections share the same declaration boundaries.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use lsp_types::{
    FoldingRange, FoldingRangeKind, Position, Range as LspRange, SelectionRange, SymbolKind,
};
use serde_json::{Value, json};
use xlsynth_bx::{BindingSource, DeclarationForm, DeclarationRef, SourceBindings, SourceFile};

use super::position_reader;

/// Share a lazy navigation index with background reference searches.
pub(super) struct SourceSnapshot {
    input: BindingSource,
    source: OnceLock<Arc<Source>>,
}

impl SourceSnapshot {
    pub fn new(input: BindingSource) -> Self {
        Self {
            input,
            source: OnceLock::new(),
        }
    }

    pub fn source(&self, path: &Path, text: &str) -> Arc<Source> {
        let source = self
            .source
            .get_or_init(|| Arc::new(Source::new(path.to_owned(), self.input.bindings(text))));
        Arc::clone(source)
    }
}

/// Token IDs address both the parser's byte spans and their LSP ranges.
pub(super) struct Source {
    pub path: PathBuf,
    bindings: SourceBindings,
    ranges: Vec<LspRange>,
    end: Position,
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
        let bindings = SourceBindings::parse(&path, text).ok()?;
        Some(Self::new(path, bindings))
    }

    /// Translate token offsets in a single pass over the document.
    fn new(path: PathBuf, bindings: SourceBindings) -> Self {
        let (ranges, end) = {
            let mut position = position_reader(bindings.text());
            let ranges = bindings
                .token_spans()
                .iter()
                .map(|span| LspRange::new(position(span.start), position(span.end)))
                .collect();
            (ranges, position(bindings.text().len()))
        };
        Self {
            path,
            bindings,
            ranges,
            end,
        }
    }

    pub fn token_range(&self, token: usize) -> LspRange {
        self.ranges[token]
    }

    /// Inlay hints belong to the viewport containing their insertion point,
    /// even when the name itself starts before the requested range.
    pub fn token_ends_in(&self, range: LspRange) -> Range<usize> {
        let before = |position| self.ranges.partition_point(|token| token.end < position);
        before(range.start)..before(range.end)
    }

    /// Byte interval containing exactly the token starts in the viewport.
    pub fn start_offsets_in(&self, range: LspRange) -> Range<usize> {
        let offset = |position| {
            let i = self.ranges.partition_point(|token| token.start < position);
            self.bindings
                .token_spans()
                .get(i)
                .map_or(self.bindings.text().len(), |span| span.start)
        };
        offset(range.start)..offset(range.end)
    }

    /// Reuse the token's cached UTF-16 position rather than rescan the text.
    pub fn token_start(&self, offset: usize) -> Option<Position> {
        let i = self
            .bindings
            .token_spans()
            .binary_search_by_key(&offset, |span| span.start)
            .ok()?;
        Some(self.ranges[i].start)
    }

    fn range(&self, span: Range<usize>) -> LspRange {
        LspRange::new(self.ranges[span.start].start, self.ranges[span.end - 1].end)
    }

    /// Return the identifier under the cursor, excluding comments and gaps.
    pub fn at(&self, position: Position) -> Option<usize> {
        containing(&self.ranges, position).filter(|&i| self.bindings.name_for_token(i).is_some())
    }

    /// Fold whole lines of each written declaration and its leading comment.
    pub fn folding_ranges(&self) -> Vec<FoldingRange> {
        let mut folds = Vec::new();
        let mut fold = |start_line, end_line, kind| {
            if start_line < end_line {
                folds.push(FoldingRange {
                    start_line,
                    end_line,
                    kind,
                    ..FoldingRange::default()
                });
            }
        };
        // Comments are byte spans between tokens. Visit them in source order
        // so one position reader suffices for the whole document.
        let mut position = position_reader(self.bindings.text());
        for item in self.bindings.items() {
            for decl in std::iter::once(item).chain(item.children()) {
                if let Some(comment) = decl.leading_comment() {
                    fold(
                        position(comment.span.start).line,
                        position(comment.span.end).line,
                        Some(FoldingRangeKind::Comment),
                    );
                }
                let extent = decl.extent();
                let range = self.range(extent.clone());
                let mut end = range.end.line;
                // A field or variant's extent excludes its trailing comma.
                // Keep the last line visible only if more code follows.
                let mut next = extent.end;
                if next < self.ranges.len()
                    && self.bindings.locations().word(self.bindings.text(), next) == ","
                {
                    next += 1;
                }
                if let Some(next) = self.ranges.get(next)
                    && next.start.line == end
                {
                    end = end.saturating_sub(1);
                }
                fold(range.start.line, end, None);
            }
        }
        // If a member starts on its parent's first line, keep the outer fold.
        folds.dedup_by_key(|fold| fold.start_line);
        folds
    }

    /// Expand from a token to the enclosing member, item and whole buffer.
    /// Search each level independently so whitespace still selects its owner.
    pub fn selection_ranges(&self, positions: &[Position]) -> Vec<SelectionRange> {
        let mut items = Vec::new();
        let mut members = Vec::new();
        for item in self.bindings.items() {
            items.push(self.range(item.extent()));
            members.extend(item.children().map(|child| self.range(child.extent())));
        }
        positions
            .iter()
            .map(|&position| {
                // A stale position still needs a result in the current buffer.
                let position = position.min(self.end);
                let mut selection = SelectionRange {
                    range: LspRange::new(Position::default(), self.end),
                    parent: None,
                };
                for ranges in [&items, &members, &self.ranges] {
                    if let Some(i) = containing(ranges, position)
                        && ranges[i] != selection.range
                    {
                        selection = SelectionRange {
                            range: ranges[i],
                            parent: Some(Box::new(selection)),
                        };
                    }
                }
                selection
            })
            .collect()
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
            "selectionRange": self.token_range(id)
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

/// Find the range under the cursor in a disjoint, source-ordered list.
fn containing(ranges: &[LspRange], position: Position) -> Option<usize> {
    let i = ranges.partition_point(|range| range.end <= position);
    (ranges.get(i)?.start <= position).then_some(i)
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
    fn member_folds_include_trailing_commas_but_not_the_next_member() {
        let text = r#"struct Word {
    value:
        u8,
    flag:
        bool, extra: bool,
}"#;
        let file = Source::parse("word.bx".into(), text.into()).unwrap();
        assert_eq!(
            json!(file.folding_ranges()),
            json!([{"startLine": 0, "endLine": 5}, {"startLine": 1, "endLine": 2}])
        );
    }

    #[test]
    fn line_folds_preserve_the_next_header_and_prefer_the_outer_item() {
        let text = r#"struct Word {
    value: u8,
} impl Word { fn get(self) -> u8 {
    self.value
}
}"#;
        let file = Source::parse("word.bx".into(), text.into()).unwrap();
        assert_eq!(
            json!(file.folding_ranges()),
            json!([{"startLine": 0, "endLine": 1}, {"startLine": 2, "endLine": 5}])
        );
    }

    #[test]
    fn navigation_builds_the_snapshot_once_even_after_errors() {
        let path = Path::new("root.bx");
        for text in [
            "fn f() -> u8 { u8:1 }",
            "fn f() -> u8 { true }",
            "fn f() -> u8 { u8:1 } fn unfinished(",
        ] {
            let check = analyze_source(text, path, &ImportOptions::default(), &BTreeMap::new())
                .into_binding_sources_with(SourceSnapshot::new);
            let snapshot = check.sources.root.expect("navigable prefix");
            assert!(snapshot.source.get().is_none());
            let file = snapshot.source(path, text);
            assert!(file.bindings.global("f").is_some());
            assert!(Arc::ptr_eq(&file, &snapshot.source(path, text)));
        }
    }
}
