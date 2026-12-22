// SPDX-License-Identifier: Apache-2.0

//! Present the frontend's source index as UTF-16 ranges, document symbols and
//! Markdown hovers for one immutable editor snapshot.

use std::ops::Range;
use std::path::PathBuf;

use lsp_types::{Position, Range as LspRange, SymbolKind};
use serde_json::{Value, json};

use super::index::{DeclarationKind, EditorBinding, EditorIndex};
use super::position_reader;

/// Token IDs address both the parser's byte spans and their LSP ranges.
pub(super) struct Source {
    pub path: PathBuf,
    pub index: EditorIndex,
    text: String,
    ranges: Vec<LspRange>,
}

impl Source {
    /// Translate token offsets in a single pass over the document.
    pub fn parse(path: PathBuf, text: String) -> Option<Self> {
        let index = EditorIndex::parse(&text, &path).ok()?;
        let ranges = {
            let mut position = position_reader(&text);
            index
                .locations
                .tokens
                .iter()
                .map(|span| LspRange::new(position(span.start), position(span.end)))
                .collect()
        };
        Some(Self {
            path,
            index,
            text,
            ranges,
        })
    }

    pub fn word(&self, i: usize) -> &str {
        self.index.word(&self.text, i)
    }

    pub fn binding(&self, i: usize) -> Option<EditorBinding<'_>> {
        self.index.binding(&self.text, i)
    }

    pub fn type_name(&self, id: usize) -> Option<usize> {
        self.index.type_name(&self.text, id)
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
        (position < self.ranges[i].end && self.index.is_identifier(&self.text, i)).then_some(i)
    }

    pub fn occurrences<'a>(&'a self, name: &'a str) -> impl Iterator<Item = usize> + 'a {
        (0..self.ranges.len()).filter(move |&i| self.word(i) == name)
    }

    /// Declaration ranges include bodies. Selection ranges cover only names.
    pub fn document_symbols(&self) -> Value {
        let entry = |id: usize| {
            let def = &self.index.locations.declarations[&id];
            json!({
                "name": self.index.declaration_name(&self.text, id),
                "kind": lsp_kind(self.index.kind(id)),
                "range": self.range(def.extent.clone()),
                "selectionRange": self.range(id..id+1)
            })
        };
        let mut symbols = Vec::new();
        for (&id, def) in &self.index.locations.declarations {
            if def.parent.is_some() || self.index.kind(id) == DeclarationKind::Local {
                continue;
            }
            let mut symbol = entry(id);
            let children: Vec<_> = self
                .index
                .locations
                .declarations
                .range(def.extent.clone())
                .filter(|&(&child_id, child)| {
                    child.parent == Some(id) && self.index.kind(child_id) != DeclarationKind::Local
                })
                .map(|(&i, _)| entry(i))
                .collect();
            if !children.is_empty() {
                symbol["children"] = Value::Array(children);
            }
            symbols.push(symbol);
        }
        Value::Array(symbols)
    }

    /// Show the declaration as written, followed by any adjacent documentation.
    pub fn hover(&self, id: usize) -> Option<String> {
        let symbol = self.index.locations.declarations.get(&id)?;
        let start = symbol.extent.start;
        let span = self.index.locations.span(start..symbol.signature_end);
        let signature = &self.text[span.start..span.end];
        let mut lines = signature.lines();
        let mut header = lines.by_ref().take(12).collect::<Vec<_>>().join("\n");
        if lines.next().is_some() {
            header.push_str("\n…");
        }
        let fence =
            "`".repeat(3.max(header.split(|c| c != '`').map(str::len).max().unwrap_or(0) + 1));
        let mut content = format!("{fence}bx\n{header}\n{fence}");
        if let Some(comment) = &symbol.leading_comment
            && !comment.text.is_empty()
        {
            content.push_str("\n\n");
            content.push_str(&comment.text);
        }
        Some(content)
    }
}

fn lsp_kind(kind: DeclarationKind) -> SymbolKind {
    match kind {
        DeclarationKind::Function | DeclarationKind::Test => SymbolKind::FUNCTION,
        DeclarationKind::Method => SymbolKind::METHOD,
        DeclarationKind::Impl => SymbolKind::OBJECT,
        DeclarationKind::Struct => SymbolKind::STRUCT,
        DeclarationKind::Enum => SymbolKind::ENUM,
        DeclarationKind::TypeAlias => SymbolKind::CLASS,
        DeclarationKind::Constant => SymbolKind::CONSTANT,
        DeclarationKind::Field => SymbolKind::FIELD,
        DeclarationKind::EnumMember => SymbolKind::ENUM_MEMBER,
        DeclarationKind::Local => SymbolKind::VARIABLE,
    }
}
