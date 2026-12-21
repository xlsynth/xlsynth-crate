// SPDX-License-Identifier: Apache-2.0

//! An editor may ask about a declaration while its body is incomplete. Index
//! the frontend's significant tokens and retain source slices for hovers.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::PathBuf;

use lsp_types::{Position, Range as LspRange, SymbolKind};
use xlsynth_bx::{EditorImport, EditorIndex, ast::SourceSpan};

use super::positions_at;

/// All indices refer to tokens in the declaring source.
pub(super) struct Symbol {
    pub kind: SymbolKind,
    pub extent: Range<usize>,
    pub parent: Option<usize>,
    pub ty: Option<usize>,
    pub public: bool,
    signature_end: usize,
}

/// One immutable source snapshot, including its lexical scopes.
pub(super) struct Source {
    pub path: PathBuf,
    pub imports: BTreeMap<String, EditorImport>,
    pub use_leaves: BTreeSet<usize>,
    pub symbols: BTreeMap<usize, Symbol>,
    pub globals: BTreeMap<String, usize>,
    pub pairs: BTreeMap<usize, usize>,
    pub tokens: Vec<SourceSpan>,
    text: String,
    positions: BTreeMap<usize, Position>,
    locals: BTreeMap<String, Vec<(Range<usize>, usize)>>,
}

impl Source {
    pub fn new(path: PathBuf, text: String, index: EditorIndex) -> Self {
        let offsets: BTreeSet<_> = index.tokens.iter().flat_map(|s| [s.start, s.end]).collect();
        let positions = positions_at(&text, offsets);
        let mut file = Self {
            path,
            text,
            positions,
            imports: index.imports,
            use_leaves: BTreeSet::new(),
            tokens: index.tokens,
            pairs: BTreeMap::new(),
            globals: BTreeMap::new(),
            symbols: BTreeMap::new(),
            locals: BTreeMap::new(),
        };
        let mut stack = Vec::new();
        for i in 0..file.tokens.len() {
            match file.word(i) {
                "(" | "[" | "{" => stack.push(i),
                ")" | "]" | "}" => {
                    if let Some(open) = stack.pop() {
                        file.pairs.insert(open, i);
                        file.pairs.insert(i, open);
                    }
                }
                _ => { /* Only delimiter pairs affect nesting. */ }
            }
        }
        file.declarations();
        file
    }

    pub fn word(&self, i: usize) -> &str {
        self.tokens
            .get(i)
            .map_or("", |s| &self.text[s.start..s.end])
    }

    pub fn range(&self, span: Range<usize>) -> LspRange {
        LspRange::new(
            self.positions[&self.tokens[span.start].start],
            self.positions[&self.tokens[span.end - 1].end],
        )
    }

    pub fn at(&self, position: Position) -> Option<usize> {
        let i = self
            .tokens
            .partition_point(|t| self.positions[&t.start] <= position)
            .checked_sub(1)?;
        (identifier(self.word(i)) && position < self.positions[&self.tokens[i].end]).then_some(i)
    }

    pub fn local(&self, i: usize) -> Option<usize> {
        self.locals
            .get(self.word(i))?
            .iter()
            .rev()
            .find(|(scope, _)| scope.contains(&i))
            .map(|(_, id)| *id)
    }

    pub fn member(&self, owner: usize, name: &str) -> Option<usize> {
        self.symbols
            .range(self.symbols.get(&owner)?.extent.clone())
            .find(|&(i, def)| def.parent == Some(owner) && self.word(*i) == name)
            .map(|(&i, _)| i)
    }

    /// Skip paired syntax in expressions. Angle brackets only delimit
    /// parametrics in signatures, since comparisons are legal in bodies.
    fn find(&self, mut i: usize, end: usize, stops: &[&str], signature: bool) -> usize {
        let mut angles = 0usize;
        while i < end {
            let w = self.word(i);
            if angles == 0 && stops.contains(&w) {
                break;
            }
            if signature {
                match w {
                    "<" => angles += 1,
                    ">" => angles = angles.saturating_sub(1),
                    ">>" => angles = angles.saturating_sub(2),
                    _ => { /* Other tokens leave the angle depth unchanged. */ }
                }
            }
            i = self.pairs.get(&i).copied().unwrap_or(i).max(i) + 1;
        }
        i.min(end)
    }

    fn entries(&self, start: usize, end: usize) -> Vec<Range<usize>> {
        let mut entries = Vec::new();
        let mut i = start;
        while i < end {
            let next = self.find(i, end, &[","], true);
            if next > i && identifier(self.word(i)) {
                entries.push(i..next);
            }
            i = next + 1;
        }
        entries
    }

    /// Scope begins after the initializer, so the RHS of a shadowing
    /// binding can still refer to the previous declaration.
    fn bind(&mut self, i: usize, extent: Range<usize>, scope: Range<usize>, ty: Option<usize>) {
        if !identifier(self.word(i)) || self.word(i) == "_" {
            return;
        }
        self.locals
            .entry(self.word(i).to_owned())
            .or_default()
            .push((scope, i));
        self.symbols.insert(
            i,
            Symbol {
                kind: SymbolKind::VARIABLE,
                signature_end: extent.end,
                extent,
                parent: None,
                ty,
                public: false,
            },
        );
    }

    fn body(&mut self, start: usize, end: usize) {
        let mut scopes = vec![end];
        for i in start..end {
            let loop_var = matches!(self.word(i), "for" | "unroll_for!" | "unroll_map!");
            match self.word(i) {
                "{" => scopes.push(self.pairs.get(&i).copied().unwrap_or(end)),
                "}" => {
                    scopes.pop();
                }
                "let" | "reg" | "const" | "for" | "unroll_for!" | "unroll_map!" => {
                    let name = i + 1;
                    let last = self.pairs.get(&name).copied().unwrap_or(name);
                    if last < name || last >= end || matches!(self.word(name), "if" | "match") {
                        continue;
                    }
                    let limit = scopes.last().copied().unwrap_or(end);
                    let terminator = if loop_var { "{" } else { ";" };
                    let stop = self.find(last + 1, limit, &[terminator], false);
                    let until = if loop_var {
                        self.pairs.get(&stop).copied().unwrap_or(limit)
                    } else {
                        limit
                    };
                    let ty = (last == name && matches!(self.word(name + 1), ":" | "="))
                        .then_some(name + 2);
                    for id in name..=last {
                        self.bind(id, i..stop, stop + 1..until, ty);
                    }
                }
                _ => { /* Expression tokens introduce no local bindings. */ }
            }
        }
    }

    /// Top-level headers are sufficient for signatures and named return types.
    fn declarations(&mut self) {
        let n = self.tokens.len();
        let mut i = 0;
        while i + 1 < n {
            let kind = match self.word(i) {
                "fn" | "block" => SymbolKind::FUNCTION,
                "struct" => SymbolKind::STRUCT,
                "enum" => SymbolKind::ENUM,
                "type" => SymbolKind::CLASS,
                "const" => SymbolKind::CONSTANT,
                "use" => {
                    let end = self.find(i + 1, n, &[";"], false);
                    for leaf in i + 1..end {
                        if self.word(leaf + 1) != "::" && self.imports.contains_key(self.word(leaf))
                        {
                            self.use_leaves.insert(leaf);
                        }
                    }
                    i = end + 1;
                    continue;
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            let name = i + 1;
            if !identifier(self.word(name)) {
                i += 1;
                continue;
            }
            let mut start = i;
            while start > 0 && matches!(self.word(start - 1), "pub" | "extern") {
                start -= 1;
            }
            let public = self.word(start) == "pub";
            let mut cursor = name + 1;
            let mut params = Vec::new();
            if self.word(cursor) == "<" {
                let right = self.find(cursor + 1, n, &[">"], true);
                params.extend(self.entries(cursor + 1, right));
                cursor = (right + 1).min(n);
            }
            if kind == SymbolKind::FUNCTION
                && self.word(cursor) == "("
                && let Some(&right) = self.pairs.get(&cursor)
            {
                params.extend(self.entries(cursor + 1, right));
                cursor = right + 1;
            }
            let ty = matches!(self.word(cursor), "->" | "=").then_some(cursor + 1);
            let stops: &[&str] = if kind == SymbolKind::CONSTANT {
                &[";"]
            } else {
                &["{", ";"]
            };
            let body = self.find(cursor, n, stops, kind != SymbolKind::CONSTANT);
            let braced = self.word(body) == "{";
            let end = if braced {
                self.pairs.get(&body).copied().unwrap_or(n)
            } else {
                body
            };
            self.globals.insert(self.word(name).to_owned(), name);
            self.symbols.insert(
                name,
                Symbol {
                    kind,
                    extent: start..(end + 1).min(n),
                    signature_end: body,
                    parent: None,
                    ty,
                    public,
                },
            );
            for param in params {
                let p = param.start;
                let ty = (self.word(p + 1) == ":").then_some(p + 2);
                self.bind(p, param, p..end, ty);
            }
            if braced && matches!(kind, SymbolKind::STRUCT | SymbolKind::ENUM) {
                for field in self.entries(body + 1, end) {
                    let id = field.start;
                    let (kind, ty) = if kind == SymbolKind::STRUCT {
                        (SymbolKind::FIELD, Some(id + 2))
                    } else {
                        (SymbolKind::ENUM_MEMBER, None)
                    };
                    self.symbols.insert(
                        id,
                        Symbol {
                            kind,
                            signature_end: field.end,
                            extent: field,
                            parent: Some(name),
                            ty,
                            public,
                        },
                    );
                }
            } else if braced && kind == SymbolKind::FUNCTION {
                self.body(body + 1, end);
            }
            i = end + 1;
        }
    }

    pub fn hover(&self, id: usize) -> Option<String> {
        let symbol = self.symbols.get(&id)?;
        let start = symbol.extent.start;
        let signature =
            &self.text[self.tokens[start].start..self.tokens[symbol.signature_end - 1].end];
        let mut lines = signature.lines();
        let mut header = lines.by_ref().take(12).collect::<Vec<_>>().join("\n");
        if lines.next().is_some() {
            header.push_str("\n…");
        }
        let fence =
            "`".repeat(3.max(header.split(|c| c != '`').map(str::len).max().unwrap_or(0) + 1));
        let mut content = format!("{fence}bx\n{header}\n{fence}");
        let mut first = start;
        while first >= 3 && self.word(first - 1) == "]" {
            let Some(hash) = self
                .pairs
                .get(&(first - 1))
                .and_then(|open| open.checked_sub(1))
            else {
                break;
            };
            let gap = &self.text[self.tokens[first - 1].end..self.tokens[first].start];
            if self.word(hash) != "#" || gap.matches('\n').count() > 1 || !gap.trim().is_empty() {
                break;
            }
            first = hash;
        }
        let docs = documentation(&self.text[..self.tokens[first].start]);
        if !docs.is_empty() {
            content.push_str("\n\n");
            content.push_str(&docs);
        }
        Some(content)
    }
}

fn identifier(word: &str) -> bool {
    word.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic())
}

/// Read standalone outer docs, allowing ordinary adjacent line comments in
/// older sources. A blank line, module doc or trailing comment ends the run.
fn documentation(prefix: &str) -> String {
    let Some((before, indent)) = prefix.rsplit_once('\n') else {
        return String::new();
    };
    if !indent.trim().is_empty() || before.trim_end_matches([' ', '\r', '\t']).ends_with('\n') {
        return String::new();
    }
    let before = before.trim_end_matches([' ', '\r', '\t']);
    if let Some(body) = before.strip_suffix("*/")
        && let Some((head, doc)) = body.rsplit_once("/**")
        && !doc.contains("*/")
        && !doc.starts_with('*')
        && head.rsplit('\n').next().unwrap_or("").trim().is_empty()
    {
        return doc
            .lines()
            .map(|line| {
                let line = line.trim_start().strip_prefix('*').unwrap_or(line);
                line.strip_prefix(' ').unwrap_or(line)
            })
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_owned();
    }
    let mut lines = Vec::new();
    let mut style = None;
    for line in before.lines().rev() {
        let Some(rest) = line.trim_start().strip_prefix("//") else {
            break;
        };
        if rest.starts_with('!') || rest.starts_with("//") {
            break;
        }
        let doc = rest.starts_with('/');
        if style.is_some_and(|s| s != doc) {
            break;
        }
        style = Some(doc);
        let text = rest.strip_prefix('/').unwrap_or(rest);
        lines.push(text.strip_prefix(' ').unwrap_or(text));
    }
    lines.reverse();
    lines.join("\n").trim().to_owned()
}
