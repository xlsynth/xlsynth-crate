// SPDX-License-Identifier: Apache-2.0

//! An editor may ask about a declaration while its body is incomplete. Index
//! the frontend's significant tokens and retain source slices for hovers.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;

use lsp_types::{Position, Range as LspRange, SymbolKind};
use xlsynth_bx::{EditorIndex, EditorUse, ast::SourceSpan};

use super::position_reader;

/// All indices refer to tokens in the declaring source.
pub(super) struct Symbol {
    pub kind: SymbolKind,
    pub extent: Range<usize>,
    pub parent: Option<usize>,
    type_start: Option<usize>,
    pub public: bool,
    signature_end: usize,
}

/// Offsets, editor coordinates and nesting all refer to the same token.
/// An unfinished delimiter has no mate.
struct Token {
    span: SourceSpan,
    range: LspRange,
    parent: Option<usize>,
    mate: Option<usize>,
    in_use: bool,
}

fn index_tokens(text: &str, spans: Vec<SourceSpan>) -> Vec<Token> {
    let mut tokens: Vec<Token> = Vec::with_capacity(spans.len());
    let mut stack = Vec::new();
    let mut position = position_reader(text);
    for span in spans {
        let i = tokens.len();
        let mut token = Token {
            span,
            range: LspRange::new(position(span.start), position(span.end)),
            parent: stack.last().copied(),
            mate: None,
            in_use: false,
        };
        match &text[span.start..span.end] {
            "(" | "[" | "{" => stack.push(i),
            ")" | "]" | "}" => {
                if let Some(open) = stack.pop() {
                    tokens[open].mate = Some(i);
                    token.mate = Some(open);
                }
            }
            _ => { /* Only delimiter pairs affect nesting. */ }
        }
        tokens.push(token);
    }
    tokens
}

/// A local decision. Only imports and member lookups may need another file.
pub(super) enum Binding<'a> {
    DefinedHere(usize),
    Imported(&'a EditorUse),
    MemberOf { receiver: usize, method: bool },
}

/// One immutable source snapshot, including its lexical scopes.
pub(super) struct Source {
    pub path: PathBuf,
    imports: BTreeMap<String, EditorUse>,
    pub symbols: BTreeMap<usize, Symbol>,
    pub globals: BTreeMap<String, usize>,
    // Methods can be declared in several impl blocks outside the struct's span.
    methods: BTreeMap<usize, Vec<usize>>,
    tokens: Vec<Token>,
    text: String,
    locals: BTreeMap<String, Vec<(Range<usize>, usize)>>,
}

impl Source {
    pub fn parse(path: PathBuf, text: String) -> Option<Self> {
        let mut index = EditorIndex::parse(&text, &path).ok()?;
        let mut tokens = index_tokens(&text, std::mem::take(&mut index.tokens));
        for (&open, &close) in &index.angles {
            tokens[open].mate = Some(close);
            // The outer list owns a shared closing token in Foo<Bar<N>>.
            tokens[close].mate.get_or_insert(open);
        }
        let mut file = Self {
            path,
            tokens,
            text,
            imports: std::mem::take(&mut index.imports),
            globals: BTreeMap::new(),
            methods: BTreeMap::new(),
            symbols: BTreeMap::new(),
            locals: BTreeMap::new(),
        };
        file.declarations(&index);
        Some(file)
    }

    pub fn word(&self, i: usize) -> &str {
        self.tokens
            .get(i)
            .map_or("", |t| &self.text[t.span.start..t.span.end])
    }

    fn mate(&self, i: usize) -> Option<usize> {
        self.tokens.get(i)?.mate
    }

    pub fn range(&self, span: Range<usize>) -> LspRange {
        LspRange::new(
            self.tokens[span.start].range.start,
            self.tokens[span.end - 1].range.end,
        )
    }

    pub fn at(&self, position: Position) -> Option<usize> {
        let i = self
            .tokens
            .partition_point(|t| t.range.start <= position)
            .checked_sub(1)?;
        (identifier(self.word(i)) && position < self.tokens[i].range.end).then_some(i)
    }

    pub fn occurrences<'a>(&'a self, name: &'a str) -> impl Iterator<Item = usize> + 'a {
        (0..self.tokens.len()).filter(move |&i| self.word(i) == name)
    }

    /// The identifier before a call or struct literal, including Foo::<N>.
    fn head_before(&self, delimiter: usize) -> Option<usize> {
        let mut i = delimiter.checked_sub(1)?;
        if matches!(self.word(i), ">" | ">>") {
            i = self.mate(i)?.checked_sub(1)?;
            if self.word(i) == "::" {
                i = i.checked_sub(1)?;
            }
        }
        Some(i)
    }

    pub fn declaration_name(&self, i: usize) -> String {
        if self.word(i) == "impl" {
            format!("impl {}", self.word(i + 1))
        } else if i >= 2 && self.word(i - 1) == "::" {
            format!("{}::{}", self.word(i - 2), self.word(i))
        } else {
            self.word(i).to_owned()
        }
    }

    pub fn binding(&self, i: usize) -> Option<Binding<'_>> {
        let token = self.tokens.get(i)?;
        let name = self.word(i);
        if self.symbols.contains_key(&i) {
            return Some(Binding::DefinedHere(i));
        }
        if token.in_use {
            // Only the last component in a use path introduces a name.
            return self
                .imports
                .get(name)
                .filter(|_| self.word(i + 1) != "::")
                .map(Binding::Imported);
        }
        let prev = i.checked_sub(1).map(|p| self.word(p)).unwrap_or("");
        if matches!(prev, "." | "::") {
            let mut receiver = i.checked_sub(2)?;
            if prev == "::" {
                let qualified = self.declaration_name(i);
                if let Some(&id) = self.globals.get(&qualified) {
                    return Some(Binding::DefinedHere(id));
                }
            }
            if self.word(receiver) == ")" {
                receiver = self.head_before(self.mate(receiver)?)?;
            }
            return Some(Binding::MemberOf {
                receiver,
                method: prev == "." && self.word(i + 1) == "(",
            });
        }
        // In Packet { valid: x }, the enclosing brace identifies the type.
        if self.word(i + 1) == ":"
            && matches!(prev, "{" | ",")
            && let Some(brace) = token.parent
            && self.word(brace) == "{"
        {
            return Some(Binding::MemberOf {
                receiver: self.head_before(brace)?,
                method: false,
            });
        }
        if let Some(locals) = self.locals.get(name)
            && let Some((_, id)) = locals.iter().rev().find(|(scope, _)| scope.contains(&i))
        {
            return Some(Binding::DefinedHere(*id));
        }
        if let Some(&id) = self.globals.get(name) {
            return Some(Binding::DefinedHere(id));
        }
        self.imports
            .get(name)
            .filter(|import| import.visible_at(token.span.start))
            .map(Binding::Imported)
    }

    /// Follow a written type or a simple initializer to its last name.
    /// For example, in `let v = bus::read(p).payload` this is `payload`.
    pub fn type_name(&self, symbol: &Symbol) -> Option<usize> {
        let mut i = symbol.type_start?;
        if self.word(symbol.extent.start) == "self" {
            return Some(i);
        }
        let inferred = symbol.kind == SymbolKind::VARIABLE
            && self.word(i - 1) == "="
            && self.word(symbol.extent.start) != "type";
        while i < symbol.signature_end {
            let mut next = i + 1;
            if self.word(next) == "::" && self.word(next + 1) == "<" {
                next += 1;
            }
            if self.word(next) == "<" {
                next = self.mate(next)? + 1;
            }
            if matches!(self.word(next), "(" | "{") && next < symbol.signature_end {
                next = self.mate(next)? + 1;
            }
            if !matches!(self.word(next), "::" | ".") {
                // An unconsumed operator, e.g. in a == b, changes the
                // result. Do not claim the type of the first operand.
                return (!inferred || next == symbol.signature_end).then_some(i);
            }
            i = next + 1;
        }
        None
    }

    pub fn method(&self, owner: usize, name: &str) -> Option<usize> {
        self.methods
            .get(&owner)?
            .iter()
            .copied()
            .find(|&id| self.word(id) == name)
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
            if signature
                && w == "<"
                && let Some(right) = self.mate(i)
            {
                i = right + 1;
                continue;
            }
            if signature {
                match w {
                    "<" => angles += 1,
                    ">" => angles = angles.saturating_sub(1),
                    ">>" if angles <= 1 && stops.contains(&">") => break,
                    ">>" => angles = angles.saturating_sub(2),
                    _ => { /* Other tokens leave the angle depth unchanged. */ }
                }
            }
            i = self.mate(i).unwrap_or(i).max(i) + 1;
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
                type_start: ty,
                public: false,
            },
        );
    }

    fn body(&mut self, start: usize, end: usize, index: &EditorIndex) {
        for i in start..end {
            if let Some(&until) = index.callbacks.get(&i) {
                let last = self.find(i, until, &[",", "|"], true);
                self.bind(
                    i,
                    i..last,
                    i..until,
                    (self.word(i + 1) == ":").then_some(i + 2),
                );
            }
            let loop_var = match self.word(i) {
                "let" | "reg" | "const" | "type" => false,
                "for" | "unroll_for!" | "unroll_map!" => true,
                _ => continue,
            };
            let name = i + 1;
            let last = self.mate(name).unwrap_or(name);
            if last < name || last >= end || matches!(self.word(name), "if" | "match") {
                continue;
            }
            let limit = self.tokens[i]
                .parent
                .and_then(|p| self.mate(p))
                .unwrap_or(end);
            let terminator = if loop_var { "{" } else { ";" };
            let stop = self.find(last + 1, limit, &[terminator], false);
            let until = if loop_var {
                self.mate(stop).unwrap_or(limit)
            } else {
                limit
            };
            let ty = (last == name && matches!(self.word(name + 1), ":" | "=")).then_some(name + 2);
            if let Some(names) = index.struct_bindings.get(&name) {
                for &id in names {
                    self.bind(id, i..stop, stop + 1..until, ty);
                }
            } else if self.word(name + 1) != "{" {
                // Single names and tuple patterns have no field labels.
                for id in name..=last {
                    self.bind(id, i..stop, stop + 1..until, ty);
                }
            }
        }
    }

    /// The outline groups methods by impl block. Lookup uses the struct itself.
    fn implementation(&mut self, start: usize) {
        let brace = start + 2;
        let end = self.mate(brace).unwrap_or(self.tokens.len());
        let owner = self
            .globals
            .get(self.word(start + 1))
            .copied()
            .filter(|id| self.symbols[id].kind == SymbolKind::STRUCT);
        if let Some(owner) = owner {
            self.locals
                .entry("Self".into())
                .or_default()
                .push((brace + 1..end, owner));
        }
        self.symbols.insert(
            start,
            Symbol {
                kind: SymbolKind::OBJECT,
                extent: start..(end + 1).min(self.tokens.len()),
                signature_end: brace,
                parent: None,
                type_start: owner,
                public: false,
            },
        );
    }

    /// Index declarations even while a method body is incomplete.
    fn declarations(&mut self, index: &EditorIndex) {
        let n = self.tokens.len();
        let mut i = 0;
        let mut enclosing_impl = None;
        while i + 1 < n {
            let parent = enclosing_impl
                .filter(|&start| self.word(i) == "fn" && self.tokens[i].parent == Some(start + 2));
            let kind = match self.word(i) {
                "impl" if identifier(self.word(i + 1)) && self.word(i + 2) == "{" => {
                    self.implementation(i);
                    enclosing_impl = Some(i);
                    i += 3;
                    continue;
                }
                "fn" if parent.is_some() => SymbolKind::METHOD,
                "fn" | "block" => SymbolKind::FUNCTION,
                "struct" => SymbolKind::STRUCT,
                "enum" => SymbolKind::ENUM,
                "type" => SymbolKind::CLASS,
                "const" => SymbolKind::CONSTANT,
                "use" => {
                    let end = self.find(i + 1, n, &[";"], false);
                    for token in &mut self.tokens[i + 1..end] {
                        token.in_use = true;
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
            let qualified = self.word(i.saturating_sub(1)) == "extern"
                && self.word(name + 1) == "::"
                && identifier(self.word(name + 2));
            let name = if qualified { name + 2 } else { name };
            let item_end = index.item_ends.get(&start).copied();
            let mut cursor = name + 1;
            let mut params = Vec::new();
            if self.word(cursor) == "<" {
                let right = self
                    .mate(cursor)
                    .unwrap_or_else(|| self.find(cursor + 1, item_end.unwrap_or(n), &[">"], true));
                params.extend(self.entries(cursor + 1, right));
                cursor = (right + 1).min(n);
            }
            let callable = matches!(kind, SymbolKind::FUNCTION | SymbolKind::METHOD);
            if callable
                && self.word(cursor) == "("
                && let Some(right) = self.mate(cursor)
            {
                params.extend(self.entries(cursor + 1, right));
                cursor = right + 1;
            }
            let ty = matches!(self.word(cursor), "->" | "=" | ":").then_some(cursor + 1);
            let stops: &[&str] = if kind == SymbolKind::CONSTANT {
                &[";"]
            } else {
                &["{", ";"]
            };
            // A completed declaration has an exact closing token from the
            // frontend. Scan for the body only while the parse is incomplete.
            let body = match item_end {
                Some(end) if self.word(end - 1) == "}" => self.mate(end - 1).unwrap_or(end - 1),
                Some(end) => end - 1,
                None => self.find(cursor, n, stops, kind != SymbolKind::CONSTANT),
            };
            let braced = self.word(body) == "{";
            let end = if braced {
                self.mate(body).unwrap_or(n)
            } else {
                body
            };
            let receiver = parent.and_then(|id| self.symbols[&id].type_start);
            if let Some(owner) = receiver {
                self.methods.entry(owner).or_default().push(name);
            } else if parent.is_none() && !index.tests.contains(&start) {
                self.globals.insert(self.declaration_name(name), name);
            }
            self.symbols.insert(
                name,
                Symbol {
                    kind,
                    extent: start..(end + 1).min(n),
                    signature_end: body,
                    parent,
                    type_start: ty,
                    public,
                },
            );
            for param in params {
                let p = param.start;
                let ty = if self.word(p) == "self" {
                    receiver
                } else {
                    (self.word(p + 1) == ":").then_some(p + 2)
                };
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
                            type_start: ty,
                            public,
                        },
                    );
                }
            } else if braced && callable {
                self.body(body + 1, end, index);
            }
            i = end + 1;
        }
    }

    pub fn hover(&self, id: usize) -> Option<String> {
        let symbol = self.symbols.get(&id)?;
        let start = symbol.extent.start;
        let signature = &self.text
            [self.tokens[start].span.start..self.tokens[symbol.signature_end - 1].span.end];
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
            let Some(hash) = self.mate(first - 1).and_then(|open| open.checked_sub(1)) else {
                break;
            };
            let gap = &self.text[self.tokens[first - 1].span.end..self.tokens[first].span.start];
            if self.word(hash) != "#" || gap.matches('\n').count() > 1 || !gap.trim().is_empty() {
                break;
            }
            first = hash;
        }
        let docs = documentation(&self.text[..self.tokens[first].span.start]);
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
    let before = before.trim_end_matches([' ', '\r', '\t']);
    if !indent.trim().is_empty() || before.ends_with('\n') {
        return String::new();
    }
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
