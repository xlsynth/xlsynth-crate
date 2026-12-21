// SPDX-License-Identifier: Apache-2.0

//! Format the lossless token stream using boundaries recorded by the BX parser.
//! Syntax chooses groups and legal breaks. The document renderer decides
//! which groups fit, using their actual position on the page.

mod doc;

use doc::Doc::{self, *};

use super::{Dialect, Parser, Token, scan};
use std::collections::BTreeMap;

const WIDTH: usize = 100;
const INDENT: usize = 2;
const CONTINUATION: usize = 4;

/// Syntax facts recorded only when the formatter requests them.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Role {
    #[default]
    Plain,
    Binary,
    Unary,
    Literal,
    Fields,
    Arms,
    LambdaStart,
    LambdaEnd,
    Ports,
    Tuple,
    Conditional,
    Branch,
    Else,
    EndConditional,
    Guard,
    MapBody,
}

impl Parser<'_> {
    /// Record byte offsets since a callback may have its own token array.
    pub(super) fn mark(&mut self, index: usize, role: Role) {
        if let Some(roles) = &mut self.format_roles {
            roles.insert(self.tokens[index].start, role);
        }
    }

    /// Rewinding a speculative parse also discards its syntax annotations.
    pub(super) fn discard_marks_from(&mut self, index: usize) {
        if let Some(roles) = &mut self.format_roles {
            roles.split_off(&self.tokens[index].start);
        }
    }
}

/// Format a BX module without loading imports. The same syntax restrictions as
/// [super::parse_module] apply. Reject output that changes any token, comment,
/// or parser interpretation of ambiguous punctuation.
pub fn format_module(source: &str) -> Result<String, String> {
    let input = syntax(source)?;
    let mut words = Vec::new();
    for &word in &input {
        // The parser can consume just one angle of a nested type or a type
        // immediately followed by an assignment. Keep the original token
        // boundary when printing these two pieces.
        if word.role != Role::Binary && matches!(word.text, ">>" | ">=") {
            words.push(Word { text: ">", ..word });
            words.push(Word {
                text: &word.text[1..],
                lines: 0,
                joined: true,
                ..word
            });
        } else {
            words.push(word);
        }
    }
    let items = group(&mut words.into_iter().peekable(), Kind::File, "", 0)?;
    let mut formatted = sequence(&items, Kind::File).render(WIDTH);
    if !formatted.is_empty() {
        formatted.push('\n');
    }
    let output = syntax(&formatted).map_err(|e| format!("formatted BX did not parse: {e}"))?;
    if input.len() != output.len()
        || input
            .iter()
            .zip(&output)
            .any(|(a, b)| a.text != b.text || a.role != b.role)
    {
        return Err("formatting would change BX tokens or comments".into());
    }
    Ok(formatted)
}

/// Original spelling and whitespace that affects layout.
#[derive(Clone, Copy)]
struct Word<'s> {
    text: &'s str,
    role: Role,
    lines: usize,
    joined: bool,
}

fn comment(text: &str) -> bool {
    text.starts_with("//") || text.starts_with("/*")
}

/// Parse only significant tokens, retaining the original sequence for layout
/// even when the parser splits a closing angle off a shift token.
fn syntax(source: &str) -> Result<Vec<Word<'_>>, String> {
    let tokens = scan(source, Dialect::Bx, None, true)?;
    let significant = tokens
        .iter()
        .copied()
        .filter(|t| !comment(t.text))
        .collect();
    let mut parser = Parser::from_tokens(source, false, significant);
    parser.format_roles = Some(BTreeMap::new());
    parser.module_with_imports(None)?;
    let roles = parser
        .format_roles
        .expect("formatting requested syntax roles");
    let mut end = 0;
    let mut words = Vec::new();
    for Token { text, start, .. } in tokens {
        if text.is_empty() {
            break;
        }
        let lines = source[end..start]
            .bytes()
            .filter(|&c| c == b'\n')
            .count()
            .min(2);
        words.push(Word {
            text,
            role: roles.get(&start).copied().unwrap_or_default(),
            lines,
            joined: end == start,
        });
        end = start + text.len();
    }
    Ok(words)
}

/// Layout context for a sequence of tokens.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Signature,
    Leaf,
    Body,
    Fields,
    FieldValue,
    Term,
    Arms,
    Arguments,
    Ports,
    Angles,
    Brackets,
    Attribute,
    Use,
    DefaultValue,
    Branch,
    Conditional,
    MapBody,
    Logic,
}

/// A token, a matched delimiter pair, or a complete conditional. A
/// conditional includes the leading keyword in its children.
struct Item<'s> {
    word: Word<'s>,
    kind: Kind,
    children: Vec<Item<'s>>,
    close: Option<Word<'s>>,
}

impl<'s> Item<'s> {
    fn text(&self) -> &'s str {
        self.word.text
    }

    fn last(&self) -> &'s str {
        if self.kind == Kind::Conditional {
            return "}";
        }
        self.close.map_or(self.text(), |word| word.text)
    }
}

/// Pair delimiters after the parser has distinguished comparisons and shifts
/// from parameter lists. A nested list is one unit for line breaking.
fn group<'s>(
    words: &mut std::iter::Peekable<std::vec::IntoIter<Word<'s>>>,
    parent: Kind,
    end: &str,
    depth: usize,
) -> Result<Vec<Item<'s>>, String> {
    if depth > 2 * super::MAX_SYNTAX_DEPTH {
        return Err("excessive BX nesting while formatting".into());
    }
    let mut items: Vec<Item> = Vec::new();
    let mut previous = "";
    while let Some(word) = words.next_if(|w| w.text != end || w.role == Role::Binary) {
        let text = word.text;
        let (kind, close) = match text {
            _ if word.role == Role::Conditional => (Kind::Conditional, ""),
            "(" if word.role == Role::Ports => (Kind::Ports, ")"),
            "(" => (Kind::Arguments, ")"),
            "[" if matches!(previous, "#" | "!") => (Kind::Attribute, "]"),
            "[" => (Kind::Brackets, "]"),
            "<" if word.role != Role::Binary => (Kind::Angles, ">"),
            "{" => (
                match word.role {
                    Role::Fields => Kind::Fields,
                    Role::Branch => Kind::Branch,
                    Role::Arms => Kind::Arms,
                    Role::MapBody => Kind::MapBody,
                    _ if previous == "::" => Kind::Use,
                    _ if parent == Kind::Angles => Kind::DefaultValue,
                    _ => Kind::Body,
                },
                "}",
            ),
            _ => (Kind::Leaf, ""),
        };
        let (children, closing) = if kind == Kind::Leaf {
            (Vec::new(), None)
        } else if kind == Kind::Conditional {
            let mut clauses = group(words, kind, "", depth + 1)?;
            clauses.insert(
                0,
                Item {
                    word,
                    kind: Kind::Leaf,
                    children: Vec::new(),
                    close: None,
                },
            );
            (clauses, None)
        } else {
            let children = group(words, kind, close, depth + 1)?;
            let closing = words
                .next()
                .ok_or_else(|| format!("missing '{close}' during formatting"))?;
            (children, Some(closing))
        };
        let kind = if kind == Kind::Arguments
            && children.iter().any(|c| matches!(c.text(), "&&" | "||"))
            && !children
                .iter()
                .any(|c| c.text() == "," || c.word.role == Role::LambdaStart)
        {
            Kind::Logic
        } else {
            kind
        };
        let end_conditional = closing.is_some_and(|w| w.role == Role::EndConditional);
        let item = Item {
            word,
            kind,
            children,
            close: closing,
        };
        if !comment(text) {
            previous = item.last();
        }
        items.push(item);
        if parent == Kind::Conditional && end_conditional {
            return Ok(items);
        }
    }
    if parent == Kind::Conditional {
        return Err("missing end of BX conditional during formatting".into());
    }
    Ok(items)
}

/// Preserve authored rows, including trailing commas used to request a
/// multiline list. A singleton tuple always requires its comma.
fn multiline(item: &Item) -> bool {
    let children = &item.children;
    let singleton =
        item.word.role == Role::Tuple && children.iter().filter(|c| c.text() == ",").count() == 1;
    matches!(item.kind, Kind::Body | Kind::Arms)
        || item.kind == Kind::MapBody && !simple_value(children)
        || !singleton && children.last().is_some_and(|c| c.text() == ",")
        || children.iter().any(|c| {
            c.word.lines == 2 || comment(c.text()) && c.word.lines > 0 || c.text().starts_with("//")
        })
        || matches!(item.kind, Kind::Fields | Kind::Arguments)
            && children
                .windows(2)
                .any(|w| w[0].text() == "," && w[1].word.lines > 0)
}

fn simple_value(items: &[Item]) -> bool {
    !items.is_empty()
        && items.iter().all(|c| {
            c.word.lines < 2
                && c.text() != ";"
                && !comment(c.text())
                && !matches!(c.kind, Kind::Conditional | Kind::Arms | Kind::Body)
                && (c.children.is_empty() || simple_value(&c.children))
        })
}

/// Default to one space. A few punctuation pairs must stay apart even in
/// tight contexts, e.g. two separate closing angles or a negated number.
fn space(left: &Item, right: &Item) -> bool {
    let (a, b) = (left.last(), right.text());
    if comment(a) || comment(b) || a == "," && b == ".." {
        return true;
    }
    if a == ">" && matches!(b, ">" | "=") && left.word.role != Role::Binary {
        return !right.word.joined;
    }
    if matches!(b, "," | ";" | ":" | "." | "::" | ".." | "..=")
        || matches!(a, "." | "::" | ".." | "..=" | "#" | "@")
        || left.word.role == Role::Literal
        || right.word.role == Role::LambdaEnd
        || left.word.role == Role::LambdaStart
        || right.kind == Kind::Angles
    {
        return false;
    }
    if left.word.role == Role::Unary {
        return a == "-" && b.starts_with(|c: char| c.is_ascii_digit());
    }
    if left.word.role == Role::Binary || right.word.role == Role::Binary {
        return true;
    }
    if matches!(
        right.kind,
        Kind::Arguments | Kind::Logic | Kind::Brackets | Kind::Ports | Kind::Attribute
    ) {
        return space_before_group(a);
    }
    true
}

fn space_before_group(previous: &str) -> bool {
    matches!(
        previous,
        "let"
            | "if"
            | "match"
            | "in"
            | "for"
            | "unroll_for!"
            | "unroll_map!"
            | "else"
            | "as"
            | "="
            | ":="
            | ":"
            | "->"
            | "=>"
            | ","
            | ";"
            | "|"
    )
}

/// Preserve end-of-line comments and blank lines between logical sections.
/// An attribute stays attached to its declaration.
fn line_break(parent: Kind, prev: &Item, item: &Item) -> usize {
    let (a, b) = (prev.last(), item.text());
    if comment(b) && item.word.lines == 0 {
        return 0;
    }
    if item.word.lines == 2 {
        return 2;
    }
    let ends_body = prev.kind == Kind::Body
        && !matches!(b, "else" | "," | ";" | "." | "(" | "[" | "as")
        && item.word.role != Role::Binary;
    if parent == Kind::File
        && (ends_body || a == ";" && !matches!(b, "use" | "const" | "type" | "extern"))
    {
        return 2;
    }
    if ends_body
        || prev.word.role == Role::Guard
        || prev.kind == Kind::Attribute
        || a == ";"
        || a.starts_with("//")
        || (comment(a) || comment(b)) && item.word.lines > 0
    {
        return 1;
    }
    0
}

/// Both branches of a mux belong to one group. A priority chain has one
/// preferred row per arm, with the same block layout as its fallback.
fn conditional<'s>(items: &[Item<'s>], assignment: bool) -> Doc<'s> {
    let simple = simple_value(&items[1..])
        && items.iter().any(|i| i.word.role == Role::Else)
        && !items
            .iter()
            .any(|i| i.kind == Kind::Branch && i.children.is_empty());
    if !simple {
        return sequence(items, Kind::Body);
    }
    let rows = items.chunk_by(|_, b| b.word.role != Role::Else);
    if rows.clone().count() == 2 {
        return sequence(items, Kind::Conditional).group();
    }
    Rows(
        rows.map(|row| sequence(row, Kind::Conditional)).collect(),
        if assignment { CONTINUATION } else { 0 },
    )
}

/// A delimiter pair supplies the breaks on either side of its contents.
/// Branches share the choice made by the whole conditional.
fn document<'s>(item: &Item<'s>, parent: Kind, assignment: bool) -> Doc<'s> {
    if item.kind == Kind::Conditional {
        return conditional(&item.children, assignment);
    }
    let open = Text(item.text());
    let Some(close) = item.close else { return open };
    let children = &item.children;
    if children.is_empty() {
        return Concat(vec![open, Text(close.text)]);
    }
    let body = if matches!(item.kind, Kind::Fields | Kind::Ports) {
        fields(children, item.kind)
    } else {
        sequence(children, item.kind)
    };
    // A call wrapping a single map lets the map body break independently.
    if item.kind == Kind::Arguments
        && children.last().is_some_and(|c| c.kind == Kind::MapBody)
        && children[0].text() == "unroll_map!"
        && !children
            .iter()
            .any(|c| c.text() == "," || comment(c.text()))
    {
        return Concat(vec![open, body, Text(close.text)]);
    }
    let block = multiline(item) || item.kind == Kind::Branch && parent != Kind::Conditional;
    let padded = matches!(item.kind, Kind::Branch | Kind::Fields | Kind::MapBody);
    let before = if comment(children[0].text()) && children[0].word.lines == 0 {
        Text(" ")
    } else if block {
        Hard(1)
    } else {
        Soft(if padded { " " } else { "" })
    };
    // Preserve the scanner's distinction between >> and > >.
    let nested_angles =
        item.kind == Kind::Angles && children.last().is_some_and(|c| c.kind == Kind::Angles);
    let after = if nested_angles && close.joined {
        Text("")
    } else if block {
        Hard(1)
    } else {
        Soft(if padded || nested_angles { " " } else { "" })
    };
    let doc = Concat(vec![
        open,
        Concat(vec![before, body]).nest(INDENT),
        after,
        Text(close.text),
    ]);
    if block || matches!(item.kind, Kind::Branch | Kind::Ports) {
        doc
    } else {
        doc.group()
    }
}

/// Collect adjacent named fields as two-column rows. Comments, shorthand
/// and blank lines interrupt alignment. Clock and reset share a line.
fn fields<'s>(items: &[Item<'s>], parent: Kind) -> Doc<'s> {
    let mut docs = Vec::new();
    let mut run = Vec::new();
    let mut previous = None;
    for row in items.split_inclusive(|x| x.text() == ",") {
        let named =
            row.len() >= 3 && row[1].text() == ":" && !row.iter().any(|c| comment(c.text()));
        let lines = previous.map_or(0, |prev| line_break(parent, prev, &row[0]));
        if !run.is_empty() && (!named || lines > 0) {
            docs.push(Columns(std::mem::take(&mut run), CONTINUATION));
        }
        if previous.is_some() && run.is_empty() {
            docs.push(if lines > 0 {
                Hard(lines)
            } else if comment(row[0].text()) || parent == Kind::Ports && row[0].text() == "rst" {
                Text(" ")
            } else {
                Soft(" ")
            });
        }
        if named {
            let label = Concat(vec![Text(row[0].text()), Text(row[1].text())]);
            let value = sequence(&row[2..], Kind::FieldValue);
            run.push((label, value));
        } else {
            docs.push(sequence(row, parent));
        }
        previous = row.last();
    }
    if !run.is_empty() {
        docs.push(Columns(run, CONTINUATION));
    }
    Concat(docs)
}

/// A comma, match arrow or operator can introduce an independently
/// breakable term. Only direct siblings participate in these decisions.
fn sequence<'s>(items: &[Item<'s>], parent: Kind) -> Doc<'s> {
    let simple_slice = parent == Kind::Brackets
        && items.first().is_some_and(|x| x.kind == Kind::Leaf)
        && items.get(1).is_some_and(|x| x.text() == "+:");
    let Some(first) = items.first() else {
        return Text("");
    };
    let first = document(first, parent, parent == Kind::FieldValue);
    let mut docs = Vec::new();
    if parent == Kind::FieldValue && !matches!(first, Rows(_, CONTINUATION)) {
        docs.push(Text(" "));
    }
    docs.push(first);
    let mut i = 1;
    while i < items.len() {
        let item = &items[i];
        let prev = &items[i - 1];
        let assignment = matches!(prev.text(), "=" | ":=" | ":") && item.word.lines < 2;
        let lines = line_break(parent, prev, item);
        // Give the return type room before considering any breaks inside it.
        if item.kind == Kind::Ports && parent == Kind::File && lines == 0 {
            let end = items[i..]
                .iter()
                .position(|c| c.kind == Kind::Body || c.text() == ";")
                .map_or(items.len(), |n| i + n);
            docs.push(sequence(&items[i..end], Kind::Signature).group());
            i = end;
            continue;
        }
        let argument = matches!(parent, Kind::Arguments | Kind::Brackets) && prev.text() == ",";
        let result = parent == Kind::Arms && prev.text() == "=>";
        if (argument || result) && lines == 0 && !comment(item.text()) {
            let end = items[i..]
                .iter()
                .position(|x| x.text() == ",")
                .map_or(items.len(), |n| i + n + 1);
            let sep = if argument && item.word.lines > 0 {
                Hard(1)
            } else {
                Soft(" ")
            };
            let value = sequence(&items[i..end], parent);
            let part = Concat(vec![sep, value]);
            docs.push(if result { part.nest(INDENT) } else { part }.group());
            i = end;
            continue;
        }
        let operator = matches!(item.text(), "&&" | "||" | "++");
        if lines == 0 && operator && parent != Kind::Logic {
            let rest = &items[i + 1..];
            let term = rest
                .iter()
                .position(|x| matches!(x.text(), "&&" | "||" | "++" | "{" | "," | ";"))
                .unwrap_or(rest.len());
            let value = sequence(&items[i..i + term + 1], Kind::Term);
            docs.push(if item.word.lines > 0 {
                Concat(vec![Hard(1), value]).nest(CONTINUATION)
            } else {
                Fill(Box::new(value), CONTINUATION)
            });
            i += term + 1;
            continue;
        }
        let doc = document(item, parent, assignment);
        if lines > 0 {
            docs.push(Hard(lines));
        } else if prev.text() == "," && !comment(item.text()) || parent == Kind::Logic && operator {
            docs.push(Soft(" "));
        } else if space(prev, item)
            && !(simple_slice && matches!(i, 1 | 2))
            && !matches!(doc, Rows(_, CONTINUATION))
        {
            docs.push(Text(" "));
        }
        docs.push(doc);
        i += 1;
    }
    Concat(docs)
}
