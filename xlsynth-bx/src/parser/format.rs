// SPDX-License-Identifier: Apache-2.0

//! Whitespace-only BX formatting. The parser resolves ambiguous punctuation,
//! while the scanner retains comments and spellings absent from the AST.

use super::{Dialect, Parser, Token, scan};
use std::collections::BTreeMap;

const WIDTH: usize = 100;
const INDENT: usize = 2;
const CONTINUATION: usize = 4;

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
    let mut printer = Printer::default();
    printer.sequence(&items, Kind::File, 0, true);
    if !printer.out.is_empty() {
        printer.out.push('\n');
    }
    let output = syntax(&printer.out).map_err(|e| format!("formatted BX did not parse: {e}"))?;
    if input.len() != output.len()
        || input
            .iter()
            .zip(&output)
            .any(|(a, b)| a.text != b.text || a.role != b.role)
    {
        return Err("formatting would change BX tokens or comments".into());
    }
    Ok(printer.out)
}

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    File,
    Leaf,
    Body,
    Fields,
    Arms,
    Arguments,
    Ports,
    Angles,
    Brackets,
    Attribute,
    Use,
    DefaultValue,
    Branch,
    ChainStart,
    ChainArm,
    MapBody,
    Logic,
}

/// A delimiter pair and its contents, or a single token. Width is the cost
/// of keeping the entire group on one line.
struct Item<'s> {
    word: Word<'s>,
    kind: Kind,
    children: Vec<Item<'s>>,
    close: Option<Word<'s>>,
    width: usize,
}

impl<'s> Item<'s> {
    fn text(&self) -> &'s str {
        self.word.text
    }

    fn last(&self) -> &'s str {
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
    let mut signature = false;
    while let Some(word) = words.next_if(|w| w.text != end || w.role == Role::Binary) {
        let text = word.text;
        if parent == Kind::File && matches!(text, "fn" | "block") {
            signature = true;
        }
        let (kind, close) = match text {
            "(" if signature => {
                signature = false;
                (Kind::Ports, ")")
            }
            "(" => (Kind::Arguments, ")"),
            "[" if matches!(previous, "#" | "!") => (Kind::Attribute, "]"),
            "[" => (Kind::Brackets, "]"),
            "<" if word.role != Role::Binary => (Kind::Angles, ">"),
            "{" => (
                match word.role {
                    Role::Fields => Kind::Fields,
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
        let mut width = text.chars().count() + close.len() + flat_width(&children);
        if matches!(kind, Kind::Fields | Kind::MapBody) && !children.is_empty() {
            width += 2;
        }
        if text.starts_with("//")
            || text.contains('\n')
            || !children.is_empty()
                && (matches!(kind, Kind::Body | Kind::Arms)
                    || kind == Kind::MapBody && !simple_value(&children)
                    || trailing_comma(kind, previous, &children)
                    || children
                        .iter()
                        .any(|c| c.word.lines == 2 || comment(c.text()) && c.word.lines > 0)
                    || matches!(kind, Kind::Fields | Kind::Arguments)
                        && children
                            .windows(2)
                            .any(|w| w[0].text() == "," && w[1].word.lines > 0))
        {
            width = WIDTH + 1;
        }
        if !comment(text) {
            previous = if close.is_empty() { text } else { close };
        }
        items.push(Item {
            word,
            kind,
            children,
            close: closing,
            width,
        });
    }
    compact_branches(&mut items, depth * INDENT);
    Ok(items)
}

/// A singleton tuple needs its comma even when written inline.
fn trailing_comma(kind: Kind, previous: &str, children: &[Item]) -> bool {
    if !children.last().is_some_and(|c| c.text() == ",") {
        return false;
    }
    match kind {
        Kind::Ports | Kind::Fields | Kind::Brackets | Kind::Angles | Kind::Use => true,
        Kind::Arguments => {
            previous == ">"
                || (super::is_dslx_member_name(previous) && !space_before_group(previous))
                || children[..children.len() - 1]
                    .iter()
                    .any(|c| c.text() == ",")
        }
        _ => false,
    }
}

fn simple_value(items: &[Item]) -> bool {
    !items.is_empty()
        && items.iter().all(|c| {
            c.width <= WIDTH
                && c.word.lines < 2
                && !matches!(c.text(), ";" | "if" | "match")
                && !comment(c.text())
                && (c.children.is_empty() || simple_value(&c.children))
        })
}

/// Collect the braces of one complete conditional. A comment or a complex
/// arm keeps the entire chain in the ordinary block layout.
fn simple_arms(items: &[Item]) -> Option<Vec<usize>> {
    let mut arms = Vec::new();
    let mut start = 0;
    loop {
        let then = start + items[start..].iter().position(|c| c.kind == Kind::Body)?;
        if !simple_value(&items[start + 1..then])
            || !simple_value(&items[then].children)
            || items.get(then + 1)?.text() != "else"
        {
            return None;
        }
        arms.push(then);
        start = then + 2;
        let otherwise = items.get(start)?;
        if otherwise.text() != "if" {
            if otherwise.kind != Kind::Body || !simple_value(&otherwise.children) {
                return None;
            }
            arms.push(start);
            return Some(arms);
        }
    }
}

/// A short mux can fit inline. Longer priority chains get one line per
/// condition and result, with a shared indent for the entire expression.
fn compact_branches(items: &mut [Item], indent: usize) {
    for i in 0..items.len() {
        if items[i].text() != "if" || i > 0 && items[i - 1].text() == "else" {
            continue;
        }
        let Some(arms) = simple_arms(&items[i..]) else {
            continue;
        };
        let chain = arms.len() > 2;
        if chain {
            let start = if i > 0 && items[i - 1].text() == "const" {
                i - 1
            } else {
                i
            };
            // Reserve the continuation indent plus a space, two padded
            // braces and the trailing comma or semicolon. One overlong
            // arm switches the entire expression back to block layout.
            let mut head = start;
            let fits = arms.iter().all(|&offset| {
                let index = i + offset;
                let width = flat_width(&items[head..index]) + flat_width(&items[index].children);
                head = index + 1;
                indent + CONTINUATION + width + 6 <= WIDTH
            });
            if !fits {
                continue;
            }
            items[start].kind = Kind::ChainStart;
            items[start].width = WIDTH + 1;
        }
        for offset in arms {
            let arm = &mut items[i + offset];
            arm.kind = if chain { Kind::ChainArm } else { Kind::Branch };
            arm.width = 4 + flat_width(&arm.children);
        }
    }
}

fn flat_width(items: &[Item]) -> usize {
    items.iter().map(|i| i.width).sum::<usize>()
        + items.windows(2).filter(|w| space(&w[0], &w[1])).count()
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

/// Line up a run of named values or ports only when the largest gap is
/// at most one continuation indent. A comment, blank line, shorthand field
/// or multiline expression starts a new run.
fn field_padding(items: &[Item], indent: usize) -> Vec<usize> {
    let mut padding = vec![0; items.len()];
    let mut run = Vec::new();
    let mut start = 0;
    for row in items.split_inclusive(|x| x.text() == ",") {
        let width = flat_width(row) + indent;
        let named = row.len() >= 3
            && row[1].text() == ":"
            && width <= WIDTH
            && !row.iter().any(|x| comment(x.text()));
        if !named || row[0].word.lines == 2 {
            align_run(&mut padding, &run);
            run.clear();
        }
        if named {
            run.push((start + 2, row[0].width, width));
        }
        start += row.len();
    }
    align_run(&mut padding, &run);
    padding
}

fn align_run(padding: &mut [usize], rows: &[(usize, usize, usize)]) {
    let widest = rows.iter().map(|&(_, name, _)| name).max().unwrap_or(0);
    if rows
        .iter()
        .all(|&(_, name, width)| widest - name < CONTINUATION && width + widest - name <= WIDTH)
    {
        for &(index, name, _) in rows {
            padding[index] = widest - name;
        }
    }
}

#[derive(Default)]
struct Printer {
    out: String,
    column: usize,
}

impl Printer {
    fn write(&mut self, text: &str) {
        self.out.push_str(text);
        self.column = match text.rsplit_once('\n') {
            Some((_, last)) => last.chars().count(),
            None => self.column + text.chars().count(),
        };
    }

    fn newline(&mut self, lines: usize, indent: usize) {
        self.out.extend(std::iter::repeat_n('\n', lines));
        self.out.extend(std::iter::repeat_n(' ', indent));
        self.column = indent;
    }

    /// Emit a list of siblings. A comma or operator may break the current
    /// group without splitting any nested argument or expression.
    fn sequence(&mut self, items: &[Item], parent: Kind, indent: usize, expanded: bool) {
        let padding = if expanded && matches!(parent, Kind::Fields | Kind::Ports) {
            field_padding(items, indent)
        } else {
            Vec::new()
        };
        let simple_slice = parent == Kind::Brackets
            && items.first().is_some_and(|x| x.kind == Kind::Leaf)
            && items.get(1).is_some_and(|x| x.text() == "+:");
        let mut expand_branches = false;
        let mut arm_indent = indent;
        let mut chain_indent = indent;
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                let prev = &items[i - 1];
                let mut lines = line_break(parent, prev, item, expanded);
                let mut next_indent = arm_indent;
                if parent == Kind::Arms && prev.text() == "," {
                    arm_indent = indent;
                    next_indent = indent;
                }
                if parent == Kind::Arms && prev.text() == "=>" && !comment(item.text()) {
                    let value = through_comma(&items[i..]);
                    if self.column + 1 + flat_width(value) > WIDTH {
                        arm_indent += INDENT;
                        next_indent = arm_indent;
                        lines = 1;
                    }
                }
                if expanded
                    && matches!(parent, Kind::Arguments | Kind::Brackets)
                    && prev.text() == ","
                    && !comment(item.text())
                {
                    let argument = through_comma(&items[i..]);
                    if item.word.lines > 0 || self.column + 1 + flat_width(argument) > WIDTH {
                        lines = lines.max(1);
                    }
                }
                if item.kind == Kind::ChainStart {
                    chain_indent = arm_indent;
                    if matches!(prev.text(), "=" | ":=" | ":") {
                        chain_indent += CONTINUATION;
                        lines = lines.max(1);
                        next_indent = chain_indent;
                    }
                }
                if prev.kind == Kind::ChainArm && item.text() == "else" {
                    lines = 1;
                    next_indent = chain_indent;
                }
                if parent == Kind::Logic && matches!(item.text(), "&&" | "||") {
                    if expanded {
                        lines = lines.max(1);
                    }
                } else if wrap_operator(&items[i..], self.column, arm_indent) {
                    lines = lines.max(1);
                    next_indent += CONTINUATION;
                }
                if lines > 0 {
                    self.newline(lines, next_indent);
                } else if space(prev, item) && !(simple_slice && matches!(i, 1 | 2)) {
                    let spaces = 1 + padding.get(i).copied().unwrap_or(0);
                    self.out.extend(std::iter::repeat_n(' ', spaces));
                    self.column += spaces;
                }
            }
            self.write(item.text());
            let Some(close) = item.close else { continue };
            if item.children.is_empty() {
                self.write(close.text);
                continue;
            }
            let suffix = &items[i + 1..];
            let trailing = suffix
                .iter()
                .take_while(|x| matches!(x.text(), ";" | "," | "."))
                .count();
            let mut split = self.column - 1 + item.width + trailing > WIDTH;
            if item.kind == Kind::Branch {
                if items.get(i + 1).is_some_and(|x| x.text() == "else") {
                    expand_branches = self.column - 1 + flat_width(&items[i..i + 3]) > WIDTH;
                }
                split = expand_branches;
            }
            // Keep a single map inside its call. Its body can break
            // independently, with the closing brace and parenthesis together.
            if item.kind == Kind::Arguments
                && let Some((body, head)) = item.children.split_last()
                && body.kind == Kind::MapBody
                && head.first().is_some_and(|c| c.text() == "unroll_map!")
                && !head.iter().any(|c| c.text() == "," || comment(c.text()))
                && self.column + flat_width(head) + 2 <= WIDTH
            {
                split = false;
            }
            if item.kind == Kind::Ports {
                let n = suffix
                    .iter()
                    .position(|x| x.kind == Kind::Body || x.text() == ";")
                    .unwrap_or(suffix.len());
                split |= self.column - 1 + item.width + flat_width(&suffix[..n]) + 3 > WIDTH;
            }
            self.delimited(item, close, arm_indent, split);
        }
    }

    /// Indent the contents as a unit, including any leading comments.
    fn delimited(&mut self, item: &Item, close: Word, indent: usize, split: bool) {
        let padded = matches!(
            item.kind,
            Kind::Branch | Kind::Fields | Kind::MapBody | Kind::ChainArm
        );
        let child_indent = if split { indent + INDENT } else { indent };
        if split {
            if comment(item.children[0].text()) && item.children[0].word.lines == 0 {
                self.write(" ");
            } else {
                self.newline(1, child_indent);
            }
        } else if padded {
            self.write(" ");
        }
        self.sequence(&item.children, item.kind, child_indent, split);
        // Keep nested type closers as one token (>>) or two (> >).
        let angles = item.kind == Kind::Angles
            && item.children.last().is_some_and(|x| x.kind == Kind::Angles);
        if split && !(angles && close.joined) {
            self.newline(1, indent);
        } else if padded || angles && !close.joined {
            self.write(" ");
        }
        self.write(close.text);
    }
}

/// Break before an operator if the next term does not fit. Stop looking at
/// the upcoming block so a long body never forces a short condition to wrap.
fn wrap_operator(rest: &[Item], column: usize, indent: usize) -> bool {
    if !matches!(rest[0].text(), "&&" | "||" | "++") {
        return false;
    }
    let term = &rest[1..];
    // If a parenthesized term cannot fit even on a continuation line,
    // keep the opening delimiter beside its operator and break inside.
    let unary = term
        .iter()
        .take_while(|c| c.word.role == Role::Unary)
        .count();
    if let Some(group) = term.get(unary)
        && group.kind == Kind::Logic
    {
        let prefix = rest[0].width + 2 + unary;
        if indent + CONTINUATION + prefix + group.width > WIDTH && column + prefix < WIDTH {
            return false;
        }
    }
    let n = term
        .iter()
        .take(WIDTH)
        .position(|x| matches!(x.text(), "&&" | "||" | "++" | "{" | "," | ";"))
        .unwrap_or(term.len().min(WIDTH));
    // Reserve one space on either side and room for trailing punctuation.
    rest[0].word.lines > 0 || column + rest[0].width + 3 + flat_width(&term[..n]) > WIDTH
}

fn through_comma<'a, 's>(items: &'a [Item<'s>]) -> &'a [Item<'s>] {
    let len = items
        .iter()
        .position(|x| x.text() == ",")
        .map_or(items.len(), |i| i + 1);
    &items[..len]
}

/// Preserve end-of-line comments and blank lines between logical sections.
/// An attribute stays attached to its declaration.
fn line_break(parent: Kind, prev: &Item, item: &Item, expanded: bool) -> usize {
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
    if a == "," && expanded && !matches!(parent, Kind::Arguments | Kind::Brackets) {
        return usize::from(!(parent == Kind::Ports && b == "rst"));
    }
    0
}
