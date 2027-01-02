// SPDX-License-Identifier: Apache-2.0

//! Attach source ranges to the AST as each production consumes its tokens.
//! Nodes and the source map share comments from the original lexer stream.

use super::{
    Dialect, ImportGrammar, LexedComment, ParsedModule, Parser, SyntaxError, Token,
    is_dslx_member_name, lex_with_comments, outline,
};
use crate::ast::{
    BindingName, BindingPattern, BindingScope, DeclarationSpans, ExpressionSpans, InitializerSpans,
    LeadingComment, Located, LocationError, Module, NameSpans, NodeLocation, NodeSpans, SourceMap,
    SourceSpan, UsePath,
};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

/// Parse a BX module with source annotations, without loading its imports.
/// The value is the same semantic AST returned by `parse_module`.
pub fn parse_module_with_locations(source: &str) -> Result<Located<Module>, LocationError> {
    let mut parser = Parser::with_locations(source, Dialect::Bx)?;
    let value = parser.module_with_imports(|_| None);
    parser.finish_locations(value)
}

impl From<SyntaxError> for LocationError {
    fn from(error: SyntaxError) -> Self {
        error.to_string().into()
    }
}

/// Collect checker statement spans and source annotations in the same parse.
pub(crate) fn parse_module_diagnostic(
    source: &str,
    resolve: impl FnOnce(&[UsePath]) -> Option<ImportGrammar>,
    report: impl Fn(&SyntaxError),
) -> Result<Located<ParsedModule>, LocationError> {
    let mut parser = Parser::with_locations(source, Dialect::Bx).inspect_err(&report)?;
    parser.diagnostic_body_spans = Some(BTreeMap::new());
    let value = parser
        .module_with_imports(resolve)
        .map_err(|message| parser.failure(message))
        .inspect_err(report)
        .map_err(String::from)
        .map(|module| ParsedModule {
            module,
            body_spans: parser.diagnostic_body_spans.take().unwrap_or_default(),
        });
    parser.finish_locations(value)
}

/// Open declarations and binders belong to the current parser, not the AST.
#[derive(Default)]
pub(super) struct LocationBuilder {
    map: SourceMap,
    /// Leading comments keyed by the next significant token. Only comments
    /// attached to a declaration or use survive parsing.
    comments: BTreeMap<usize, Arc<LeadingComment>>,
    current: Option<usize>,
    active: Vec<BindingScope>,
}

impl LocationBuilder {
    /// Inline callbacks are re-lexed with function rules. Only byte offsets
    /// are shared with the original file, including the callback EOF.
    fn token(&self, token: Token<'_>) -> usize {
        self.map
            .tokens
            .partition_point(|span| span.end <= token.start)
    }

    /// The cursor can point into a combined `>>` or `>=` after consuming
    /// just the first angle. Otherwise stop before any trailing trivia.
    fn consumed_end(&self, tokens: &[Token<'_>], pos: usize) -> usize {
        let next = tokens[pos];
        if self
            .map
            .tokens
            .get(self.token(next))
            .is_some_and(|span| span.start < next.start)
        {
            next.start
        } else {
            let last = tokens[pos - 1];
            last.start + last.text.len()
        }
    }

    fn current(&mut self) -> Option<&mut DeclarationSpans> {
        self.map.declarations.get_mut(&self.current?)
    }
}

/// Collect a contiguous run of standalone comments of the same style.
/// Inner docs, decorative separators and comments after code do not attach.
fn leading_comment(
    source: &str,
    comments: &[LexedComment],
    mut next: usize,
) -> Option<LeadingComment> {
    let mut lines = Vec::new();
    let mut style = None;
    let end = comments.last()?.span.end;
    for comment in comments.iter().rev() {
        let span = comment.span;
        let gap = &source[span.end..next];
        if !gap.trim().is_empty()
            || gap.matches('\n').count() != 1
            || !source[..span.start]
                .bytes()
                .rev()
                .take_while(|&b| b != b'\n')
                .all(|b| b.is_ascii_whitespace())
        {
            break;
        }
        let raw = &source[span.start..span.end];
        if let Some(body) = raw.strip_prefix("/**").and_then(|s| s.strip_suffix("*/"))
            && !body.starts_with('*')
            && lines.is_empty()
        {
            let text = body
                .lines()
                .enumerate()
                .map(|(i, line)| {
                    // Strip continuation margins, not Markdown emphasis.
                    match line.trim_start() {
                        _ if i == 0 => line,
                        "*" => "",
                        rest => rest.strip_prefix("* ").unwrap_or(line),
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            return Some(LeadingComment {
                span,
                text: text.trim().to_owned(),
                is_doc: true,
            });
        }
        let Some(line) = raw.strip_prefix("//") else {
            break;
        };
        if line.starts_with('!') || line.starts_with("//") {
            break;
        }
        let is_doc = line.starts_with('/');
        if style.is_some_and(|s| s != is_doc) {
            break;
        }
        style = Some(is_doc);
        let text = line.strip_prefix('/').unwrap_or(line);
        lines.push(text.strip_prefix(' ').unwrap_or(text));
        next = span.start;
    }
    lines.reverse();
    Some(LeadingComment {
        is_doc: style?,
        span: SourceSpan { start: next, end },
        text: lines.join("\n").trim().to_owned(),
    })
}

impl<'s> Parser<'s> {
    /// Save original spans before the parser can split a combined ">>".
    pub(super) fn with_locations(source: &'s str, dialect: Dialect) -> Result<Self, SyntaxError> {
        let mut builder = LocationBuilder::default();
        let mut comments = Vec::new();
        let tokens = lex_with_comments(source, dialect, None, Some(&mut comments))?;
        for group in comments.chunk_by(|a, b| a.next_token == b.next_token) {
            let next = group[0].next_token;
            if let Some(comment) = leading_comment(source, group, tokens[next].start) {
                builder.comments.insert(next, Arc::new(comment));
            }
        }
        builder.map.tokens = tokens
            .iter()
            .filter(|t| !t.text.is_empty())
            .map(|t| SourceSpan {
                start: t.start,
                end: t.start + t.text.len(),
            })
            .collect();
        let mut parser = match dialect {
            Dialect::Bx => Self::from_tokens(source, tokens, false),
            Dialect::Dslx => outline::outline_from_tokens(source, tokens),
        };
        parser.locations = Some(Box::new(builder));
        Ok(parser)
    }

    /// Preserve completed locations even when a later production fails.
    pub(super) fn finish_locations<T>(
        self,
        result: Result<T, String>,
    ) -> Result<Located<T>, LocationError> {
        let mut map = self.locations.expect("source tracking enabled").map;
        if self.pos < map.tokens.len() {
            map.unparsed.push(self.pos..map.tokens.len());
        }
        let locations = Arc::new(map);
        match result {
            Ok(value) => Ok(Located { value, locations }),
            Err(message) => Err(LocationError {
                message,
                locations: Some(locations),
            }),
        }
    }

    pub(super) fn source_token(&self, pos: usize) -> Option<usize> {
        self.locations.as_ref().map(|b| b.token(self.tokens[pos]))
    }

    /// Do not interpret names in skipped or incomplete syntax as plain
    /// identifiers.
    pub(super) fn record_unparsed_since(&mut self, start: usize) {
        if let Some(b) = &mut self.locations
            && start < self.pos
        {
            b.map.unparsed.push(start..self.pos);
        }
    }

    /// Block callbacks follow function lexical rules: in `let a!=x;` the
    /// bang belongs to `a!`, not to the following operator. Preserve token
    /// IDs while moving that boundary to match the callback lexer.
    pub(super) fn record_callback_tokens(&mut self, tokens: &[Token<'_>]) {
        let Some(b) = &mut self.locations else { return };
        for &token in tokens.iter().filter(|t| t.text.ends_with('!')) {
            let id = b.token(token);
            let end = token.start + token.text.len();
            if b.map.tokens[id].end < end {
                b.map.tokens[id].end = end;
                b.map.tokens[id + 1].start = end;
            }
        }
    }

    /// Save byte ranges on the node while the parser still knows its bounds.
    /// A callback's local token numbers need not match the file's token IDs.
    pub(super) fn node_location(&self, start: usize, name: usize) -> NodeLocation {
        let Some(b) = &self.locations else {
            return NodeLocation::default();
        };
        let name_token = b.token(self.tokens[name]);
        NodeLocation::new(Some(NodeSpans {
            name: b.map.tokens[name_token],
            name_token,
            leading_comment: b.comments.get(&b.token(self.tokens[start])).cloned(),
            extent: SourceSpan {
                start: self.tokens[start].start,
                end: b.consumed_end(&self.tokens, self.pos),
            },
        }))
    }

    /// The initializer completes the extent shared by all names in this let.
    /// The parser has already rejected duplicate names and bounded nesting.
    pub(super) fn locate_let_pattern(
        &self,
        pattern: &mut BindingPattern,
        start: usize,
        names: &BTreeMap<String, usize>,
    ) {
        let locate = |binding: &mut BindingName| {
            if !binding.is_wildcard() {
                binding.location = self.node_location(start, names[&binding.name]);
            }
        };
        match pattern {
            BindingPattern::Name(binding) => locate(binding),
            BindingPattern::Tuple(fields) => {
                for field in fields {
                    self.locate_let_pattern(field, start, names);
                }
            }
            BindingPattern::Struct { fields, .. } => {
                for (_, binding) in fields {
                    locate(binding);
                }
            }
            BindingPattern::Rest => { /* No declaration. */ }
        }
    }

    /// A completed item includes visibility and any final semicolon.
    pub(super) fn item_location(&self) -> NodeLocation {
        let Some(b) = &self.locations else {
            return NodeLocation::default();
        };
        let Some(id) = b.current else {
            return NodeLocation::default();
        };
        self.node_location(b.map.declarations[&id].extent.start, id)
    }

    /// Constants and type aliases also occur within a function body.
    pub(super) fn value_location(&self, id: usize) -> NodeLocation {
        if self.in_function_body {
            self.node_location(id - 1, id)
        } else {
            self.item_location()
        }
    }

    /// Begin an item at its name so a partial item has a useful extent even
    /// before the closing delimiter is available.
    pub(super) fn begin_item(&mut self, start: usize, id: usize, public: bool) {
        self.begin_item_at(start, id, public, start + usize::from(public));
    }

    /// A test or property is introduced by its attribute rather than by
    /// the following function or block keyword.
    pub(super) fn begin_item_at(&mut self, start: usize, id: usize, public: bool, keyword: usize) {
        let Some(b) = &mut self.locations else { return };
        let name = self.tokens[id].text;
        if !is_dslx_member_name(name) || (self.dialect == Dialect::Bx && name == "_") {
            return;
        }
        b.map.declarations.insert(
            id,
            DeclarationSpans {
                leading_comment: b.comments.get(&start).cloned(),
                keyword: Some(keyword),
                extent: start..b.map.tokens.len(),
                signature: b.map.span(start..id + 1),
                parent: b.current,
                public,
                annotation: None,
                initializer: None,
            },
        );
        b.current = Some(id);
    }

    pub(super) fn record_signature(&mut self, annotation: Option<usize>) {
        self.record_signature_at(self.pos, annotation);
    }

    pub(super) fn record_signature_at(&mut self, end: usize, annotation: Option<usize>) {
        if let Some(b) = &mut self.locations
            && let Some(item) = b.current()
        {
            let last = self.tokens[end - 1];
            item.signature.end = last.start + last.text.len();
            item.annotation = annotation;
        }
    }

    pub(super) fn end_signature(&mut self) {
        if let Some(b) = &mut self.locations
            && let Some(item) = b.current()
        {
            let last = self.tokens[self.pos - 1];
            item.signature.end = last.start + last.text.len();
        }
    }

    pub(super) fn finish_item(&mut self) {
        if let Some(b) = &mut self.locations
            && let Some(item) = b.current()
        {
            item.extent.end = self.pos;
            b.current = item.parent;
        }
    }

    pub(super) fn record_member(&mut self, id: usize, annotation: Option<usize>) {
        if let Some(b) = &mut self.locations
            && let Some(parent) = b.current
        {
            b.map.declarations.insert(
                id,
                DeclarationSpans {
                    leading_comment: b.comments.get(&id).cloned(),
                    keyword: None,
                    extent: id..self.pos,
                    signature: b.map.span(id..self.pos),
                    parent: Some(parent),
                    public: false,
                    annotation,
                    initializer: None,
                },
            );
        }
    }

    pub(super) fn record_parameter(&mut self, id: usize, annotation: Option<usize>) {
        self.record_local(id, id..self.pos, id, annotation);
    }

    /// Capture parameter slots independently of bindings: a discard has a
    /// position in the signature but does not introduce a name.
    pub(super) fn value_parameters<T>(
        &mut self,
        mut parameter: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let mut names = Vec::new();
        let params = self.list(")", |p| {
            if let Some(id) = p.source_token(p.pos) {
                names.push(id);
            }
            parameter(p)
        })?;
        if let Some(b) = &mut self.locations
            && let Some(item) = b.current
        {
            b.map.value_parameters.insert(item, names);
        }
        Ok(params)
    }

    /// Keep only complete lists, keyed by the original file's token even
    /// inside a re-lexed callback.
    pub(super) fn record_call_arguments(
        &mut self,
        callee: usize,
        spans: impl Iterator<Item = SourceSpan>,
    ) {
        if let Some(b) = &mut self.locations {
            let id = b.token(self.tokens[callee]);
            b.map.calls.insert(id, spans.collect());
        }
    }

    /// Only a method's receiver takes its type from the enclosing impl.
    /// A local named `self` follows the ordinary binding rules.
    pub(super) fn record_receiver(&mut self, id: usize) {
        let Some(b) = &self.locations else { return };
        let target = b
            .current
            .and_then(|method| b.map.declarations[&method].parent)
            .and_then(|parent| b.map.declarations[&parent].annotation);
        self.record_parameter(id, target);
    }

    pub(super) fn record_value_binding(&mut self, id: usize, annotation: Option<usize>) {
        self.record_local(id, id - 1..self.pos, self.pos, annotation);
    }

    pub(super) fn record_value(&mut self, id: usize, annotation: Option<usize>) {
        if self.in_function_body {
            self.record_value_binding(id, annotation);
        } else {
            self.record_signature(annotation);
        }
    }

    /// Record the pattern and initializer independently; an initializer need
    /// not have the same type as any individual name in a pattern.
    pub(super) fn record_initializer(
        &mut self,
        id: usize,
        pattern: Range<usize>,
        equals: usize,
        name: Option<usize>,
    ) {
        let Some(b) = &mut self.locations else { return };
        let token = |pos: usize| b.token(self.tokens[pos]);
        let id = token(id);
        let spans = InitializerSpans {
            annotation: (pattern.end < equals).then(|| SourceSpan {
                start: self.tokens[pattern.end + 1].start,
                end: b.consumed_end(&self.tokens, equals),
            }),
            pattern: token(pattern.start)..token(pattern.end),
            value: ExpressionSpans {
                extent: token(equals + 1)..token(self.pos),
                name,
            },
        };
        if let Some(decl) = b.map.declarations.get_mut(&id) {
            decl.initializer = Some(spans);
        }
    }

    /// A discard is neither a declaration nor a reference.
    pub(super) fn record_wildcard(&mut self, id: usize) {
        if let Some(b) = &mut self.locations {
            b.map.wildcards.insert(b.token(self.tokens[id]));
        }
    }

    /// Retain a declaration's lexical extent.
    pub(super) fn record_local(
        &mut self,
        id: usize,
        extent: Range<usize>,
        visible: usize,
        annotation: Option<usize>,
    ) {
        let Some(b) = &mut self.locations else { return };
        let token = |pos: usize| b.token(self.tokens[pos]);
        let name = token(id);
        let signature = SourceSpan {
            start: self.tokens[extent.start].start,
            end: b.consumed_end(&self.tokens, extent.end),
        };
        let extent = token(extent.start)
            ..b.map
                .tokens
                .partition_point(|span| span.start < signature.end);
        b.active.push(BindingScope {
            name,
            extent: token(visible)..b.map.tokens.len(),
        });
        b.map.declarations.insert(
            name,
            DeclarationSpans {
                leading_comment: b.comments.get(&extent.start).cloned(),
                keyword: None,
                signature,
                extent,
                parent: b.current,
                public: false,
                annotation,
                initializer: None,
            },
        );
    }

    pub(super) fn scope_mark(&self) -> usize {
        self.locations.as_ref().map_or(0, |b| b.active.len())
    }

    /// End the region at the cursor even on error: a speculative parse may
    /// backtrack inside the enclosing body.
    pub(super) fn close_scope(&mut self, first: usize) {
        let Some(b) = &mut self.locations else { return };
        let end = b.token(self.tokens[self.pos]);
        for mut binding in b.active.drain(first..) {
            binding.extent.end = end;
            b.map.scopes.push(binding);
        }
    }

    /// Carry a comment across adjacent outer attributes, but not across
    /// blank lines or intervening comments.
    pub(super) fn record_attribute(&mut self, start: usize) {
        if let Some(b) = &mut self.locations
            && let Some(comment) = b.comments.remove(&start)
        {
            let gap = &self.source[b.map.tokens[self.pos - 1].end..self.tokens[self.pos].start];
            if gap.trim().is_empty() && gap.matches('\n').count() <= 1 {
                b.comments.insert(self.pos, comment);
            }
        }
    }

    pub(super) fn record_qualified(&mut self) {
        if let Some(b) = &mut self.locations {
            let id = b.token(self.tokens[self.pos - 1]);
            let head = b.token(self.tokens[self.pos - 3]);
            b.map.names.insert(id, NameSpans::Qualified { head });
        }
    }

    /// The selector's operand includes parentheses and prior projections but
    /// excludes the dot and the argument list of the current call.
    pub(super) fn record_selector(
        &mut self,
        id: usize,
        start: usize,
        name: Option<usize>,
        call: bool,
    ) {
        if let Some(b) = &mut self.locations {
            let extent = b.token(self.tokens[start])..b.token(self.tokens[id - 1]);
            let receiver = ExpressionSpans { extent, name };
            let id = b.token(self.tokens[id]);
            b.map
                .names
                .insert(id, NameSpans::Selector { receiver, call });
        }
    }

    pub(super) fn record_field_label(&mut self, id: usize, constructor: Option<usize>) {
        if let Some(b) = &mut self.locations
            && let Some(constructor) = constructor
        {
            let id = b.token(self.tokens[id]);
            b.map
                .names
                .insert(id, NameSpans::FieldLabel { constructor });
        }
    }

    /// A grouped use has one AST path per leaf but shares written prefixes.
    pub(super) fn record_use_path(&mut self, keyword: usize, binding: usize, path: &[usize]) {
        if let Some(b) = &mut self.locations {
            let leaf = *path.last().expect("nonempty use path");
            // A comment on a single leaf takes precedence over the group's.
            if let Some(comment) = b.comments.get(&keyword).cloned() {
                b.comments.entry(leaf).or_insert(comment);
            }
            for &id in path {
                b.map.names.insert(id, NameSpans::Use { leaf: id == leaf });
            }
            if binding != leaf {
                b.map.names.insert(binding, NameSpans::Use { leaf: true });
            }
            b.map.uses.insert(binding, path.to_vec());
        }
    }

    pub(super) fn record_import(&mut self, binding: usize, start: usize, end: usize) {
        if let Some(b) = &mut self.locations {
            b.map.imports.insert(binding, start..end);
        }
    }
}
