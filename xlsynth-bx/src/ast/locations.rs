// SPDX-License-Identifier: Apache-2.0

//! Declarations carry their own byte ranges. The file-level map indexes
//! written syntax by token, including syntax that has no surviving AST node.

use super::SourceSpan;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

/// A standalone comment attached to the following declaration. The byte
/// range includes the delimiters; the text omits them and normalizes newlines.
#[derive(Debug, Eq, PartialEq)]
pub struct LeadingComment {
    pub span: SourceSpan,
    pub text: String,
    /// Outer `///` or `/** ... */` documentation, as opposed to ordinary `//`.
    pub is_doc: bool,
}

/// Byte offsets in the original input, even if the node is later moved.
/// The name token also indexes detailed syntax in the originating source map.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeSpans {
    pub name: SourceSpan,
    pub extent: SourceSpan,
    pub name_token: usize,
    pub leading_comment: Option<Arc<LeadingComment>>,
}

/// Optional provenance, absent on synthesized nodes and when not requested.
/// Like `UnrollSpans`, this is not part of structural identity or hashing.
#[derive(Clone, Debug, Default, Eq)]
pub struct NodeLocation(Option<Arc<Option<NodeSpans>>>);

impl NodeLocation {
    pub(crate) fn new(spans: Option<NodeSpans>) -> Self {
        Self(Some(Arc::new(spans)))
    }

    /// Copies share a source site even when the parser did not retain spans.
    /// The key is valid only while a copy of this location is alive.
    pub(crate) fn site(&self) -> Option<usize> {
        self.0.as_ref().map(|site| Arc::as_ptr(site).addr())
    }

    pub fn as_ref(&self) -> Option<&NodeSpans> {
        self.0.as_deref()?.as_ref()
    }

    /// Return only explicit outer documentation, not ordinary line comments.
    pub fn doc_comment(&self) -> Option<&LeadingComment> {
        self.as_ref()?
            .leading_comment
            .as_deref()
            .filter(|c| c.is_doc)
    }
}

impl PartialEq for NodeLocation {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Hash for NodeLocation {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

/// A syntax tree and the source locations from the same parse.
#[derive(Debug)]
pub struct Located<T> {
    pub value: T,
    pub locations: Arc<SourceMap>,
}

/// A failed parse can still supply annotations for its parsed prefix.
/// A lexer failure has no token stream and therefore no source map.
#[derive(Debug)]
pub struct LocationError {
    pub message: String,
    pub locations: Option<Arc<SourceMap>>,
}

impl fmt::Display for LocationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LocationError {}

impl From<String> for LocationError {
    fn from(message: String) -> Self {
        Self {
            message,
            locations: None,
        }
    }
}

impl From<LocationError> for String {
    fn from(error: LocationError) -> Self {
        error.message
    }
}

/// A named declaration. The signature excludes the body or final semicolon.
/// A method's parent is the written impl, not the struct it implements.
#[derive(Debug)]
pub struct DeclarationSpans {
    /// Shared with the AST node when present, also available on partial items.
    pub leading_comment: Option<Arc<LeadingComment>>,
    /// The introducing keyword (or test attribute name) of an item. Fields,
    /// variants and lexical bindings have no introducing item keyword.
    pub keyword: Option<usize>,
    /// Significant tokens overlapping the declaration.
    pub extent: Range<usize>,
    /// Exact bytes, since an inner type can end partway through a `>>` token.
    pub signature: SourceSpan,
    pub parent: Option<usize>,
    pub public: bool,
    /// Final component of a written nominal type, return type, or impl target.
    /// A method receiver points to the target of its enclosing impl.
    pub annotation: Option<usize>,
    pub initializer: Option<InitializerSpans>,
}

/// A value definition retains its written left-hand side even if the AST
/// subsequently represents a simple let as a statement instead of a pattern.
#[derive(Debug)]
pub struct InitializerSpans {
    /// The binding pattern, without the optional type annotation.
    pub pattern: Range<usize>,
    /// Exact bytes of the written type, excluding the colon and equals sign.
    pub annotation: Option<SourceSpan>,
    pub value: ExpressionSpans,
}

/// A written operand, including grouping, with its outermost name or selector
/// when one exists. For `(x.f())` the name is `f`, not `x`.
#[derive(Debug)]
pub struct ExpressionSpans {
    pub extent: Range<usize>,
    pub name: Option<usize>,
}

/// Relationships between name tokens that are not preserved as separate
/// semantic nodes, e.g. the components of a qualified name stored as a String.
#[derive(Debug)]
pub enum NameSpans {
    Qualified {
        head: usize,
    },
    Selector {
        receiver: ExpressionSpans,
        call: bool,
    },
    FieldLabel {
        constructor: usize,
    },
    Use {
        /// The final path component or its alias, not a shared prefix.
        leaf: bool,
    },
}

/// One region in which a pattern or parameter is in scope. A loop can have
/// disjoint regions for its annotation and body, excluding its iterable.
#[derive(Clone, Debug)]
pub struct BindingScope {
    pub name: usize,
    pub extent: Range<usize>,
}

/// Source coordinates of declarations, binders and operands. Indices and
/// half-open ranges refer to the original significant tokens (no EOF), even
/// when a nested grammar uses a different token stream. Use `span` to get
/// UTF-8 byte offsets. Names are not resolved to declarations here.
#[derive(Debug, Default)]
pub struct SourceMap {
    pub tokens: Vec<SourceSpan>,
    /// Unparsed token ranges in source order, including skipped DSLX syntax
    /// and the suffix of an incomplete file.
    pub(crate) unparsed: Vec<Range<usize>>,
    /// Discard patterns are not references to declarations spelled `_`.
    pub(crate) wildcards: BTreeSet<usize>,
    /// Keyed by the name token, or the keyword for an impl.
    pub declarations: BTreeMap<usize, DeclarationSpans>,
    pub scopes: Vec<BindingScope>,
    pub names: BTreeMap<usize, NameSpans>,
    /// Final callee token (including method selectors) to the byte spans of
    /// written value arguments, excluding parametrics and the receiver.
    pub calls: BTreeMap<usize, Vec<SourceSpan>>,
    /// Callable declaration token to parameter name tokens in argument order.
    /// Discards occupy slots; receivers, clocks and resets do not.
    pub value_parameters: BTreeMap<usize, Vec<usize>>,
    /// Local use binding token to path components, including shared group
    /// prefixes but excluding any `as` alias.
    pub uses: BTreeMap<usize, Vec<usize>>,
    /// Local DSLX import name to the written module path (before any alias).
    pub imports: BTreeMap<usize, Range<usize>>,
}

impl SourceMap {
    /// Was this token skipped during recovery rather than parsed as syntax?
    pub fn is_unparsed(&self, id: usize) -> bool {
        let next = self.unparsed.partition_point(|range| range.end <= id);
        self.unparsed
            .get(next)
            .is_some_and(|range| range.contains(&id))
    }

    /// Convert a nonempty token range to its original byte range.
    pub fn span(&self, tokens: Range<usize>) -> SourceSpan {
        SourceSpan {
            start: self.tokens[tokens.start].start,
            end: self.tokens[tokens.end - 1].end,
        }
    }

    /// Read a token from the source snapshot used to parse this tree.
    pub fn word<'s>(&self, source: &'s str, id: usize) -> &'s str {
        let span = self.tokens[id];
        &source[span.start..span.end]
    }
}
