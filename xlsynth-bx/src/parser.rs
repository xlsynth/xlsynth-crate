// SPDX-License-Identifier: Apache-2.0

//! Parser for BX's structural declarations and DSLX-style value expressions.

mod locations;
pub(crate) use locations::parse_module_diagnostic;
pub use locations::parse_module_with_locations;
pub mod outline;
pub(crate) mod source_bytes;
mod test_declarations;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use xlsynth_pir::{IrBits, IrValue, validity::SignalKind};

use crate::BxWarningKind;
use crate::ast::{
    BinaryOp, BindingPattern, Block, BlockSource, BodyOrigins, BodySpans, CallSite, CallbackParam,
    ConstDef, EnumDef, EnumMember, Expr, ExternBlock, ExternFn, FoldCallback, ForIterable, ForLoop,
    ForSyntax, Function, InvariantDecl, InvariantLemma, LetBinding, LocatedName, MapExpr, MatchArm,
    MatchPattern, Module, NodeLocation, OutputCycles, Param, ParametricBinding, QuickCheckCases,
    SourceFile, SourcePosition, SourceSpan, StageAnnotation, StatementOrigin, Stmt, StructArgument,
    StructDef, StructParametricKind, StructSplat, TestKind, Type, TypeAlias,
    TypeParametricDeclaration, UnaryOp, UnrollFor, UnrollMap, UnrollSpans, UsePath, ValidityPath,
    ValidityRule, WidthSliceType,
};
use crate::ast::{
    ConstAssert, FOLD_ACCUMULATOR_NAME, FOLD_ELEMENT_NAME, MAP_BITS_ELEMENT_NAME, ScopeStatement,
};
use crate::scoped_bindings::ScopedBindings;

/// Bound recursive syntax, including DSLX use trees generated from a BX AST.
pub(crate) const MAX_SYNTAX_DEPTH: usize = 64;

/// A borrowed spelling and byte offset in the original UTF-8 input.
#[derive(Clone, Copy)]
pub(crate) struct Token<'s> {
    pub(crate) text: &'s str,
    pub(crate) start: usize,
    character: Option<u8>,
}

const SOURCE_START: SourcePosition = SourcePosition { line: 1, column: 1 };

/// Advance a diagnostic position across UTF-8 source text.
fn advance_position(start: SourcePosition, text: &str) -> SourcePosition {
    let line = start.line + text.bytes().filter(|&b| b == b'\n').count();
    let column = match text.rsplit_once('\n') {
        Some((_, suffix)) => 1 + suffix.chars().count(),
        None => start.column + text.chars().count(),
    };
    SourcePosition { line, column }
}

/// Convert a retained source span's byte offset into a diagnostic location.
pub(crate) fn source_position(source: &str, offset: usize) -> SourcePosition {
    advance_position(SOURCE_START, &source[..offset])
}

pub(crate) fn diagnostic(source: &str, offset: usize, message: &str) -> String {
    let SourcePosition { line, column } = source_position(source, offset);
    format!("{line}:{column}: {message}")
}

/// The parser's explanation and its original source range. A few auxiliary
/// checks produce a plain message without a token location.
#[derive(Debug)]
pub(crate) struct SyntaxError {
    location: Option<(SourcePosition, SourceSpan)>,
    message: String,
}

impl SyntaxError {
    fn at(source: &str, span: SourceSpan, message: &str) -> Self {
        Self {
            location: Some((source_position(source, span.start), span)),
            message: message.to_owned(),
        }
    }

    pub(crate) fn source_diagnostic(&self, path: &Path) -> crate::SourceDiagnostic {
        crate::SourceDiagnostic {
            file: path.to_owned(),
            span: self.location.map(|(_, span)| span),
            message: self.message.clone(),
            severity: crate::DiagnosticSeverity::Error,
        }
    }
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some((pos, _)) = self.location {
            write!(f, "{}:{}: ", pos.line, pos.column)?;
        }
        f.write_str(&self.message)
    }
}

impl From<SyntaxError> for String {
    fn from(error: SyntaxError) -> Self {
        error.to_string()
    }
}

impl std::error::Error for SyntaxError {}

fn identifier_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn dslx_identifier_tail(b: u8) -> bool {
    identifier_start(b) || b.is_ascii_digit() || matches!(b, b'!' | b'\'')
}

/// DSLX struct and field names can contain primes and exclamation marks.
pub fn is_dslx_member_name(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes.next().is_some_and(identifier_start) && bytes.all(dslx_identifier_tail)
}

/// Identifier words used for local BX names and generated function symbols.
pub(crate) fn is_identifier_word(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes.next().is_some_and(identifier_start)
        && bytes.all(|b| identifier_start(b) || b.is_ascii_digit())
}

/// Validate one label in the enclosing block's XLS and SystemVerilog namespace.
pub(crate) fn validate_block_assertion_label(label: &str, duplicate: bool) -> Result<(), String> {
    // XLS requires an identifier word even though SV allows '$'.
    if !is_identifier_word(label) || xlsynth_vast::is_system_verilog_keyword(label) {
        return Err(format!(
            "invalid block assertion label {label:?}: expected a non-keyword SystemVerilog identifier matching [A-Za-z_][A-Za-z0-9_]*"
        ));
    }
    if duplicate {
        return Err(format!("duplicate block assertion label '{label}'"));
    }
    Ok(())
}

/// Path components are identifier tokens in the DSLX `use` grammar.
pub(crate) fn is_use_identifier(text: &str) -> bool {
    is_dslx_member_name(text)
        && fixed_width(text).is_none()
        && !matches!(
            text,
            "as" | "const"
                | "const_assert!"
                | "else"
                | "enum"
                | "false"
                | "fn"
                | "for"
                | "if"
                | "impl"
                | "import"
                | "in"
                | "out"
                | "let"
                | "match"
                | "pub"
                | "proc"
                | "self"
                | "struct"
                | "trait"
                | "true"
                | "type"
                | "unroll_for!"
                | "use"
                | "mut"
                | "bits"
                | "token"
                | "uN"
                | "sN"
                | "xN"
                | "bool"
                | "chan"
                | "Self"
        )
}

/// DSLX accepts the special name `self` as a name definition or reference.
fn is_function_identifier(text: &str) -> bool {
    is_use_identifier(text) || text == "self"
}

/// DSLX match patterns introduce fresh identifiers outside the builtin
/// namespace.
pub(crate) fn is_match_binding_name(name: &str) -> bool {
    name != "_"
        && is_use_identifier(name)
        && !crate::check::is_dslx_builtin_type(name)
        && !crate::check::is_dslx_builtin_value(name)
}

/// DSLX permits `self` only at the head of a value path and `_` only after
/// a qualifier. Both spellings are valid in declarations.
pub(crate) fn validate_dslx_value_path(name: &str) -> Result<(), String> {
    let mut components = name.split("::");
    if components.next() == Some("_") {
        return Err("wildcard pattern '_' cannot be used as a reference".into());
    }
    if components.any(|member| member == "self") {
        return Err("expected an identifier after '::', got 'self'".into());
    }
    Ok(())
}

/// Pure BX expressions can refer to BX names and DSLX member spellings.
fn is_value_identifier(text: &str) -> bool {
    is_identifier(text) || is_function_identifier(text)
}

/// A local BX binding may use any identifier word other than reserved syntax.
pub(crate) fn is_identifier(text: &str) -> bool {
    let keyword = matches!(
        text,
        "use"
            | "pub"
            | "block"
            | "struct"
            | "extern"
            | "fn"
            | "reg"
            | "let"
            | "if"
            | "else"
            | "as"
            | "true"
            | "false"
            | "bool"
            | "bits"
            | "uN"
            | "sN"
            | "xN"
    );
    is_identifier_word(text)
        && !text.contains(['!', '\''])
        && !keyword
        && fixed_width(text).is_none()
}

/// Tokenize checked DSLX source, preserving identifier and call punctuation.
pub(crate) fn dslx_tokens(source: &str) -> Result<Vec<Token<'_>>, String> {
    lex(source, Dialect::Dslx, None).map_err(String::from)
}

/// Tokenize a module, or a callback span using the lexical rules of a local
/// function. Offsets always refer to the full source for diagnostics.
fn lex(
    source: &str,
    dialect: Dialect,
    function_body: Option<std::ops::Range<usize>>,
) -> Result<Vec<Token<'_>>, SyntaxError> {
    lex_with_comments(source, dialect, function_body, None)
}

/// A comment and the following significant token (possibly EOF).
struct LexedComment {
    span: SourceSpan,
    next_token: usize,
}

/// Only located parses retain comments. Capture their lexical boundaries
/// so strings and comment contents cannot introduce false docs.
fn lex_with_comments<'s>(
    source: &'s str,
    dialect: Dialect,
    function_body: Option<std::ops::Range<usize>>,
    mut comments: Option<&mut Vec<LexedComment>>,
) -> Result<Vec<Token<'s>>, SyntaxError> {
    let mut tokens = Vec::new();
    let callback = function_body.is_some();
    let span = function_body.unwrap_or(0..source.len());
    let bytes = &source.as_bytes()[..span.end];
    let mut i = span.start;
    let mut brace_depth = 0usize;
    // Functions, impls and enums end at a closing brace. Constants, assertions
    // and type aliases end at a semicolon outside braced expressions.
    let mut dslx_item = None;
    let mut signature_depth = 0usize;
    let mut in_function_body = false;
    while i < bytes.len() {
        let start = i;
        let rest = &source[i..span.end];
        let error = |length, message: &str| {
            SyntaxError::at(
                source,
                SourceSpan {
                    start,
                    end: start + length,
                },
                message,
            )
        };
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if rest.starts_with("//") {
            i += rest.find('\n').unwrap_or(rest.len());
            if let Some(comments) = &mut comments {
                let end = i - usize::from(bytes[i - 1] == b'\r');
                comments.push(LexedComment {
                    span: SourceSpan { start, end },
                    next_token: tokens.len(),
                });
            }
            continue;
        }
        if let Some(comment) = rest.strip_prefix("/*") {
            if dialect == Dialect::Bx && (dslx_item.is_some() || callback) {
                let message = match dslx_item {
                    Some("const") => "use a // comment in a constant",
                    Some("const_assert!") => "use a // comment in a constant assertion",
                    Some("enum") => "use a // comment in an enum",
                    Some("type") => "use a // comment in a type alias",
                    _ => "use a // comment in a function",
                };
                return Err(error(2, message));
            }
            let end = comment
                .find("*/")
                .ok_or_else(|| error(2, "unterminated block comment"))?;
            i += end + 4;
            if let Some(comments) = &mut comments {
                comments.push(LexedComment {
                    span: SourceSpan { start, end: i },
                    next_token: tokens.len(),
                });
            }
            continue;
        }
        let negative_number = b == b'-' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit);
        let mut character = None;
        if identifier_start(b) {
            i += 1;
            while i < bytes.len() && dslx_identifier_tail(bytes[i]) {
                // Keep `a!=b` as inequality, and `a.field!==b` as equality
                // on the DSLX field named `field!`.
                if dialect == Dialect::Bx
                    && dslx_item.is_none()
                    && !callback
                    && bytes[i..].starts_with(b"!=")
                    && !bytes[i..].starts_with(b"!==")
                {
                    break;
                }
                i += 1;
            }
        } else if b.is_ascii_digit() || negative_number {
            let magnitude = rest.strip_prefix('-').unwrap_or(rest);
            let (digits, radix) = radix_digits(magnitude);
            let digit_count = digits
                .chars()
                .take_while(|c| c.is_digit(radix) || (radix != 10 && *c == '_'))
                .count();
            i += rest.len() - digits.len() + digit_count;
        } else if dialect == Dialect::Dslx && b == b'\'' && scan_character(rest).is_none() {
            // DSLX also uses a standalone apostrophe token.
            i += 1;
        } else if b == b'\'' {
            let (value, len) =
                scan_character(rest).ok_or_else(|| error(1, "invalid byte character literal"))?;
            character = Some(value);
            i += len;
        } else if (dialect == Dialect::Dslx && matches!(b, b'"' | b'`'))
            || (b == b'"' && (brace_depth != 0 || dslx_item.is_some() || callback))
        {
            // An escaped quote or a delimiter in a string is part of the
            // literal. Preserve the original spelling for the outline.
            let mut escaped = false;
            let end = rest.as_bytes()[1..]
                .iter()
                .position(|&c| {
                    let closes = c == b && !escaped;
                    escaped = c == b'\\' && !escaped;
                    closes
                })
                .ok_or_else(|| error(1, "unterminated DSLX string"))?;
            i += end + 2;
        } else if b == b'"' {
            let end = rest[1..]
                .find(['"', '\n', '\r'])
                .ok_or_else(|| error(1, "unterminated symbol string"))?;
            i += end + 1;
            if bytes[i] != b'"' {
                return Err(error(1, "unterminated symbol string"));
            }
            i += 1;
        } else if dialect == Dialect::Dslx && rest.starts_with(">>") {
            // Separate closing angles in nested parametric type arguments.
            // Expressions in an outline retain their source spelling.
            i += 1;
        } else if rest.starts_with("..=") || rest.starts_with("...") {
            i += 3;
        } else if rest.starts_with(":=")
            || rest.starts_with("+:")
            || rest.starts_with("::")
            || rest.starts_with("->")
            || rest.starts_with("=>")
            || rest.starts_with("..")
            || rest.get(..2).and_then(BinaryOp::from_spelling).is_some()
        {
            i += 2;
        } else if b"#(){}[]:,.=;!&|^+-*/%<>".contains(&b) || (dialect == Dialect::Bx && b == b'@') {
            i += 1;
        } else {
            return Err(error(
                rest.chars().next().unwrap().len_utf8(),
                "unexpected character",
            ));
        }
        let text = &source[start..i];
        // DSLX consumes a trailing bang in a name even when '=' immediately
        // follows it. Keep BX's compact inequality spelling in block bodies.
        let item_start = brace_depth == 0
            && tokens
                .last()
                .is_none_or(|t: &Token| matches!(t.text, "pub" | ";" | "}" | "]"));
        match text {
            "fn" | "impl" | "const" | "const_assert!" | "enum" | "type"
                if item_start && dslx_item.is_none() =>
            {
                dslx_item = Some(text);
            }
            "(" | "[" if dslx_item == Some("fn") && !in_function_body => signature_depth += 1,
            ")" | "]" if dslx_item == Some("fn") && !in_function_body => {
                signature_depth = signature_depth.saturating_sub(1);
            }
            "{" => {
                // A braced value default follows '=' and a braced parametric
                // argument follows '<' or ',' in a signature type.
                if dslx_item == Some("fn")
                    && brace_depth == 0
                    && signature_depth == 0
                    && tokens
                        .last()
                        .is_some_and(|t| !matches!(t.text, "=" | "<" | ","))
                {
                    in_function_body = true;
                }
                brace_depth += 1;
            }
            "}" => brace_depth = brace_depth.saturating_sub(1),
            _ => { /* Other tokens do not enter or leave a definition. */ }
        }
        if brace_depth == 0
            && (matches!(
                (dslx_item, text),
                (Some("enum" | "impl"), "}") | (Some("const" | "const_assert!" | "type"), ";")
            ) || (in_function_body && text == "}"))
        {
            dslx_item = None;
            in_function_body = false;
        }
        tokens.push(Token {
            text,
            start,
            character,
        });
    }
    tokens.push(Token {
        text: "",
        start: span.end,
        character: None,
    });
    Ok(tokens)
}

/// The DSLX outline scanner additionally recognizes backtick strings and
/// standalone apostrophes.
#[derive(Clone, Copy, PartialEq)]
enum Dialect {
    Bx,
    Dslx,
}

/// Attributes for a test, an invariant, or an ordinary declaration.
enum DeclarationAttributes {
    Test {
        quickcheck: Option<QuickCheckCases>,
        keyword: usize,
        allowed: BTreeSet<BxWarningKind>,
    },
    Invariant {
        keyword: usize,
        allowed: BTreeSet<BxWarningKind>,
    },
    Ordinary {
        allowed_warnings: BTreeSet<BxWarningKind>,
        derives: BitMethods,
    },
}

/// Packing and unpacking are independent methods on a struct.
#[derive(Clone, Copy, Default)]
struct BitMethods {
    to_bits: bool,
    from_bits: bool,
}

impl BitMethods {
    fn any(self) -> bool {
        self.to_bits || self.from_bits
    }
}

/// Decode one DSLX byte character and return its value and token length.
fn scan_character(source: &str) -> Option<(u8, usize)> {
    let bytes = source.as_bytes();
    let (value, len) = match bytes.get(1)? {
        b'\\' => scan_byte_escape(&bytes[2..])?,
        value if value.is_ascii() && *value != b'\n' => (*value, 0),
        _ => return None,
    };
    (bytes.get(len + 2) == Some(&b'\'')).then_some((value, len + 3))
}

/// Read a DSLX byte escape after its backslash.
fn scan_byte_escape(bytes: &[u8]) -> Option<(u8, usize)> {
    match bytes {
        [b'x', high, low, ..] => Some((
            (char::from(*high).to_digit(16)? * 16 + char::from(*low).to_digit(16)?) as u8,
            3,
        )),
        [escaped, ..] => {
            let value = match escaped {
                b'n' => b'\n',
                b'r' => b'\r',
                b't' => b'\t',
                b'0' => 0,
                b'\\' | b'\'' | b'"' => *escaped,
                _ => return None,
            };
            Some((value, 1))
        }
        [] => None,
    }
}

/// Decode the UTF-8 bytes and escape sequences inside a DSLX string literal.
fn decode_byte_string(text: &str) -> Result<Vec<u8>, String> {
    let mut remaining = &text.as_bytes()[1..text.len() - 1];
    let mut value = Vec::new();
    while let [first, tail @ ..] = remaining {
        let mut buffer = [0; 4];
        let (decoded, next): (&[u8], &[u8]) = if *first != b'\\' {
            (std::slice::from_ref(first), tail)
        } else if let Some(unicode) = tail.strip_prefix(b"u{") {
            let close = unicode
                .iter()
                .take(7)
                .position(|byte| *byte == b'}')
                .ok_or("expected 1 to 6 hex digits and '}' in Unicode escape")?;
            let codepoint = std::str::from_utf8(&unicode[..close])
                .ok()
                .filter(|digits| digits.bytes().all(|digit| digit.is_ascii_hexdigit()))
                .and_then(|digits| u32::from_str_radix(digits, 16).ok())
                .and_then(char::from_u32)
                .ok_or("invalid Unicode escape in DSLX string")?;
            (
                codepoint.encode_utf8(&mut buffer).as_bytes(),
                &unicode[close + 1..],
            )
        } else {
            let (byte, len) = scan_byte_escape(tail).ok_or("invalid escape in DSLX string")?;
            buffer[0] = byte;
            (&buffer[..1], &tail[len..])
        };
        crate::check::validate_array_length(value.len().saturating_add(decoded.len()))?;
        value.extend_from_slice(decoded);
        remaining = next;
    }
    Ok(value)
}

/// Parse a source module without loading its imports. Imported spellings of
/// `f<a,b>(x)` are parsed as calls. Use [`crate::parse_module_with_options`] to
/// distinguish these calls from tuples of comparisons on imported constants,
/// distinguish an imported `zero!<callback>()` from the intrinsic
/// `zero!<Type>()`, resolve an imported type name in a block call, parse type
/// arguments to imported BX structs, distinguish a static slice from an
/// imported literal annotation in `x[A:4]`, or distinguish `head::from_bits`
/// and `head::to_bits` on a directly imported type from module functions.
/// Syntax diagnostics carry one-based line and column.
pub fn parse_module(source: &str) -> Result<Module, String> {
    parse_module_tracking(source, false)
}

pub(crate) fn parse_module_tracking(source: &str, retain_sources: bool) -> Result<Module, String> {
    let mut parser = Parser::new(source, false)?;
    parser.retain_sources = retain_sources;
    parser.module_with_imports(|_| None)
}

/// A parsed file and the body spans for checker diagnostics, keyed by local
/// name.
pub(crate) struct ParsedModule {
    pub(crate) module: Module,
    pub(crate) body_spans: BTreeMap<String, BodySpans>,
}

/// The syntax of template arguments and qualified calls supplied by imports.
#[derive(Default)]
pub(crate) struct ImportGrammar {
    pub(crate) templates: BTreeMap<String, CallArgumentGrammar>,
    /// Direct BX members refer to declarations already linked before the
    /// current module's block signatures and struct fields.
    pub(crate) bx_member_templates: BTreeSet<String>,
    pub(crate) type_structs: BTreeMap<String, Vec<StructParametricKind>>,
    pub(crate) native_map_import: bool,
    /// Heads with no available signature still admit provisional type
    /// arguments.
    pub(crate) unresolved: BTreeSet<String>,
}

/// Parse with the callable and type templates exported by the module's imports.
#[cfg(test)]
pub(crate) fn parse_with_imports(
    source: &str,
    templates: &BTreeMap<String, CallArgumentGrammar>,
    type_structs: &BTreeMap<String, Vec<StructParametricKind>>,
    native_map_import: bool,
) -> Result<Module, String> {
    let grammar = ImportGrammar {
        templates: templates.clone(),
        type_structs: type_structs.clone(),
        native_map_import,
        ..Default::default()
    };
    parse_with_grammar(source, grammar, false)
}

/// Parse a compilation unit with the grammar supplied by its imports.
pub(crate) fn parse_with_grammar(
    source: &str,
    grammar: ImportGrammar,
    retain_sources: bool,
) -> Result<Module, String> {
    let mut parser = Parser::new(source, false)?;
    parser.retain_sources = retain_sources;
    parser.module_with_imports(|_| Some(grammar))
}

/// Collect use leaves before parsing expressions that depend on import kinds.
pub(crate) fn module_uses(source: &str) -> Result<Vec<UsePath>, SyntaxError> {
    let mut paths = Vec::new();
    let mut parser = Parser::new(source, false)?;
    parser
        .scan_module_bindings(|path, _| paths.push(path))
        .map_err(|e| parser.failure(e))?;
    Ok(paths)
}

/// Parse a concrete value type printed by the DSLX type checker. In this
/// representation parentheses always delimit tuples, including singletons.
pub(crate) fn parse_value_type(source: &str) -> Result<Type, String> {
    let mut parser = Parser::new(source, true)?;
    let ty = parser.ty()?;
    if !parser.peek(0).is_empty() {
        return Err(parser.error("expected end of DSLX value type"));
    }
    crate::check::validate_structural_type(&ty)?;
    Ok(ty)
}

/// Read the structural DSLX subset with literal dimensions. Other
/// expressions and parametric applications require the native checker.
pub(crate) fn parse_written_concrete_type(source: &str) -> Option<Type> {
    // DSLX's kApproximateExpressionDepthLimit is exclusive. A leaf annotation
    // with a typed literal dimension adds five levels, counting the annotation
    // and both pairs of ParseTerm / ParseTermLhs for a literal such as u32:8.
    // Let DSLX decide near the limit, including for leaves with simpler syntax.
    const DSLX_EXPRESSION_DEPTH_LIMIT: usize = 64;
    const TYPED_DIMENSION_DEPTH: usize = 5;

    let mut parser = Parser::new(source, false).ok()?;
    let original = std::mem::take(&mut parser.tokens);
    let mut tuple_depth = 0usize;
    let mut i = 0;
    while i < original.len() {
        let token = original[i];
        parser.tokens.push(token);
        i += 1;
        if token.text == "(" {
            tuple_depth += 1;
            if tuple_depth + TYPED_DIMENSION_DEPTH >= DSLX_EXPRESSION_DEPTH_LIMIT {
                return None;
            }
        } else if token.text == ")" {
            tuple_depth = tuple_depth.checked_sub(1)?;
        } else if token.text == "[" {
            // Both a dimension inferred as u32 and an explicitly typed u32
            // literal have the same value. Keep the number for the type parser.
            if original.get(i)?.text == "u32" && original.get(i + 1)?.text == ":" {
                i += 2;
            }
            let literal = original.get(i)?.text;
            if original.get(i + 1)?.text != "]" {
                return None;
            }
            if !matches!(literal, "true" | "false") {
                let magnitude = normalized_integer(literal)?;
                let (digits, radix) = radix_digits(&magnitude);
                u32::from_str_radix(digits, radix).ok()?;
            } else if original[i - 1].text == ":" {
                return None;
            }
        }
    }
    if !parser.tokens.iter().all(|t| {
        matches!(t.text, "" | "(" | ")" | "," | "[" | "]" | "::")
            || is_dslx_member_name(t.text)
            || number_token(t.text)
    }) {
        return None;
    }
    parser.value_context = ValueContext::DslxItem;
    let ty = parser.ty().ok()?;
    parser.peek(0).is_empty().then_some(ty)
}

/// Cursor over the token stream, whose final element always represents EOF.
struct Parser<'s> {
    source: &'s str,
    /// Structured companion to an error traveling through legacy String APIs.
    last_error: RefCell<Option<SyntaxError>>,
    diagnostic_body_spans: Option<BTreeMap<String, BodySpans>>,
    locations: Option<Box<locations::LocationBuilder>>,
    retain_sources: bool,
    /// Wires (including in unrolled expressions) and assertions need a source
    /// snapshot even when the caller did not request IR source positions.
    needs_body_source: bool,
    diagnostic_source: Option<Arc<str>>,
    /// Last byte offset and line/column recorded for a diagnostic.
    position_cursor: (usize, SourcePosition),
    dialect: Dialect,
    tokens: Vec<Token<'s>>,
    /// Original angle tokens split during a speculative expression parse.
    saved_angle_tokens: Option<Vec<(usize, Token<'s>)>>,
    pos: usize,
    depth: usize,
    dslx_type_display: bool,
    value_context: ValueContext,
    /// A design block body or clocked test can call declarations later in
    /// the module. Other declaration scopes use source order.
    forward_callables: bool,
    /// Shared by all lexical scopes within one design block.
    instance_names: Option<HashSet<String>>,
    /// First label token in this declaration. Speculative parses of the
    /// same token are not duplicate source assertions.
    assertion_labels: HashMap<String, usize>,
    /// A function body and its nested scopes allow declarations and assertions.
    in_function_body: bool,
    /// Test functions reserve statement syntax for assertions even when a
    /// helper has the same name.
    test_function: Option<TestFunction>,
    /// Pure operands such as counted-loop iterables and map inputs permit
    /// lexical value scopes while keeping the enclosing identifier dialect.
    expression_grammar: ExpressionGrammar,
    /// A colon after a value in a subscript may introduce a slice limit.
    in_subscript: bool,
    /// Module declarations known to require ordinary map operand syntax in
    /// blocks. Some declarations (e.g. functions) are visible before use.
    module_shadows_block_map: bool,
    /// Until its use is reached, an imported map may be a callable or an enum.
    forward_map_import: bool,
    /// A native map function becomes visible in a declaration's types at its
    /// use. A BX member can already be linked from its dependency module.
    native_map_import: bool,
    /// Later function type parameters are visible in value and callback
    /// annotations. A type default uses only the prefix introduced at its
    /// declaration.
    forward_function_types: BTreeSet<&'s str>,
    /// Function and struct templates allow full expressions in their type
    /// dimensions.
    dependent_types: bool,
    /// Local template declarations disambiguate angle brackets from
    /// comparisons in a comma-separated expression list. Block callers can
    /// use function and block templates declared later in the source.
    callable_templates: BTreeMap<String, TemplateBinding>,
    /// Local and imported structs that accept at least one type argument.
    type_structs: BTreeMap<String, StructArgumentGrammar>,
    /// Names that can supply a type argument or a derived bit conversion.
    qualified_heads: BTreeMap<String, QualifiedHead>,
    /// Module aliases and use bindings that can start a named literal
    /// annotation.
    literal_type_heads: BTreeSet<String>,
    /// Module names in discarded literal types of the current item.
    overwritten_literal_types: BTreeSet<String>,
    /// Lexical bindings control which module grammar hints are visible.
    /// Keeping the hints intact lets one scope exit restore every shadow.
    visible_names: ScopedBindings<NameKind>,
    /// Module declarations that a match pattern can reference before their
    /// definition.
    match_module_names: BTreeSet<&'s str>,
    literal_type_context: LiteralTypeContext,
    /// The checker cannot see slices in discarded literal annotations.
    allow_static_slices: bool,
}

/// The visible declaration kind determines whether a name can annotate a
/// literal and whether a discarded annotation needs module lookup.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NameKind {
    /// A loop binder is visible in its annotation without changing how
    /// the enclosing block parses map operands.
    LoopAnnotationValue,
    LocalValue {
        shadows_type_parameter: bool,
    },
    ModuleValue,
    ModuleType,
    LocalType,
    TypeParameter,
}

/// Which parts of a nested literal annotation still require name resolution.
#[derive(Clone, Copy, PartialEq)]
enum LiteralTypeContext {
    /// The checker receives this type and its dimension expressions.
    Live,
    /// The literal's outer annotation supersedes this type.
    Overwritten,
    /// A computed dimension of an overwritten type resolves names in the
    /// scope of each operand, without evaluating the expression.
    DiscardedExpression,
}

/// A binding can be a callable template itself, or a module exporting
/// templates. The syntax-only parser has no member list for a use binding.
struct TemplateBinding {
    direct: Option<(usize, CallArgumentGrammar)>,
    members: Option<BTreeMap<String, CallArgumentGrammar>>,
    may_be_bx_member: bool,
}

impl TemplateBinding {
    fn local(start: usize, grammar: CallArgumentGrammar) -> Self {
        Self {
            direct: Some((start, grammar)),
            members: Some(BTreeMap::new()),
            may_be_bx_member: false,
        }
    }
}

/// Which argument syntax can occur in a callable's angle brackets.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallArgumentGrammar {
    Values,
    Types,
    Mixed,
}

impl CallArgumentGrammar {
    /// Callback names follow the value grammar. Only type slots admit bare
    /// type annotations such as tuples and parameterized records.
    pub(crate) fn from_formals(is_type: impl Iterator<Item = bool>) -> Self {
        let mut has_types = false;
        let mut has_values = false;
        for ty in is_type {
            has_types |= ty;
            has_values |= !ty;
        }
        match (has_types, has_values) {
            (false, _) => Self::Values,
            (true, false) => Self::Types,
            (true, true) => Self::Mixed,
        }
    }
}

/// Lambdas use DSLX function grammar. Inside a BX block they can also
/// project a BX struct field named `out`.
#[derive(Clone, Copy, PartialEq)]
enum ValueContext {
    Block,
    /// Functions, module constants, enums and type aliases use DSLX value
    /// grammar.
    DslxItem,
    BlockLambda,
}

/// Pure block scopes allow lexical lets while retaining BX fold precedence.
#[derive(Clone, Copy, PartialEq)]
enum ExpressionGrammar {
    Block,
    BlockScope,
    DslxOperand,
}

/// Test functions are non-callable, but a QuickCheck still has a value tail.
#[derive(Clone, Copy, PartialEq)]
enum TestFunction {
    Unit,
    QuickCheck,
}

/// Where a value scope occurs determines its let and trailing-call syntax.
#[derive(Clone, Copy, PartialEq)]
enum ValueScopeKind {
    StatementBody,
    Property,
    Nested,
    BlockExpression,
}

/// The depth of a parsed type includes both tuple and array constructors.
struct ParsedType {
    value: Type,
    depth: usize,
    /// The nominal head of this type, excluding its arguments.
    name_token: Option<usize>,
}

/// A typed name before its enclosing declaration establishes its scope.
struct ParsedParam {
    name: String,
    ty: ParsedType,
}

impl ParsedParam {
    fn into_param(self, location: NodeLocation) -> Param {
        Param {
            location,
            name: self.name,
            ty: self.ty.value,
        }
    }
}

/// Preserve concrete struct applications and track the depth of computed
/// arguments.
enum StructArguments {
    Concrete(Vec<u32>),
    Computed {
        args: Vec<Expr>,
        height: usize,
    },
    Types {
        args: Vec<Type>,
        height: usize,
    },
    Mixed {
        args: Vec<StructArgument>,
        height: usize,
    },
}

/// The grammar of an application that can contain a type argument. Other
/// struct names follow the expression grammar used for DSLX value parameters.
#[derive(Clone)]
enum StructArgumentGrammar {
    Types,
    Mixed(Arc<[StructParametricKind]>),
}

impl StructArgumentGrammar {
    fn from_kinds(kinds: &[StructParametricKind]) -> Option<Self> {
        if !kinds.contains(&StructParametricKind::Type) {
            None
        } else if kinds.contains(&StructParametricKind::Value) {
            Some(Self::Mixed(kinds.into()))
        } else {
            Some(Self::Types)
        }
    }
}

/// The explicit fields and optional final base in a struct literal.
struct StructMembers {
    fields: Vec<(String, Expr)>,
    base: Option<Box<StructSplat>>,
}

/// Parsed value arguments and their starting tokens for struct-literal
/// validation.
struct ParsedAngleArguments {
    args: Vec<Expr>,
    starts: Vec<usize>,
    height: usize,
}

/// Contents of braces before determining whether they form a guard or a value.
struct Body {
    statements: Vec<Stmt>,
    origins: Vec<StatementOrigin>,
    statement_spans: Vec<SourceSpan>,
    /// Narrow let diagnostics to their initializer while preserving the full
    /// statement ranges consumed by deferred-wire and timing diagnostics.
    initializer_spans: Vec<(usize, SourceSpan)>,
    output: Option<(ParsedExpr, SourceSpan)>,
}

/// A let pattern and annotation before introducing its names into scope.
struct LetHead {
    start: usize,
    pattern_end: usize,
    pattern: BindingPattern,
    ty: Option<ParsedType>,
    names: BTreeMap<String, usize>,
}

/// A block binding or wire driver and its optional value expression range.
struct ParsedBindingStatement {
    statement: Stmt,
    height: usize,
    initializer: Option<SourceSpan>,
}

/// Both loop spellings parse their patterns together so the element and carry
/// cannot bind the same name.
struct LoopHead {
    element: BindingPattern,
    accumulator: BindingPattern,
    names: BTreeMap<String, usize>,
    annotation: Option<(Type, Type)>,
}

/// Local statements and the final expression expanded in each unrolled
/// iteration.
struct UnrolledBody {
    statements: Vec<Stmt>,
    spans: UnrollSpans,
    result: Expr,
    height: usize,
}

/// Unrolled loops report duplicate binders at the repeated name. Other
/// binding sites retain their pattern diagnostic.
#[derive(Clone, Copy)]
enum PatternSite {
    UnrolledLoop,
    Binding,
}

/// A block's inferred types and explicit value and callable formals.
#[derive(Default)]
struct BlockParametrics {
    type_params: Vec<String>,
    type_parametric_declarations: Vec<TypeParametricDeclaration>,
    callback_params: Vec<CallbackParam>,
    value_parametrics: Vec<ParametricBinding>,
}

/// Retains the built tree's height until its parent is constructed. Syntactic
/// nesting alone cannot bound a left-associative expression tree.
struct ParsedExpr {
    value: Expr,
    height: usize,
    spelling: ExprSpelling,
    /// The outermost written name or selector, preserved through grouping.
    name_token: Option<usize>,
}

/// A call operand and the source range that produced it.
struct ParsedArgument {
    expr: ParsedExpr,
    span: SourceSpan,
}

/// A parsed call before the caller decides whether it is a value expression
/// or an assertion statement.
struct ParsedCall {
    name: String,
    args: Vec<ParsedArgument>,
}

impl ParsedCall {
    fn into_expr(self, parser: &Parser<'_>, site: CallSite) -> Result<ParsedExpr, String> {
        parser.aggregate(self.args.into_iter().map(|arg| arg.expr), |args| {
            Expr::Call {
                site,
                name: self.name,
                args,
            }
        })
    }
}

/// A lambda's value binder and optional type written at its declaration.
struct LambdaParameter {
    name: String,
    ty: Option<Type>,
}

/// Canonical spellings of patterns checked for duplicates in one match.
#[derive(Default)]
struct MatchPatternSpellings {
    current: String,
    seen: BTreeSet<String>,
    bindings: BTreeSet<String>,
}

/// A forward import can require both ordinary and builtin interpretations
/// of a map call, including when both accept a range argument.
#[derive(Clone, Copy, PartialEq)]
enum MapOperandSyntax {
    SpecializeRange,
    OrdinaryArguments,
    BuiltinOnly,
}

/// Map admits these callback spellings outside the ordinary expression grammar.
enum MapCallbackSyntax {
    Ordinary,
    SpecializedFunction,
    BitMethod { separator: usize },
}

/// Both conversions can be map callbacks. Only unpacking has associated call
/// syntax.
enum BitMethodUse {
    Call,
    MapCallback,
}

/// Distinguishes type names and qualified extern callbacks during parsing.
#[derive(Clone, Copy, Default)]
struct QualifiedHead {
    is_type: bool,
    extern_methods: BitMethods,
}

/// Source distinctions needed for DSLX postfix and comparison precedence.
#[derive(Clone, Copy, PartialEq)]
enum ExprSpelling {
    Ordinary,
    Parenthesized,
    AnnotatedLiteral,
    /// A unary operator's conditional operand permits a trailing projection.
    ConditionalUnaryOperand,
}

/// The evaluation mode of a match or an entire if/else-if chain.
#[derive(Clone, Copy, PartialEq)]
enum ConditionalKind {
    Runtime,
    Const,
}

/// Distinguishes a struct constructor from a brace terminating the subject
/// of a conditional, range, or match.
#[derive(Clone, Copy, PartialEq)]
enum Braces {
    Struct,
    Body,
    UnrollIterable,
    MatchArms,
}

impl ParsedExpr {
    fn leaf(value: Expr) -> Self {
        Self {
            value,
            height: 1,
            spelling: ExprSpelling::Ordinary,
            name_token: None,
        }
    }

    /// Preserve direct range bounds for consumers that iterate without first
    /// constructing the array.
    fn into_iterable(self) -> (ForIterable, usize) {
        match self.value {
            Expr::Range {
                start,
                limit,
                inclusive,
            } => (
                ForIterable::Range {
                    start: *start,
                    limit: *limit,
                    inclusive,
                },
                self.height - 1,
            ),
            expr => (ForIterable::Array(expr), self.height),
        }
    }
}

/// Scan a declaration's formal kinds, skipping nested annotations and defaults.
fn declared_parametrics<'s>(
    tokens: &[Token<'s>],
    is_formal_name: fn(&str) -> bool,
) -> Vec<(&'s str, StructParametricKind)> {
    let mut next_formal = true;
    let mut groups = 0usize;
    let mut angles = 0usize;
    let mut names = Vec::new();
    for ts in tokens.windows(3) {
        let text = ts[0].text;
        if next_formal && is_formal_name(text) {
            let kind = if ts[1].text != ":" || ts[2].text == "type" {
                StructParametricKind::Type
            } else {
                StructParametricKind::Value
            };
            names.push((text, kind));
        }
        next_formal = false;
        match text {
            "(" | "[" | "{" => groups += 1,
            ")" | "]" | "}" => groups = groups.saturating_sub(1),
            "<" if groups == 0 => angles += 1,
            ">" | ">=" | ">>" if groups == 0 => {
                let Some(remaining) = angles.checked_sub(if text == ">>" { 2 } else { 1 }) else {
                    break;
                };
                angles = remaining;
            }
            "," if groups == 0 && angles == 0 => next_formal = true,
            _ => { /* Other tokens do not delimit formals. */ }
        }
    }
    names
}

impl<'s> Parser<'s> {
    fn new(source: &'s str, dslx_type_display: bool) -> Result<Self, SyntaxError> {
        let tokens = lex(source, Dialect::Bx, None)?;
        Ok(Self::from_tokens(source, tokens, dslx_type_display))
    }

    /// Pre-scan BX declarations to disambiguate parametric calls and types.
    fn from_tokens(source: &'s str, tokens: Vec<Token<'s>>, dslx_type_display: bool) -> Self {
        let mut callable_templates = BTreeMap::new();
        let mut type_structs = BTreeMap::new();
        let mut literal_type_heads = BTreeSet::new();
        let mut braces = 0usize;
        for (index, ts) in tokens.windows(3).enumerate() {
            match (ts[0].text, ts[1].text, ts[2].text) {
                ("{", _, _) => braces += 1,
                ("}", _, _) => braces = braces.saturating_sub(1),
                ("type", name, "=") if braces == 0 && is_function_identifier(name) => {
                    literal_type_heads.insert(name.to_owned());
                }
                ("block", name, "<") | ("fn", name, "<") if braces == 0 => {
                    let is_name = if ts[0].text == "fn" {
                        is_function_identifier
                    } else {
                        is_identifier
                    };
                    let formals = declared_parametrics(&tokens[index + 3..], is_name);
                    let grammar = CallArgumentGrammar::from_formals(
                        formals
                            .into_iter()
                            .map(|(_, kind)| kind == StructParametricKind::Type),
                    );
                    callable_templates.insert(
                        name.to_owned(),
                        TemplateBinding::local(ts[1].start, grammar),
                    );
                }
                ("struct", name, "<") if braces == 0 => {
                    let kinds: Vec<_> = declared_parametrics(&tokens[index + 3..], is_identifier)
                        .into_iter()
                        .map(|(_, kind)| kind)
                        .collect();
                    if let Some(grammar) = StructArgumentGrammar::from_kinds(&kinds) {
                        type_structs.insert(name.to_owned(), grammar);
                    }
                }
                _ => { /* Other tokens do not identify a callable template. */ }
            }
        }
        Self {
            source,
            last_error: RefCell::default(),
            diagnostic_body_spans: None,
            locations: None,
            retain_sources: false,
            needs_body_source: false,
            diagnostic_source: None,
            position_cursor: (0, SOURCE_START),
            dialect: Dialect::Bx,
            tokens,
            saved_angle_tokens: None,
            pos: 0,
            depth: 0,
            dslx_type_display,
            value_context: ValueContext::Block,
            forward_callables: false,
            instance_names: None,
            assertion_labels: HashMap::new(),
            in_function_body: false,
            test_function: None,
            expression_grammar: ExpressionGrammar::Block,
            in_subscript: false,
            module_shadows_block_map: false,
            forward_map_import: false,
            native_map_import: false,
            forward_function_types: BTreeSet::new(),
            dependent_types: false,
            callable_templates,
            type_structs,
            qualified_heads: BTreeMap::new(),
            literal_type_heads,
            overwritten_literal_types: BTreeSet::new(),
            visible_names: ScopedBindings::default(),
            match_module_names: BTreeSet::new(),
            literal_type_context: LiteralTypeContext::Live,
            allow_static_slices: false,
        }
    }

    /// Advance from the preceding diagnostic site so many sites on one line
    /// take linear work in total.
    fn position_at(&mut self, offset: usize) -> SourcePosition {
        let (start, position) = self.position_cursor;
        let position = advance_position(position, &self.source[start..offset]);
        self.position_cursor = (offset, position);
        position
    }

    /// Record the callee before parsing its arguments advances the cursor.
    fn call_site(&mut self, token: usize) -> CallSite {
        CallSite(Some(self.position_at(self.tokens[token].start)))
    }

    /// Report excessive nesting before recursion consumes the host thread
    /// stack.
    fn nested<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.depth >= MAX_SYNTAX_DEPTH {
            return Err(self.error(&format!("syntax nesting exceeds {MAX_SYNTAX_DEPTH} levels")));
        }
        self.depth += 1;
        let result = parse(self);
        self.depth -= 1;
        result
    }

    fn peek(&self, n: usize) -> &'s str {
        self.tokens.get(self.pos + n).map_or("", |t| t.text)
    }

    /// Leave the quoted token in place for diagnostics while validating its
    /// contents.
    fn peek_quoted_string(&self) -> Option<&'s str> {
        self.peek(0).strip_prefix('"')?.strip_suffix('"')
    }

    fn eat(&mut self, text: &str) -> bool {
        if self.peek(0) == text {
            self.pos += 1;
            true
        } else if text == ">" && matches!(self.peek(0), ">>" | ">=") {
            // In a type argument list, consume just the closing angle. This
            // leaves the outer '>' of zero!<Packet<2>>() or the '=' of a let.
            let token = &mut self.tokens[self.pos];
            if let Some(saved) = &mut self.saved_angle_tokens {
                saved.push((self.pos, *token));
            }
            token.text = &token.text[1..];
            token.start += 1;
            true
        } else {
            false
        }
    }

    /// Consume the attribute prefix through its name, leaving arguments and the
    /// closing bracket.
    fn eat_attribute_start(&mut self, name: &str) -> bool {
        if self.peek(0) == "#" && self.peek(1) == "[" && self.peek(2) == name {
            self.pos += 3;
            true
        } else {
            false
        }
    }

    /// Leave the opening angle for the same argument parser as bare `<...>`.
    fn eat_turbofish(&mut self) -> bool {
        self.peek(1) == "<" && self.eat("::")
    }

    /// Number of tokens in an optional empty parametric list (`<>` or
    /// `::<>`). Calls and named callbacks use the same lookahead.
    fn empty_parametric_len(&self, start: usize) -> usize {
        let angle = start + usize::from(self.peek(start) == "::");
        if self.peek(angle) == "<" && self.peek(angle + 1) == ">" {
            angle + 2 - start
        } else {
            0
        }
    }

    /// Recognize `f(x)`, `f<>(x)`, and `f::<>(x)` as ordinary calls,
    /// regardless of the name's binding.
    fn ordinary_call_ahead(&self) -> bool {
        self.peek(self.empty_parametric_len(0)) == "("
    }

    /// Whether this opening angle is explicitly prefixed with `::`.
    fn turbofish_at(&self, angle: usize) -> bool {
        angle > 0 && self.tokens[angle].text == "<" && self.tokens[angle - 1].text == "::"
    }

    /// Match the propagated error so a failed speculative parse cannot supply
    /// a range for an unrelated validation failure.
    fn failure(&self, message: String) -> SyntaxError {
        self.last_error
            .take()
            .filter(|error| error.to_string() == message)
            .unwrap_or(SyntaxError {
                location: None,
                message,
            })
    }

    fn remember_error(&self, error: SyntaxError) -> String {
        let message = error.to_string();
        self.last_error.replace(Some(error));
        message
    }

    /// Report the complete token at a saved byte offset, including empty EOF.
    fn error_at(&self, offset: usize, message: &str) -> String {
        let index = self.tokens.partition_point(|token| token.start < offset);
        let length = self
            .tokens
            .get(index)
            .filter(|t| t.start == offset)
            .map_or(0, |token| token.text.len());
        self.remember_error(SyntaxError::at(
            self.source,
            SourceSpan {
                start: offset,
                end: offset + length,
            },
            message,
        ))
    }

    fn error_at_position(&self, position: SourcePosition, message: &str) -> String {
        let offset = crate::source_diagnostic::byte_offset(self.source, position)
            .expect("parser position belongs to its input");
        self.error_at(offset, message)
    }

    fn error(&self, message: &str) -> String {
        let token = self.tokens[self.pos];
        if self.dialect == Dialect::Bx
            && token.text == "#"
            && self.peek(1) == "["
            && self.peek(2) == "allow"
        {
            return self.error_at(
                token.start,
                "place a BX warning attribute before the declaration, including its optional 'pub'",
            );
        }
        if self.dialect == Dialect::Bx && token.text == "#" && self.peek(1) == "!" {
            return self.error_at(token.start, "write #![...] at the top level of the BX file");
        }
        let found = if token.text.is_empty() {
            "end of input"
        } else {
            token.text
        };
        self.error_at(token.start, &format!("{message}, found '{found}'"))
    }

    fn expect(&mut self, text: &str) -> Result<(), String> {
        if self.eat(text) {
            Ok(())
        } else {
            Err(self.error(&format!("expected '{text}'")))
        }
    }

    fn dslx_value_grammar(&self) -> bool {
        self.value_context != ValueContext::Block
    }

    /// Whether the current scope has a binding for the builtin map name.
    fn map_shadowed(&self) -> bool {
        if self.forward_callables {
            self.module_shadows_block_map || self.has_body_binding("map")
        } else {
            self.visible_name("map").is_some()
        }
    }

    /// Block bodies see forward declarations and imported names. Function
    /// bodies use the bindings visible at their declaration.
    fn fold_shadowed(&self, name: &str) -> bool {
        self.visible_name(name).is_some()
            || (self.forward_callables
                && (self.match_module_names.contains(name)
                    || self.callable_templates.contains_key(name)))
    }

    /// Close source extents and restore lexical bindings even on a failed
    /// parse.
    fn with_name_scope<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let names = self.visible_names.mark();
        let scope = self.scope_mark();
        let result = parse(self);
        self.close_scope(scope);
        self.visible_names.restore(names);
        result
    }

    /// Preserve any existing body binding's effect on block map syntax.
    fn bind_loop_annotation_value(&mut self, name: &str) {
        if self.has_body_binding(name) {
            self.bind_local_value(name);
        } else {
            self.bind_local(name, NameKind::LoopAnnotationValue);
        }
    }

    fn bind_local_value(&mut self, name: &str) {
        // Don't capture a forward declaration: type defaults temporarily
        // disable lookahead and only see the preceding formals.
        let shadows_type_parameter = self.has_declared_type_parameter(name);
        self.bind_local(
            name,
            NameKind::LocalValue {
                shadows_type_parameter,
            },
        );
    }

    /// Look up a name with the current function header's forward type scope.
    fn visible_name(&self, name: &str) -> Option<NameKind> {
        let kind = self.visible_names.get(name).copied();
        if matches!(
            kind,
            None | Some(NameKind::ModuleValue | NameKind::ModuleType)
        ) && self.forward_function_types.contains(name)
        {
            Some(NameKind::TypeParameter)
        } else {
            kind
        }
    }

    /// A local hides syntax hints from the module, including hints for
    /// members of a shadowed import.
    fn has_local_binding(&self, name: &str) -> bool {
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        !matches!(
            self.visible_name(head),
            None | Some(NameKind::ModuleValue | NameKind::ModuleType)
        )
    }

    /// In a loop annotation the binders are visible as values, but the
    /// surrounding block still determines the operand grammar for map.
    fn has_body_binding(&self, name: &str) -> bool {
        matches!(
            self.visible_name(name),
            Some(NameKind::LocalValue { .. } | NameKind::LocalType | NameKind::TypeParameter)
        )
    }

    /// Only a visible template can disambiguate argument syntax.
    fn visible_template(&self, name: &str) -> Option<&TemplateBinding> {
        let binding = self.callable_templates.get(name)?;
        // A block lambda changes expression grammar, not import visibility.
        let forward = self.forward_callables
            || self.value_context != ValueContext::DslxItem && binding.may_be_bx_member;
        if self.has_local_binding(name)
            || !forward
                && binding
                    .direct
                    .is_some_and(|(start, _)| start > self.tokens[self.pos].start)
        {
            return None;
        }
        Some(binding)
    }

    fn is_visible_value(&self, name: &str) -> bool {
        matches!(
            self.visible_name(name),
            Some(
                NameKind::LoopAnnotationValue | NameKind::LocalValue { .. } | NameKind::ModuleValue
            )
        )
    }

    fn in_discarded_function_dimension(&self) -> bool {
        self.in_function_body
            && self.literal_type_context == LiteralTypeContext::DiscardedExpression
    }

    /// Whether this item has already declared a type parameter of this name.
    fn has_declared_type_parameter(&self, name: &str) -> bool {
        matches!(
            self.visible_names.get(name),
            Some(
                NameKind::TypeParameter
                    | NameKind::LocalValue {
                        shadows_type_parameter: true
                    }
            )
        )
    }

    /// Outside function bodies, keep parsing e.g. `T:0` as a typed pattern
    /// after `let T = x;`. The sole binding is the value; the checker diagnoses
    /// its use as a type.
    fn has_type_parameter_syntax(&self, name: &str) -> bool {
        if self.in_function_body {
            self.visible_name(name) == Some(NameKind::TypeParameter)
        } else {
            self.has_declared_type_parameter(name) || self.forward_function_types.contains(name)
        }
    }

    fn literal_type_head(&self, name: &str) -> bool {
        self.literal_type_heads.contains(name)
            || self.visible_name(name) == Some(NameKind::LocalType)
    }

    fn bind_local(&mut self, name: &str, kind: NameKind) {
        if self.visible_names.get(name) != Some(&kind) {
            self.visible_names.bind(name.to_owned(), kind);
        }
    }

    /// A wildcard in a loop or lambda discards its value without binding a
    /// name.
    fn bind_pattern_name(&mut self, name: &str) {
        if name != "_" {
            self.bind_local_value(name);
        }
    }

    fn identifier_predicate(&self) -> fn(&str) -> bool {
        if self.dslx_value_grammar() {
            is_function_identifier
        } else {
            is_identifier
        }
    }

    /// Simple block binders can name hardware. Tuple members are lexical
    /// values and can use primes and bangs in either dialect.
    fn pattern_identifier_predicate(&self, dslx_tuple_patterns: bool) -> fn(&str) -> bool {
        if self.peek(0) != "(" {
            self.identifier_predicate()
        } else if dslx_tuple_patterns {
            is_function_identifier
        } else {
            is_value_identifier
        }
    }

    fn ident(&mut self) -> Result<String, String> {
        self.take_identifier(self.identifier_predicate())
    }

    fn take_identifier(&mut self, valid: fn(&str) -> bool) -> Result<String, String> {
        let text = self.peek(0);
        if valid(text) && (!self.dslx_value_grammar() || is_function_identifier(text)) {
            self.pos += 1;
            Ok(text.to_owned())
        } else {
            Err(self.error("expected identifier"))
        }
    }

    /// Find imports and module names visible to callback builtins and match
    /// patterns.
    fn scan_module_bindings(
        &mut self,
        mut visit: impl FnMut(UsePath, usize),
    ) -> Result<(), String> {
        let mut depth = 0usize;
        let mut bindings = BTreeSet::new();
        let mut paths = Vec::new();
        while !self.peek(0).is_empty() {
            let token = self.tokens[self.pos];
            self.pos += 1;
            match token.text {
                "{" => depth += 1,
                "}" => depth = depth.saturating_sub(1),
                "#" if depth == 0
                    && self.peek(0) == "["
                    && matches!(self.peek(1), "test" | "quickcheck" | "invariant") =>
                {
                    // Test names never bind call targets, including the map
                    // builtin. Skip optional QuickCheck arguments as well.
                    self.pos += 2;
                    while !matches!(self.peek(0), "]" | "") {
                        self.pos += 1;
                    }
                    if self.eat("]") && matches!(self.peek(0), "fn" | "block") {
                        self.pos += 1;
                    }
                }
                "fn" | "block" | "struct" | "const" | "enum" | "type"
                    if depth == 0 && is_function_identifier(self.peek(0)) =>
                {
                    if self.peek(1) != "::" {
                        self.match_module_names.insert(self.peek(0));
                    }
                    if matches!(token.text, "struct" | "type") {
                        self.qualified_heads
                            .entry(self.peek(0).to_owned())
                            .or_default()
                            .is_type = true;
                    } else if token.text == "fn"
                        && self.peek(1) == "::"
                        && matches!(self.peek(2), "to_bits" | "from_bits")
                    {
                        let method = self.peek(2);
                        let methods = &mut self
                            .qualified_heads
                            .entry(self.peek(0).to_owned())
                            .or_default()
                            .extern_methods;
                        methods.to_bits |= method == "to_bits";
                        methods.from_bits |= method == "from_bits";
                    }
                    if self.peek(0) == "map"
                        && matches!(
                            (token.text, self.peek(1)),
                            ("fn" | "block", "(" | "<") | ("struct", "{")
                        )
                    {
                        self.module_shadows_block_map = true;
                    }
                }
                // A use can start the file or follow a declaration or module
                // attribute.
                "use"
                    if depth == 0
                        && (self.pos == 1
                            || matches!(self.tokens[self.pos - 2].text, ";" | "}" | "]")) =>
                {
                    self.use_tree(&mut paths, Some(&mut bindings))?;
                    self.expect(";")?;
                    for path in paths.drain(..) {
                        self.forward_map_import |= path.binding() == Some("map");
                        visit(path, token.start);
                    }
                }
                _ => { /* The module parser checks all other syntax. */ }
            }
        }
        self.pos = 0;
        Ok(())
    }

    /// Resolve the scanned uses before parsing expressions. A syntax-only
    /// caller leaves the grammar unknown, rather than assuming no templates.
    fn module_with_imports(
        &mut self,
        resolve: impl FnOnce(&[UsePath]) -> Option<ImportGrammar>,
    ) -> Result<Module, String> {
        if self.tokens.iter().any(|token| {
            matches!(
                token.text,
                "<" | "map" | "fold" | "rfold" | "use" | "match" | "from_bits"
            )
        }) {
            let mut uses = Vec::new();
            let mut starts = Vec::new();
            // Only the actual parse produces source annotations. The pre-scan
            // may see later uses even when an earlier declaration is invalid.
            let locations = self.locations.take();
            let scan = self.scan_module_bindings(|path, start| {
                starts.push((path.binding().expect("parsed use leaf").to_owned(), start));
                uses.push(path);
            });
            self.locations = locations;
            let grammar = if scan.is_ok() { resolve(&uses) } else { None };
            self.install_imports(starts, grammar);
            if let Err(error) = scan {
                // Recover the prefix without replacing the diagnostic for the
                // unfinished use with an earlier error in the prefix.
                if self.locations.is_some() {
                    let original = self.last_error.take();
                    self.pos = 0;
                    let _ = self.module();
                    self.last_error.replace(original);
                }
                return Err(error);
            }
        }
        self.module()
    }

    /// Install signatures for forward uses. Local values can later shadow a
    /// module and all of its members.
    fn install_imports(&mut self, starts: Vec<(String, usize)>, grammar: Option<ImportGrammar>) {
        for (name, start) in starts {
            let known = grammar.as_ref().filter(|g| !g.unresolved.contains(&name));
            let binding = TemplateBinding {
                may_be_bx_member: known.is_none_or(|g| g.bx_member_templates.contains(&name)),
                direct: known
                    .map_or(Some(CallArgumentGrammar::Mixed), |g| {
                        g.templates.get(&name).copied()
                    })
                    .map(|grammar| (start, grammar)),
                members: known.map(|_| BTreeMap::new()),
            };
            self.literal_type_heads.insert(name.clone());
            self.callable_templates.insert(name, binding);
        }
        let Some(grammar) = grammar else {
            return;
        };
        self.native_map_import = grammar.native_map_import;
        for (name, kinds) in grammar.type_structs {
            self.qualified_heads
                .entry(name.clone())
                .or_default()
                .is_type = true;
            if let Some(grammar) = StructArgumentGrammar::from_kinds(&kinds) {
                self.type_structs.insert(name, grammar);
            }
        }
        for (name, grammar) in grammar.templates {
            if let Some((head, member)) = name.split_once("::")
                && let Some(members) = self
                    .callable_templates
                    .get_mut(head)
                    .and_then(|b| b.members.as_mut())
            {
                members.insert(member.to_owned(), grammar);
            }
        }
    }

    fn module(&mut self) -> Result<Module, String> {
        let mut module = Module::default();
        let mut concrete_structs = BTreeSet::new();
        let mut use_bindings = BTreeSet::new();
        let mut validity = BTreeMap::new();
        while !self.peek(0).is_empty() {
            let first_declaration = module.declaration_order.len();
            let (mut allowed_warnings, derives) = match self.attributes(&mut module)? {
                DeclarationAttributes::Test {
                    quickcheck,
                    keyword,
                    allowed,
                } => {
                    let test = self.with_name_scope(|p| p.test_declaration(quickcheck, keyword))?;
                    self.finish_item();
                    if !allowed.is_empty() {
                        module
                            .declaration_allowances
                            .insert(test.name.clone(), allowed);
                    }
                    module.declaration_order.push(test.name.clone());
                    module.tests.push(test);
                    continue;
                }
                DeclarationAttributes::Invariant { keyword, allowed } => {
                    let start = self.pos;
                    if !self.eat("block") {
                        return Err(self.error("expected private block after #[invariant]"));
                    }
                    self.begin_item_at(start, self.pos, false, keyword);
                    let position = self.position_at(self.tokens[self.pos].start);
                    let mut lemmas = Vec::new();
                    let block = self.with_name_scope(|p| {
                        p.block(false, position, allowed, Some(&mut lemmas))
                    })?;
                    self.finish_item();
                    let mut labels = HashSet::new();
                    for lemma in &lemmas {
                        if !labels.insert(&lemma.name) {
                            return Err(self.error_at_position(
                                lemma.position,
                                &format!("duplicate lemma '{}'", lemma.name),
                            ));
                        }
                    }
                    module.declaration_order.push(block.name.clone());
                    module.invariants.push(InvariantDecl {
                        block,
                        position,
                        lemmas,
                        overwritten_literal_types: std::mem::take(
                            &mut self.overwritten_literal_types,
                        ),
                    });
                    continue;
                }
                DeclarationAttributes::Ordinary {
                    allowed_warnings,
                    derives,
                } => (allowed_warnings, derives),
            };
            if self.peek(0).is_empty() && allowed_warnings.is_empty() && !derives.any() {
                break;
            }
            let start = self.pos;
            let public = self.eat("pub");
            if derives.any() && self.peek(0) != "struct" {
                return Err(self.error("#[derive(...)] requires a struct declaration"));
            }
            let declares_type = matches!(self.peek(0), "enum" | "struct" | "type");
            let is_use = self.peek(0) == "use";
            let is_const_assert = self.peek(0) == "const_assert!";
            if self.eat("block") {
                self.begin_item(start, self.pos, public);
                let name_offset = self.tokens[self.pos].start;
                let position = self.position_at(name_offset);
                let block = self.with_name_scope(|p| {
                    p.block(
                        public,
                        position,
                        std::mem::take(&mut allowed_warnings),
                        None,
                    )
                })?;
                module.declaration_order.push(block.name.clone());
                module.blocks.push(block);
            } else if allowed_warnings.iter().any(|kind| {
                matches!(
                    kind,
                    BxWarningKind::CombinationalBlock | BxWarningKind::MissingBlockTiming
                )
            }) {
                return Err(self.error("expected a block definition after #[allow(...)]"));
            } else if self.eat("fn") {
                self.begin_item(start, self.pos, public);
                self.add_function(&mut module, public, None)?;
            } else if self.eat("const") {
                self.begin_item(start, self.pos, public);
                self.value_context = ValueContext::DslxItem;
                let (constant, _) = self.with_name_scope(|p| p.const_def(public))?;
                self.value_context = ValueContext::Block;
                module.declaration_order.push(constant.name.clone());
                module.constants.push(constant);
            } else if self.eat("type") {
                self.begin_item(start, self.pos, public);
                self.value_context = ValueContext::DslxItem;
                let (def, _) = self.with_name_scope(|p| p.type_alias(public))?;
                self.value_context = ValueContext::Block;
                module.declaration_order.push(def.name.clone());
                module.type_aliases.push(def);
            } else if self.eat("struct") {
                self.begin_item(start, self.pos, public);
                let name = self.peek(0);
                let def = self.with_name_scope(|p| p.struct_def(public, derives))?;
                if !def.is_parametric() {
                    concrete_structs.insert(name);
                }
                module.declaration_order.push(def.name.clone());
                module.structs.push(def);
            } else if self.eat("enum") {
                self.begin_item(start, self.pos, public);
                self.value_context = ValueContext::DslxItem;
                let def = self.with_name_scope(|p| p.enum_def(public))?;
                self.value_context = ValueContext::Block;
                module.declaration_order.push(def.name.clone());
                module.enums.push(def);
            } else if public {
                return Err(
                    self.error("expected block, const, enum, fn, struct, or type after pub")
                );
            } else if self.eat("impl") {
                if !allowed_warnings.is_empty() {
                    return Err(self.error("an impl block cannot have a warning allowance"));
                }
                self.impl_block(&mut module, &concrete_structs)?;
                self.finish_item();
                continue;
            } else if self.eat("prove_validity!") {
                if !allowed_warnings.is_empty() {
                    return Err(
                        self.error("a prove_validity! declaration cannot have an attribute")
                    );
                }
                self.expect("(")?;
                let position = self.position_at(self.tokens[self.pos].start);
                let name = self.ident()?;
                self.expect(",")?;
                self.expect("{")?;
                let rules = self.list("}", Self::validity_rule)?;
                if !rules.iter().any(|rule| rule.kind != SignalKind::Register) {
                    return Err(self.error_at_position(
                        position,
                        "prove_validity! requires at least one input or output rule",
                    ));
                }
                self.eat(",");
                self.expect(")")?;
                self.expect(";")?;
                if validity.insert(name.clone(), (position, rules)).is_some() {
                    return Err(self.error_at_position(
                        position,
                        &format!("duplicate prove_validity! declaration for block '{name}'"),
                    ));
                }
                continue;
            } else if is_const_assert {
                if allowed_warnings
                    .iter()
                    .any(|kind| !kind.is_compatibility_allowance())
                {
                    return Err(self.error("a const_assert! declaration cannot have an attribute"));
                }
                self.pos += 1;
                self.value_context = ValueContext::DslxItem;
                let (assertion, _) = self.with_name_scope(|p| p.const_assert_predicate())?;
                self.expect(";")?;
                self.value_context = ValueContext::Block;
                let position = assertion.position;
                let label = format!("const_assert! at {}:{}", position.line, position.column);
                module.declaration_order.push(label.clone());
                module.const_asserts.insert(label, assertion);
            } else if is_use && !allowed_warnings.is_empty() {
                return Err(self.error("a use declaration cannot have a warning allowance"));
            } else if self.eat("use") {
                let start = module.uses.len();
                self.use_tree(&mut module.uses, Some(&mut use_bindings))?;
                module.declaration_order.extend(
                    module.uses[start..]
                        .iter()
                        .filter_map(UsePath::binding)
                        .map(str::to_owned),
                );
                self.expect(";")?;
            } else if self.peek(0) == "import" {
                return Err(self
                    .error("replace `import` with `use` and separate path components with `::`"));
            } else if self.eat("extern") {
                if self.eat("fn") {
                    let function = self.with_name_scope(|p| p.extern_fn(start))?;
                    module.declaration_order.push(function.name.clone());
                    module.externs.push(function);
                } else if self.eat("block") {
                    self.begin_item(start, self.pos, false);
                    let name = self.ident()?;
                    // TODO: 2026-11-06 Parse extern input and output cycles
                    // for checking timing across block instances.
                    let mut signature =
                        self.with_name_scope(|p| p.block_signature(name, Self::param))?;
                    module.declaration_order.push(signature.name.clone());
                    self.expect(";")?;
                    signature.location = self.item_location();
                    module.extern_blocks.push(signature);
                } else {
                    return Err(self.error("expected fn or block after extern"));
                }
            } else {
                return Err(self.error(
                    "expected a block, const, const_assert!, enum, fn, impl, struct, type, extern, use, or prove_validity! declaration",
                ));
            }
            self.finish_item();
            if !allowed_warnings.is_empty() {
                let name = &module.declaration_order[first_declaration];
                module
                    .declaration_allowances
                    .insert(name.clone(), allowed_warnings);
            }
            self.record_overwritten_types(&mut module, first_declaration);
            if is_const_assert {
                continue;
            }
            let kind = if declares_type {
                NameKind::ModuleType
            } else {
                NameKind::ModuleValue
            };
            for name in &module.declaration_order[first_declaration..] {
                // Unlike forward callables, a parametric struct or import
                // shadows the map builtin only from its declaration.
                self.module_shadows_block_map |= (declares_type || is_use) && name == "map";
                self.visible_names.insert(name.clone(), kind);
            }
        }
        // Attach rules to the block so imports and specializations carry them
        // without introducing a new module binding.
        if !validity.is_empty() {
            for block in &mut module.blocks {
                if let Some((position, rules)) = validity.remove(&block.name) {
                    if module.require_define_before_use
                        && block.name_position.is_some_and(|p| p > position)
                    {
                        return Err(self.error_at_position(
                            position,
                            &format!(
                                "define block '{}' before its prove_validity! declaration",
                                block.name
                            ),
                        ));
                    }
                    block.validity = rules;
                }
            }
            if let Some((name, (position, _))) = validity.into_iter().min_by_key(|(_, (p, _))| *p) {
                return Err(self.error_at_position(
                    position,
                    &format!("prove_validity! requires a local block definition for '{name}'"),
                ));
            }
        }
        if !module.tests.is_empty() || !module.invariants.is_empty() {
            let test_positions: BTreeMap<_, _> = module
                .tests
                .iter()
                .map(|t| (t.name.as_str(), ("test", t.position)))
                .chain(
                    module
                        .invariants
                        .iter()
                        .map(|i| (i.block.name.as_str(), ("invariant", i.position))),
                )
                .collect();
            let mut seen = HashSet::new();
            for name in &module.declaration_order {
                if let Some((kind, position)) = test_positions.get(name.as_str())
                    && !seen.insert(name)
                {
                    return Err(self.error_at_position(
                        *position,
                        &format!("duplicate declaration for BX {kind} '{name}'"),
                    ));
                }
            }
        }
        Ok(module)
    }

    /// The payload determines the port direction. Only register lemmas
    /// carry a prefix, and `state` and `when` remain legal signal names.
    fn validity_rule(&mut self) -> Result<ValidityRule, String> {
        let position = self.position_at(self.tokens[self.pos].start);
        // `state when v` names an input. In `state when.0 when v` and
        // `state when when v`, the register is named `when`.
        let has_prefix = match self.peek(1) {
            "when" => self.peek(2) == "." || self.peek(2) == "when" && is_identifier(self.peek(3)),
            next => is_identifier(next),
        };
        let kind = match self.peek(0) {
            "state" if has_prefix => {
                self.pos += 1;
                SignalKind::Register
            }
            "input" | "output" if has_prefix => {
                return Err(
                    self.error("write port rules as 'payload when guard' without a direction")
                );
            }
            "out" => SignalKind::Output,
            _ => SignalKind::Input,
        };
        let data = self.validity_path()?;
        self.expect("when")?;
        let guard = self.validity_path()?;
        Ok(ValidityRule {
            kind,
            position,
            data,
            guard,
        })
    }

    fn validity_path(&mut self) -> Result<ValidityPath, String> {
        let start = self.pos;
        let root = self.ident()?;
        let mut fields = Vec::new();
        // The root denotes a signal in the referenced block, not a lexical
        // variable in this scope. Its projections are still field selectors.
        let mut receiver = None;
        while self.eat(".") {
            let id = self.pos;
            fields.push(self.field_selector()?);
            self.record_selector(id, start, receiver, false);
            receiver = self.source_token(id);
        }
        Ok(ValidityPath {
            root,
            fields,
            span: self.span_since(self.tokens[start].start),
        })
    }

    /// Record file-wide attributes and identify warning allowances or a test
    /// declaration.
    fn attributes(&mut self, module: &mut Module) -> Result<DeclarationAttributes, String> {
        self.allow_static_slices = false;
        let first_item = self.pos == 0;
        let mut allowed = BTreeSet::<BxWarningKind>::new();
        let mut derives = BitMethods::default();
        while self.eat("#") {
            let start = self.pos - 1;
            let module_attribute = self.eat("!");
            self.expect("[")?;
            let name = self.peek(0);
            if module_attribute {
                match name {
                    "allow" => {
                        if !first_item {
                            return Err(self.error(
                                "place #![allow(block_reset_signal)] before the first declaration",
                            ));
                        }
                        self.pos += 1;
                        self.expect("(")?;
                        self.expect("block_reset_signal")?;
                        self.eat(",");
                        self.expect(")")?;
                        module.allow_block_reset_signal = true;
                    }
                    "require_block_timing" => {
                        self.pos += 1;
                        module.require_block_timing = true;
                    }
                    "require_define_before_use" => {
                        if !first_item {
                            return Err(self.error(
                                "place #![require_define_before_use] before the first declaration",
                            ));
                        }
                        self.pos += 1;
                        module.require_define_before_use = true;
                    }
                    _ => return Err(self.error("unknown BX module attribute")),
                }
                self.expect("]")?;
                continue;
            }
            if matches!(name, "require_block_timing" | "require_define_before_use") {
                return Err(self.error(&format!("use #![{name}] at module scope")));
            }
            if self.eat("derive") {
                if derives.any() {
                    return Err(self.error("duplicate #[derive(...)] attribute"));
                }
                self.expect("(")?;
                loop {
                    match self.peek(0) {
                        "ToBits" => derives.to_bits = true,
                        "FromBits" => derives.from_bits = true,
                        _ => return Err(self.error("expected 'ToBits' or 'FromBits'")),
                    }
                    self.pos += 1;
                    if !self.eat(",") {
                        break;
                    }
                }
                self.expect(")")?;
                self.expect("]")?;
                self.record_attribute(start);
                continue;
            }
            if matches!(name, "test" | "quickcheck" | "invariant") {
                let keyword = self.pos;
                if derives.any() {
                    return Err(self.error("#[derive(...)] requires a struct declaration"));
                }
                self.pos += 1;
                if allowed
                    .iter()
                    .any(|kind| !kind.is_compatibility_allowance())
                {
                    return Err(self.error("BX warning allowances apply to hardware declarations"));
                }
                let quickcheck = if name == "quickcheck" {
                    Some(self.quickcheck_cases()?)
                } else {
                    None
                };
                self.expect("]")?;
                self.record_attribute(start);
                if name == "invariant" {
                    return Ok(DeclarationAttributes::Invariant { keyword, allowed });
                }
                return Ok(DeclarationAttributes::Test {
                    quickcheck,
                    keyword,
                    allowed,
                });
            }
            self.allowance(&mut allowed)?;
            self.record_attribute(start);
        }
        Ok(DeclarationAttributes::Ordinary {
            allowed_warnings: allowed,
            derives,
        })
    }

    /// Parse an item allowance after its opening bracket.
    fn allowance(&mut self, allowed: &mut BTreeSet<BxWarningKind>) -> Result<(), String> {
        self.expect("allow")?;
        self.expect("(")?;
        if self.peek(0) == ")" {
            return Err(self.error("expected a BX warning name in #[allow(...)]"));
        }
        loop {
            let name = self.peek(0);
            if name == "block_reset_signal" {
                return Err(self.error("use #![allow(block_reset_signal)] at module scope"));
            }
            let warning = BxWarningKind::from_name(name)
                .ok_or_else(|| self.error("unknown BX warning in #[allow(...)]"))?;
            self.pos += 1;
            allowed.insert(warning);
            self.allow_static_slices |= warning == BxWarningKind::StaticSlices;
            if !self.eat(",") || self.peek(0) == ")" {
                break;
            }
        }
        self.expect(")")?;
        self.expect("]")?;
        Ok(())
    }

    /// Flatten a use tree in source order. BX also permits module aliases,
    /// bounds path depth and rejects duplicate local bindings.
    fn use_tree(
        &mut self,
        paths: &mut Vec<UsePath>,
        mut bx_bindings: Option<&mut BTreeSet<String>>,
    ) -> Result<(), String> {
        let use_keyword = self.pos - 1;
        let mut path_start = self.pos;
        let mut prefix = Vec::new();
        let mut groups = Vec::new();
        loop {
            if bx_bindings.is_some() && prefix.len() >= MAX_SYNTAX_DEPTH {
                return Err(
                    self.error(&format!("syntax nesting exceeds {MAX_SYNTAX_DEPTH} levels"))
                );
            }
            let id = self.pos;
            // During error recovery an unfinished path or alias must not
            // resolve through an earlier import with the same name.
            self.take_identifier(is_use_identifier)
                .inspect_err(|_| self.record_unparsed_since(path_start))?;
            prefix.push(id);
            if self.eat("::") {
                if self.eat("{") {
                    groups.push(prefix.len());
                }
                continue;
            }
            let alias = if bx_bindings.is_some() && self.eat("as") {
                Some(
                    self.take_identifier(is_use_identifier)
                        .inspect_err(|_| self.record_unparsed_since(path_start))?,
                )
            } else {
                None
            };
            let binding = self.pos - 1;
            let name = self.tokens[binding].text;
            if let Some(bindings) = &mut bx_bindings
                && !bindings.insert(name.to_owned())
            {
                self.record_unparsed_since(path_start);
                return Err(self.error_at(
                    self.tokens[binding].start,
                    &format!("duplicate use binding '{name}'"),
                ));
            }
            self.record_use_path(use_keyword, binding, &prefix);
            paths.push(UsePath {
                location: self.node_location(id, binding),
                components: prefix
                    .iter()
                    .map(|&i| self.tokens[i].text.to_owned())
                    .collect(),
                alias,
            });
            loop {
                let Some(&parent) = groups.last() else {
                    return Ok(());
                };
                if self.eat("}") {
                    groups.pop();
                } else {
                    self.expect(",")?;
                    prefix.truncate(parent);
                    path_start = self.pos;
                    break;
                }
            }
        }
    }

    /// `Self` is a type in scope throughout a method, including its signature.
    fn path_head(&mut self) -> Result<String, String> {
        if self.peek(0) == "Self" && self.visible_name("Self") == Some(NameKind::LocalType) {
            self.pos += 1;
            return Ok("Self".into());
        }
        self.take_identifier(is_value_identifier)
    }

    /// Parse a local name or a member of an imported DSLX module.
    fn name_or_qualified_member(&mut self) -> Result<String, String> {
        let start = self.tokens[self.pos].start;
        let head = self.path_head()?;
        let name = if self.peek(1) != "<" && self.eat("::") {
            let member = self.take_identifier(is_dslx_member_name)?;
            self.record_qualified();
            format!("{head}::{member}")
        } else {
            head
        };
        if self.in_discarded_function_dimension() {
            // The checker never receives this expression. Resolve the source
            // name here, while any loop, lambda, or match binders are visible.
            self.check_discarded_name(&name, start, true)?;
        }
        Ok(name)
    }

    /// An imported enum value can have a module, type, and member component.
    fn named_value(&mut self, mut name: String) -> Result<Expr, String> {
        while self.eat("::") {
            let member = self.take_identifier(is_function_identifier)?;
            self.record_qualified();
            name.push_str("::");
            name.push_str(&member);
            if self.literal_type_context != LiteralTypeContext::DiscardedExpression {
                break;
            }
        }
        if self.in_discarded_function_dimension() {
            self.check_discarded_name(&name, self.tokens[self.pos - 1].start, false)?;
            validate_dslx_value_path(&name).map_err(|e| self.error(&e))?;
        }
        Ok(Expr::Name(name))
    }

    /// Parse comma-separated items, allowing an empty list and a trailing
    /// comma.
    fn list<T>(
        &mut self,
        end: &str,
        mut item: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let mut items = Vec::new();
        while !self.eat(end) {
            items.push(item(self)?);
            if self.eat(end) {
                break;
            }
            self.expect(",")?;
        }
        Ok(items)
    }

    /// Each function parameter is visible from its own annotation onwards.
    fn function_param(&mut self) -> Result<Param, String> {
        self.bind_local_value(self.peek(0));
        self.local_param()
    }

    fn local_param(&mut self) -> Result<Param, String> {
        let id = self.pos;
        let param = self.param()?;
        self.record_parameter(id, param.ty.name_token);
        Ok(param.into_param(self.node_location(id, id)))
    }

    fn struct_field(&mut self) -> Result<Param, String> {
        let id = self.pos;
        let field = self.param()?;
        self.record_member(id, field.ty.name_token);
        Ok(field.into_param(self.node_location(id, id)))
    }

    fn param(&mut self) -> Result<ParsedParam, String> {
        let name = if self.dslx_value_grammar() {
            // A self parameter is reserved for DSLX impl and trait methods.
            self.take_identifier(is_use_identifier)?
        } else {
            self.ident()?
        };
        self.expect(":")?;
        Ok(ParsedParam {
            name,
            ty: self.annotation()?,
        })
    }

    /// Parse an aggregate declaration and its interleaved type and value
    /// formals.
    fn struct_def(&mut self, public: bool, derives: BitMethods) -> Result<StructDef, String> {
        let name = self.ident()?;
        let mut type_params = Vec::new();
        let mut value_parametrics = Vec::new();
        if self.eat("<") {
            self.dependent_types = true;
            if self.peek(0) == ">" {
                return Err(self.error("expected a struct parameter"));
            }
            let mut names = BTreeSet::new();
            // Struct formals use declaration order for BX member imports.
            // Field types can see a callable already linked from a BX module.
            let forward_map_import = std::mem::take(&mut self.forward_map_import);
            self.with_value_grammar(|p| {
                p.list(">", |p| {
                    let token = p.tokens[p.pos];
                    let is_type = p.peek(1) != ":" || p.peek(2) == "type";
                    if !names.insert(token.text) {
                        return Err(
                            p.error(&format!("duplicate struct parameter '{}'", token.text))
                        );
                    }
                    if is_type {
                        let id = p.pos;
                        let name = p.ident()?;
                        if p.eat(":") {
                            p.expect("type")?;
                        }
                        p.record_parameter(id, None);
                        p.bind_type_parameter(token.text);
                        type_params.push(name);
                    } else {
                        value_parametrics
                            .push(p.value_parametric(type_params.len() + value_parametrics.len())?);
                    }
                    Ok(())
                })
            })?;
            self.forward_map_import = forward_map_import;
        }
        self.record_signature(None);
        self.expect("{")?;
        let fields = if self.dependent_types {
            self.with_value_grammar(|p| p.list("}", Self::struct_field))?
        } else {
            self.list("}", Self::struct_field)?
        };
        self.dependent_types = false;
        Ok(StructDef {
            location: self.item_location(),
            name,
            public,
            derives_to_bits: derives.to_bits,
            derives_from_bits: derives.from_bits,
            type_params,
            value_parametrics,
            fields,
        })
    }

    fn extern_fn(&mut self, start: usize) -> Result<ExternFn, String> {
        if !is_identifier(self.peek(0)) {
            return Err(self.error("expected a BX identifier for the extern function"));
        }
        let name = self.name_or_qualified_member()?;
        self.begin_item(start, self.pos - 1, false);
        self.expect("(")?;
        let params = self.list(")", Self::function_param)?;
        self.expect("->")?;
        let result = self.annotation()?;
        let symbol = if self.eat("=") {
            let s = self
                .peek_quoted_string()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| self.error("expected a quoted IR symbol"))?;
            self.pos += 1;
            Some(s.to_owned())
        } else {
            None
        };
        self.record_signature(result.name_token);
        self.expect(";")?;
        Ok(ExternFn {
            location: self.item_location(),
            name,
            params,
            result: result.value,
            symbol,
        })
    }

    /// Parse a named constant before bringing its name into scope.
    fn const_def(&mut self, public: bool) -> Result<(ConstDef, usize), String> {
        let id = self.pos;
        let name = self.ident()?;
        let ty = if self.eat(":") {
            Some(self.parsed_ty(true)?)
        } else {
            None
        };
        let equals = self.pos;
        self.expect("=")?;
        let value = self.expr()?;
        self.record_value(id, ty.as_ref().and_then(|ty| ty.name_token));
        self.record_initializer(id, id..id + 1, equals, value.name_token);
        self.expect(";")?;
        let height = value.height.max(ty.as_ref().map_or(0, |ty| ty.depth));
        Ok((
            ConstDef {
                location: self.value_location(id),
                name,
                public,
                ty: ty.map(|ty| ty.value),
                value: value.value,
            },
            height,
        ))
    }

    /// Parse DSLX's numeric enum declaration and its compile-time values.
    fn enum_def(&mut self, public: bool) -> Result<EnumDef, String> {
        let name = self.ident()?;
        let underlying = if self.eat(":") {
            Some(self.ty()?)
        } else {
            None
        };
        self.record_signature(None);
        self.expect("{")?;
        let members = self.list("}", |p| {
            let id = p.pos;
            let name = p.ident()?;
            p.expect("=")?;
            let value = p.expr()?.value;
            p.record_member(id, None);
            Ok(EnumMember {
                location: p.node_location(id, id),
                name,
                value,
            })
        })?;
        if underlying.is_none() && members.is_empty() {
            return Err(self.error("an empty numeric enum requires an explicit underlying type"));
        }
        Ok(EnumDef {
            location: self.item_location(),
            name,
            public,
            underlying,
            members,
        })
    }

    /// Parse an alias whose dimensions can use visible compile-time values.
    fn type_alias(&mut self, public: bool) -> Result<(TypeAlias, usize), String> {
        let id = self.pos;
        let name = self.ident()?;
        self.expect("=")?;
        let outer = self.dependent_types;
        self.dependent_types |= !self.in_function_body;
        let ty = self.parsed_ty(true);
        self.dependent_types = outer;
        let ty = ty?;
        self.record_value(id, ty.name_token);
        self.expect(";")?;
        Ok((
            TypeAlias {
                location: self.value_location(id),
                name,
                public,
                ty: ty.value,
            },
            ty.depth,
        ))
    }

    /// Attribute discarded literal types to their declaration, including
    /// individual methods inside the same impl.
    fn record_overwritten_types(&mut self, module: &mut Module, index: usize) {
        if !self.overwritten_literal_types.is_empty() {
            module.overwritten_literal_types.insert(
                module.declaration_order[index].clone(),
                std::mem::take(&mut self.overwritten_literal_types),
            );
        }
    }

    /// Each method occupies its own position in declaration order.
    fn impl_block(
        &mut self,
        module: &mut Module,
        concrete_structs: &BTreeSet<&str>,
    ) -> Result<(), String> {
        let target = self.peek(0);
        if !concrete_structs.contains(target) {
            return Err(self.error(&format!(
                "impl target '{target}' must be a non-parametric struct declared earlier in this module"
            )));
        }
        self.begin_item(self.pos - 1, self.pos - 1, false);
        let target_token = self.pos;
        self.pos += 1;
        self.record_signature(Some(target_token));
        self.expect("{")?;
        while !self.eat("}") {
            self.allow_static_slices = false;
            let mut allowed = BTreeSet::new();
            while self.eat("#") {
                let start = self.pos - 1;
                self.expect("[")?;
                self.allowance(&mut allowed)?;
                if allowed
                    .iter()
                    .any(|kind| !kind.is_compatibility_allowance())
                {
                    return Err(self.error(
                        "expected #[allow(local_let_as_const)] or #[allow(static_slices)] on a method",
                    ));
                }
                self.record_attribute(start);
            }
            let start = self.pos;
            let public = self.eat("pub");
            self.expect("fn")?;
            self.begin_item(start, self.pos, public);
            let index = module.declaration_order.len();
            self.add_function(module, public, Some(target))?;
            if !allowed.is_empty() {
                module
                    .declaration_allowances
                    .insert(module.declaration_order[index].clone(), allowed);
            }
            self.finish_item();
            self.record_overwritten_types(module, index);
        }
        Ok(())
    }

    /// Parse a free function or method with DSLX value and scope rules.
    fn add_function(
        &mut self,
        module: &mut Module,
        public: bool,
        target: Option<&str>,
    ) -> Result<(), String> {
        self.value_context = ValueContext::DslxItem;
        let function = self.with_name_scope(|p| p.function(public, target))?;
        self.value_context = ValueContext::Block;
        module.declaration_order.push(function.name.clone());
        module.functions.push(function);
        Ok(())
    }

    /// Parse local statements and a trailing value. A body ending in a
    /// semicolon or an empty body returns unit, as in DSLX.
    fn function(&mut self, public: bool, target: Option<&str>) -> Result<Function, String> {
        let name = if let Some(target) = target {
            if self.peek(0) == "to_bits" {
                return Err(self.error("to_bits is reserved for #[derive(ToBits)]"));
            }
            let method = self.take_identifier(is_use_identifier)?;
            if self.peek(0) == "<" {
                return Err(self.error("parametric methods are not supported"));
            }
            Function::method_name(target, &method)
        } else {
            self.ident()?
        };
        let mut type_params = Vec::new();
        let mut type_parametric_declarations = Vec::new();
        let mut value_parametrics = Vec::new();
        let mut callback_params = Vec::new();
        if self.eat("<") {
            // An early callback annotation may use a module constant even
            // when the first value parametric is declared later in this list.
            self.dependent_types = true;
            if self.peek(0) == ">" {
                return Err(self.error("expected a function parameter"));
            }
            self.forward_function_types.extend(
                declared_parametrics(&self.tokens[self.pos..], is_function_identifier)
                    .into_iter()
                    .filter_map(|(name, kind)| {
                        (kind == StructParametricKind::Type).then_some(name)
                    }),
            );
            self.list(">", |p| {
                if p.peek(1) != ":" || p.peek(2) == "type" {
                    let index = type_params.len() + callback_params.len() + value_parametrics.len();
                    let (name, declaration) = p.type_parametric(index, is_use_identifier)?;
                    type_parametric_declarations.push(declaration);
                    type_params.push(name);
                } else if p.peek(2) == "fn" {
                    let param = p.callback_param()?;
                    p.bind_local_value(&param.name);
                    callback_params.push(param);
                } else {
                    value_parametrics
                        .push(p.value_parametric(value_parametrics.len() + callback_params.len())?);
                }
                Ok(())
            })?;
        }
        self.forward_function_types.clear();
        self.expect("(")?;
        let params = if let Some(target) = target {
            self.expect("self")?;
            self.record_receiver(self.pos - 1);
            self.bind_local_value("self");
            self.bind_local("Self", NameKind::LocalType);
            let mut params = vec![Param {
                location: self.node_location(self.pos - 1, self.pos - 1),
                name: "self".into(),
                ty: Type::Named(target.to_owned()),
            }];
            if !self.eat(")") {
                self.expect(",")?;
                params.extend(self.list(")", Self::function_param)?);
            }
            params
        } else {
            self.list(")", Self::function_param)?
        };
        let is_property = self.test_function == Some(TestFunction::QuickCheck);
        let result = if is_property {
            self.quickcheck_result(TestKind::Function)?
        } else {
            self.function_result()?
        };
        self.record_signature(result.name_token);
        self.expect("{")?;
        // Test names are not callable, even inside their own bodies.
        if self.test_function.is_none() && !self.has_local_binding(&name) {
            self.bind_local(&name, NameKind::ModuleValue);
        }
        self.in_function_body = true;
        self.assertion_labels.clear();
        // A later assertion can require source information even when the
        // caller did not request positions for every function.
        let mut locations = Vec::new();
        // A QuickCheck's trailing call returns a predicate, even if the
        // callable has the same name as a test assertion.
        let kind = if is_property {
            ValueScopeKind::Property
        } else {
            ValueScopeKind::StatementBody
        };
        let body = self.with_name_scope(|p| p.value_scope_contents(kind, Some(&mut locations)));
        self.in_function_body = false;
        let body = body?.value;
        let needs_source = std::mem::take(&mut self.needs_body_source) || self.retain_sources;
        let body_spans = (needs_source || self.diagnostic_body_spans.is_some()).then(|| {
            let output = locations
                .pop()
                .expect("a function scope has a trailing value");
            BodySpans {
                statements: locations,
                output,
            }
        });
        if let (Some(spans), Some(body_spans)) = (&mut self.diagnostic_body_spans, &body_spans) {
            spans.insert(name.clone(), body_spans.clone());
        }
        self.dependent_types = false;
        Ok(Function {
            location: self.item_location(),
            source: body_spans.filter(|_| needs_source).map(|body_spans| {
                (
                    SourceFile {
                        text: self
                            .diagnostic_source
                            .get_or_insert_with(|| Arc::from(self.source))
                            .clone(),
                        path: None,
                    },
                    body_spans,
                )
            }),
            name,
            public,
            type_params,
            type_parametric_declarations,
            callback_params,
            value_parametrics,
            params,
            result: result.value,
            body,
        })
    }

    /// Parse a value formal and its optional braced default.
    fn value_parametric(&mut self, index: usize) -> Result<ParametricBinding, String> {
        let id = self.pos;
        // DSLX permits `self` as a value parametric even though a data
        // parameter named `self` requires an impl method.
        let name = self.ident()?;
        self.expect(":")?;
        self.bind_local_value(&name);
        let ty = self.annotation()?;
        let default = if self.eat("=") {
            self.expect("{")?;
            let value = self.expr()?.value;
            self.expect("}")?;
            Some(value)
        } else {
            None
        };
        self.record_parameter(id, ty.name_token);
        Ok(ParametricBinding {
            name,
            ty: ty.value,
            default,
            index,
        })
    }

    /// Parse a type formal and its optional default in its declaration scope.
    fn type_parametric(
        &mut self,
        index: usize,
        valid_name: fn(&str) -> bool,
    ) -> Result<(String, TypeParametricDeclaration), String> {
        let id = self.pos;
        let formal = self.tokens[self.pos].text;
        let name = self.take_identifier(valid_name)?;
        self.forward_function_types.remove(formal);
        self.bind_type_parameter(formal);
        let annotated = self.eat(":");
        if annotated {
            self.expect("type")?;
        }
        let default = if annotated && self.eat("=") {
            let future = std::mem::take(&mut self.forward_function_types);
            let default = self.ty();
            self.forward_function_types = future;
            Some(default?)
        } else {
            None
        };
        self.record_parameter(id, None);
        Ok((name, TypeParametricDeclaration { index, default }))
    }

    fn bind_type_parameter(&mut self, formal: &str) {
        self.bind_local(formal, NameKind::TypeParameter);
    }

    /// Parse a named callable in a function or block's compile-time parameter
    /// list.
    fn callback_param(&mut self) -> Result<CallbackParam, String> {
        let id = self.pos;
        let name = self.take_identifier(is_use_identifier)?;
        self.expect(":")?;
        self.expect("fn")?;
        self.expect("(")?;
        let params = self.list(")", Self::ty)?;
        let result = self.function_result()?;
        self.record_local(id, id..self.pos, self.pos, result.name_token);
        Ok(CallbackParam {
            name,
            params,
            result: result.value,
        })
    }

    /// Read a DSLX value block after its opening brace. A trailing semicolon
    /// discards the preceding expression and supplies unit as the result.
    fn value_scope(&mut self) -> Result<ParsedExpr, String> {
        self.with_name_scope(|p| p.value_scope_contents(ValueScopeKind::Nested, None))
    }

    fn value_scope_contents(
        &mut self,
        kind: ValueScopeKind,
        mut spans: Option<&mut Vec<SourceSpan>>,
    ) -> Result<ParsedExpr, String> {
        let mut statements = Vec::new();
        let mut height = 0;
        let output = loop {
            let start = self.tokens[self.pos].start;
            if kind == ValueScopeKind::Property && self.peek(0) == "}" {
                return Err(self.error("BX quickcheck function requires a final bool expression"));
            }
            if self.eat("}") {
                if let Some(spans) = spans.as_deref_mut() {
                    spans.push(SourceSpan { start, end: start });
                }
                break ParsedExpr::leaf(Expr::Tuple(Vec::new()));
            }
            if self.in_function_body {
                self.reject_clocked_stimulus()?;
            }
            if self.eat("let") {
                let head = self.let_head(kind == ValueScopeKind::BlockExpression)?;
                let equals = self.pos;
                let (binding, initializer_height) = self.let_initializer(head, None)?;
                height = height.max(initializer_height);
                statements.push(ScopeStatement::Let(binding));
                if let Some(spans) = spans.as_deref_mut() {
                    spans.push(self.span_since(self.tokens[equals + 1].start));
                }
                self.expect(";")?;
                continue;
            } else if self.in_function_body
                && !matches!(self.peek(1), "if" | "match")
                && self.eat("const")
            {
                if self.peek(0) == "_" {
                    return Err(self.error("a local constant requires a name"));
                }
                let (def, depth) = self.const_def(false)?;
                self.bind_local_value(&def.name);
                height = height.max(depth);
                statements.push(ScopeStatement::Const(def));
            } else if self.in_function_body && self.eat("type") {
                let (alias, depth) = self.type_alias(false)?;
                self.bind_local(&alias.name, NameKind::LocalType);
                height = height.max(depth);
                statements.push(ScopeStatement::TypeAlias(alias));
            } else if self.eat("const_assert!") {
                let (assertion, predicate_height) = self.const_assert_predicate()?;
                height = height.max(predicate_height);
                statements.push(ScopeStatement::ConstAssert(assertion));
                self.expect(";")?;
            } else if self.in_function_body && self.starts_function_assertion(kind) {
                self.needs_body_source = true;
                let position = self.position_at(start);
                let (actual, expected, label) = if self.eat("assert_eq") {
                    let (actual, expected) = self.assert_eq_arguments()?;
                    height = height.max(expected.height);
                    (actual, Some(expected.value), None)
                } else {
                    self.expect("assert!")?;
                    let (predicate, label) = self.assert_arguments(/* hardware= */ false)?;
                    (predicate, None, Some(label))
                };
                height = height.max(actual.height);
                statements.push(ScopeStatement::Assert {
                    position,
                    actual: actual.value,
                    expected,
                    label,
                });
                if self.peek(0) != "}" {
                    self.expect(";")?;
                }
            } else {
                let starts_loop = self.peek(0) == "for";
                // Only a standalone conditional inherits the surrounding
                // test's assertion syntax. An initializer or a QuickCheck's
                // final predicate can call a helper named assert_eq.
                let value = if kind == ValueScopeKind::Property
                    && self.peek(0) == "if"
                    && let Some(property) = self.try_trailing_property()
                {
                    property
                } else if self.test_function.is_some()
                    && matches!(
                        kind,
                        ValueScopeKind::StatementBody | ValueScopeKind::Property
                    )
                    && self.eat("if")
                {
                    let keyword = self.pos - 1;
                    self.nested(|p| {
                        let value = p.if_expr(ConditionalKind::Runtime, true)?;
                        p.expr_tail(keyword, value, 0, Braces::Struct)
                    })?
                } else {
                    self.expr()?
                };
                // Statement conditionals and seedless loops can omit ';'.
                // A scope like `{ for ... { ... }(seed) }` also ends with a
                // brace and can yield a For directly, but returns its value.
                let braced = self.in_function_body && self.tokens[self.pos - 1].text == "}";
                let table = starts_loop && braced && matches!(value.value, Expr::For(_));
                let span = self.span_since(start);
                if !table && self.eat("}") {
                    if let Some(spans) = spans.as_deref_mut() {
                        spans.push(span);
                    }
                    break value;
                }
                if table || braced && matches!(value.value, Expr::If { .. }) {
                    self.eat(";");
                } else {
                    self.expect(";")?;
                }
                height = height.max(value.height);
                statements.push(ScopeStatement::Expression(value.value));
            }
            if let Some(spans) = spans.as_deref_mut() {
                spans.push(self.span_since(start));
            }
        };
        if statements.is_empty() {
            return Ok(output);
        }
        self.compose(
            height.max(output.height),
            Expr::Scope {
                statements,
                result: Box::new(output.value),
            },
        )
    }

    /// Parse the single parenthesized predicate after `const_assert!`.
    fn const_assert_predicate(&mut self) -> Result<(ConstAssert, usize), String> {
        let position = self.position_at(self.tokens[self.pos - 1].start);
        self.expect("(")?;
        let predicate = self.expr()?;
        self.expect(")")?;
        Ok((
            ConstAssert {
                predicate: predicate.value,
                position,
            },
            predicate.height,
        ))
    }

    /// DSLX labels are unique identifier words across the whole declaration.
    /// Hardware labels also occupy the block's SystemVerilog namespace.
    fn assert_arguments(&mut self, hardware: bool) -> Result<(ParsedExpr, String), String> {
        self.expect("(")?;
        let call = self.ordinary_call("assert!".to_owned(), /* assertion_label= */ true)?;
        let [predicate, arg] = call.args.try_into().map_err(|_| {
            self.error_at(
                self.tokens[self.pos - 1].start,
                "assert! requires a predicate and a label",
            )
        })?;
        let offset = arg.span.start;
        let Expr::ByteString(bytes) = arg.expr.value else {
            return Err(self.error_at(offset, "expected a string literal for the assertion label"));
        };
        // Preserve the spelling of escaped bytes outside UTF-8 in diagnostics.
        let label = String::from_utf8(bytes)
            .unwrap_or_else(|_| self.source[offset + 1..arg.span.end - 1].to_owned());
        // Lookahead can revisit the same source assertion.
        let first = self.assertion_labels.entry(label.clone()).or_insert(offset);
        let duplicate = *first != offset;
        if hardware {
            validate_block_assertion_label(&label, duplicate)
                .map_err(|e| self.error_at(offset, &e))?;
        } else if !is_identifier_word(&label) {
            return Err(self.error_at(
                offset,
                "expected an assertion label matching [A-Za-z_][A-Za-z0-9_]*",
            ));
        } else if duplicate {
            return Err(self.error_at(offset, &format!("duplicate assertion label '{label}'")));
        }
        Ok((predicate.expr, label))
    }

    /// Parse nested tuple binders, with at most one rest marker per tuple.
    fn binding_pattern(
        &mut self,
        names: &mut BTreeMap<String, usize>,
        valid_name: fn(&str) -> bool,
        site: PatternSite,
    ) -> Result<BindingPattern, String> {
        if self.eat("(") {
            return self.nested(|parser| {
                let mut rest = false;
                let fields = parser.list(")", |p| {
                    if p.eat("..") {
                        if rest {
                            return Err(p.error("duplicate rest marker in tuple pattern"));
                        }
                        rest = true;
                        Ok(BindingPattern::Rest)
                    } else {
                        p.binding_pattern(names, valid_name, site)
                    }
                })?;
                Ok(BindingPattern::Tuple(fields))
            });
        }
        let offset = self.tokens[self.pos].start;
        let name = self.take_identifier(valid_name)?;
        if name == "_" {
            self.record_wildcard(self.pos - 1);
        } else if names.insert(name.clone(), self.pos - 1).is_some() {
            return Err(match site {
                PatternSite::UnrolledLoop => {
                    self.error_at(offset, &format!("duplicate loop binding '{name}'"))
                }
                PatternSite::Binding => {
                    self.error(&format!("duplicate name '{name}' in binding pattern"))
                }
            });
        }
        Ok(BindingPattern::Name(name.into()))
    }

    /// Field labels are independent of the names introduced by the pattern.
    fn struct_pattern(
        &mut self,
        ty: ParsedType,
        names: &mut BTreeMap<String, usize>,
    ) -> Result<BindingPattern, String> {
        let mut fields = Vec::new();
        let mut seen = BTreeSet::new();
        let mut rest = false;
        while !self.eat("}") {
            if self.eat("..") {
                if !self.eat("}") {
                    return Err(self.error("rest marker must be last in struct pattern"));
                }
                rest = true;
                break;
            }
            // A renamed field is only a label; shorthand also introduces
            // a lexical binding and must be a legal local name.
            let field = self.take_identifier(if self.peek(1) == ":" {
                is_dslx_member_name
            } else {
                is_function_identifier
            })?;
            if !seen.insert(field.clone()) {
                return Err(self.error(&format!("duplicate field '{field}' in struct pattern")));
            }
            let name = if self.eat(":") {
                self.record_field_label(self.pos - 2, ty.name_token);
                self.take_identifier(is_function_identifier)?
            } else {
                field.clone()
            };
            if name == "_" {
                self.record_wildcard(self.pos - 1);
            } else if names.insert(name.clone(), self.pos - 1).is_some() {
                return Err(self.error(&format!("duplicate name '{name}' in binding pattern")));
            }
            fields.push((field, name.into()));
            if self.eat("}") {
                break;
            }
            self.expect(",")?;
        }
        Ok(BindingPattern::Struct {
            ty: ty.value,
            fields,
            rest,
        })
    }

    /// Parse the common port list and result of a defined or external block.
    /// Externs pass the ordinary typed-port parser. A defined block's
    /// `data_param` also records an optional stage, as in `r: u8 @1`.
    fn block_signature(
        &mut self,
        name: String,
        mut data_param: impl FnMut(&mut Self) -> Result<ParsedParam, String>,
    ) -> Result<ExternBlock, String> {
        self.expect("(")?;
        let clock = self.eat("clk").then(|| {
            self.record_parameter(self.pos - 1, None);
            "clk".to_owned()
        });
        let mut reset = None;
        if clock.is_some() && self.peek(0) != ")" {
            self.expect(",")?;
            if self.eat("rst") {
                self.record_parameter(self.pos - 1, None);
                reset = Some("rst".to_owned());
                if self.peek(0) != ")" {
                    self.expect(",")?;
                }
            }
        }
        for name in clock.iter().chain(&reset) {
            self.bind_local_value(name);
        }
        let params = self.list(")", |parser| {
            if matches!(parser.peek(0), "clk" | "rst") {
                return Err(parser.error("clock and reset roles cannot be data ports"));
            }
            parser.bind_local_value(parser.peek(0));
            let id = parser.pos;
            let param = data_param(parser)?;
            parser.record_parameter(id, param.ty.name_token);
            Ok(param.into_param(parser.node_location(id, id)))
        })?;
        self.expect("->")?;
        let result = self.annotation()?;
        self.record_signature(result.name_token);
        Ok(ExternBlock {
            location: NodeLocation::default(),
            name,
            clock,
            reset,
            params,
            result: result.value,
        })
    }

    /// Preserve a stage name until its defining module's constants are known.
    fn stage_annotation(&mut self, port_kind: &str) -> Result<StageAnnotation, String> {
        if is_value_identifier(self.peek(0)) {
            let name = self.name_or_qualified_member()?;
            validate_dslx_value_path(&name)?;
            return Ok(StageAnnotation::Constant(name));
        }
        let cycle = self.peek(0).parse::<u64>().map_err(|_| {
            self.error(&format!(
                "expected an unsigned 64-bit decimal {port_kind} cycle or a module constant"
            ))
        })?;
        self.pos += 1;
        Ok(StageAnnotation::Literal(cycle))
    }

    /// Parse one fixed stage for all outputs or one per port.
    fn output_cycles(&mut self) -> Result<Option<OutputCycles<StageAnnotation>>, String> {
        if !self.eat("@") {
            return Ok(None);
        }
        if !self.eat("(") {
            let stage = self.stage_annotation("output")?;
            if self.peek(0) == "(" {
                return Err(self.error("expected a fixed output stage"));
            }
            return Ok(Some(OutputCycles::Uniform(stage)));
        }
        let entries = self.list(")", |parser| {
            let name = parser.ident()?;
            parser.expect(":")?;
            Ok((name, parser.stage_annotation("output")?))
        })?;
        let mut cycles = BTreeMap::new();
        for (name, cycle) in entries {
            if cycles.contains_key(&name) {
                return Err(self.error(&format!("duplicate output cycle for '{name}'")));
            }
            cycles.insert(name, cycle);
        }
        Ok(Some(OutputCycles::ByPort(cycles)))
    }

    /// Read block type, value, and callable formals in one namespace.
    fn block_parametrics(&mut self) -> Result<BlockParametrics, String> {
        let mut params = BlockParametrics::default();
        if !self.eat("<") {
            return Ok(params);
        }
        if self.peek(0) == ">" {
            return Err(self.error("expected a block type parameter"));
        }
        self.dependent_types = true;
        let mut names = BTreeSet::new();
        self.list(">", |p| {
            let token = p.tokens[p.pos];
            let annotation = (p.peek(1) == ":").then(|| p.peek(2));
            if !names.insert(token.text) {
                let kind = match annotation {
                    None | Some("type") => "type",
                    Some("fn") => "callable",
                    Some(_) => "value",
                };
                return Err(p.error_at(
                    token.start,
                    &format!("duplicate block {kind} parameter '{}'", token.text),
                ));
            }
            match annotation {
                Some("fn") => {
                    let callback = p.callback_param()?;
                    p.bind_local_value(&callback.name);
                    params.callback_params.push(callback);
                }
                None | Some("type") => {
                    let index = params.type_params.len()
                        + params.value_parametrics.len()
                        + params.callback_params.len();
                    let (name, declaration) = p.type_parametric(index, p.identifier_predicate())?;
                    params.type_parametric_declarations.push(declaration);
                    params.type_params.push(name);
                }
                Some(_) => {
                    let formal = p.value_parametric(
                        params.value_parametrics.len() + params.callback_params.len(),
                    )?;
                    params.value_parametrics.push(formal);
                }
            }
            Ok(())
        })?;
        Ok(params)
    }

    fn block(
        &mut self,
        public: bool,
        name_position: SourcePosition,
        allowed_warnings: BTreeSet<BxWarningKind>,
        lemmas: Option<&mut Vec<InvariantLemma>>,
    ) -> Result<Block, String> {
        let name = self.ident()?;
        if lemmas.is_some() && self.peek(0) == "<" {
            return Err(self.error("BX invariants cannot have parametric bindings"));
        }
        let params = self.block_parametrics()?;
        let mut input_cycles = BTreeMap::new();
        let mut param_spans = Vec::new();
        let signature = self.block_signature(name, |parser| {
            let start = parser.tokens[parser.pos].start;
            let param = parser.param()?;
            if parser.retain_sources {
                param_spans.push(parser.span_since(start));
            }
            if parser.eat("@") {
                input_cycles.insert(param.name.clone(), parser.stage_annotation("input")?);
            }
            Ok(param)
        })?;
        if lemmas.is_some() && signature.clock.is_none() {
            return Err(self
                .error_at_position(name_position, "BX invariant blocks require a leading `clk`"));
        }
        if lemmas.is_some()
            && crate::typed::bits(&signature.result) != Some((false, 1))
            && !matches!(
                signature.result,
                Type::Named(_) | Type::ParametricBits { .. }
            )
        {
            return Err(self.error_at(
                self.tokens[self.pos - 1].start,
                &format!(
                    "BX invariant blocks must return bool, got {}",
                    signature.result
                ),
            ));
        }
        let output_cycles = self.output_cycles()?;
        self.end_signature();
        self.expect("{")?;
        if lemmas.is_none() && !self.has_local_binding(&signature.name) {
            // Only a design block introduces a callable hardware name.
            self.bind_local(&signature.name, NameKind::ModuleValue);
        }
        self.dependent_types = !params.value_parametrics.is_empty();
        self.forward_callables = true;
        self.instance_names = lemmas.is_none().then(HashSet::new);
        self.assertion_labels.clear();
        let body =
            self.with_name_scope(|p| p.block_body_contents(lemmas, /* guarded= */ false))?;
        self.instance_names = None;
        self.forward_callables = false;
        self.dependent_types = false;
        let (output, output_span) = body
            .output
            .ok_or_else(|| self.error("block requires an output expression"))?;
        if let Some(spans) = &mut self.diagnostic_body_spans {
            let mut statements = body.statement_spans.clone();
            for (index, initializer) in body.initializer_spans {
                statements[index] = initializer;
            }
            spans.insert(
                signature.name.clone(),
                BodySpans {
                    statements,
                    output: output_span,
                },
            );
        }
        let needs_source = std::mem::take(&mut self.needs_body_source)
            || self.retain_sources
            || signature.clock.is_none();
        let source = needs_source.then(|| BlockSource {
            origins: self.retain_sources.then_some(BodyOrigins {
                params: param_spans,
                statements: body.origins,
                output: output_span,
            }),
            file: SourceFile {
                text: self
                    .diagnostic_source
                    .get_or_insert_with(|| Arc::from(self.source))
                    .clone(),
                path: None,
            },
            statements: body.statement_spans,
            output: output_span,
        });
        Ok(Block {
            location: self.item_location(),
            name: signature.name,
            name_position: Some(name_position),
            source,
            allowed_warnings,
            public,
            type_params: params.type_params,
            type_parametric_declarations: params.type_parametric_declarations,
            callback_params: params.callback_params,
            value_parametrics: params.value_parametrics,
            clock: signature.clock,
            reset: signature.reset,
            params: signature.params,
            input_cycles,
            result: signature.result,
            output_cycles,
            validity: Vec::new(),
            statements: body.statements,
            output: output.value,
        })
    }

    fn ty(&mut self) -> Result<Type, String> {
        Ok(self.annotation()?.value)
    }

    /// Preserve the nominal source token alongside a written annotation.
    fn annotation(&mut self) -> Result<ParsedType, String> {
        self.parsed_ty(self.dslx_type_display || self.dslx_value_grammar())
    }

    /// Both declared functions and callback formals default to a unit result.
    fn function_result(&mut self) -> Result<ParsedType, String> {
        if self.eat("->") {
            self.annotation()
        } else {
            self.tuple_type(Vec::new())
        }
    }

    /// Parse a slice result annotation, retaining any expressions that set its
    /// signedness or width. Return their maximum height for the enclosing
    /// slice.
    fn width_slice_type(&mut self) -> Result<(WidthSliceType, usize), String> {
        let spelling = self.peek(0);
        if !matches!(spelling, "bits" | "uN" | "sN" | "xN") {
            // DSLX treats parentheses in a type annotation as tuple syntax,
            // including a single parenthesized member.
            let ty = if self.eat("(") {
                Type::Tuple(self.list(")", Self::ty)?)
            } else {
                self.ty()?
            };
            return Ok((WidthSliceType::Concrete(ty), 0));
        }
        let (signed, bit_count) = self.bit_type_expressions(Self::expr)?;
        Ok((
            WidthSliceType::Bits {
                signed: Box::new(signed.value),
                bit_count: Box::new(bit_count.value),
            },
            signed.height.max(bit_count.height),
        ))
    }

    /// Read the expressions controlling signedness and width in a bits
    /// annotation.
    fn bit_type_expressions(
        &mut self,
        nonliteral_dimension: fn(&mut Self) -> Result<ParsedExpr, String>,
    ) -> Result<(ParsedExpr, ParsedExpr), String> {
        let spelling = self.peek(0);
        self.pos += 1;
        let signed = if spelling == "xN" {
            self.expect("[")?;
            let expr = if matches!(self.peek(0), "true" | "false") && self.peek(1) == "]" {
                self.expr()?
            } else {
                nonliteral_dimension(self)?
            };
            self.expect("]")?;
            expr
        } else {
            ParsedExpr::leaf(Expr::Bool(spelling == "sN"))
        };
        self.expect("[")?;
        let bit_count = if self.plain_dimension(0) {
            self.expr()?
        } else {
            nonliteral_dimension(self)?
        };
        self.expect("]")?;
        Ok((signed, bit_count))
    }

    /// Read a constexpr dimension, preserving DSLX name resolution in
    /// overwritten literal annotations.
    fn type_dimension(&mut self) -> Result<ParsedExpr, String> {
        let start = self.tokens[self.pos].start;
        let mut dimension = if self.dependent_types
            || self.in_function_body
            || self.literal_type_context != LiteralTypeContext::Overwritten
        {
            let previous = self.literal_type_context;
            if previous == LiteralTypeContext::Overwritten {
                self.literal_type_context = LiteralTypeContext::DiscardedExpression;
            }
            let expr = self.expr();
            self.literal_type_context = previous;
            expr?
        } else {
            ParsedExpr::leaf(Expr::Name(self.name_or_qualified_member()?))
        };
        if let Expr::Name(name) = &mut dimension.value {
            if self.literal_type_context == LiteralTypeContext::Overwritten
                && !self.in_function_body
            {
                // DSLX resolves only the head of a path in a type that an
                // outer literal annotation overwrites.
                while self.eat("::") {
                    name.push_str("::");
                    name.push_str(&self.take_identifier(is_function_identifier)?);
                    self.record_qualified();
                }
                self.check_discarded_name(name, start, false)?;
            }
            validate_dslx_value_path(name).map_err(|e| self.error(&e))?;
        }
        Ok(dimension)
    }

    /// Resolve the head of a reference in a discarded dimension. The member
    /// of a qualified name does not undergo typechecking.
    fn check_discarded_name(
        &self,
        name: &str,
        start: usize,
        allow_bare_type: bool,
    ) -> Result<(), String> {
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        let type_visible = (allow_bare_type || head != name)
            && (matches!(
                self.visible_name(head),
                Some(NameKind::ModuleType | NameKind::LocalType)
            ) || crate::check::is_dslx_builtin_type(head));
        if type_visible
            || self.is_visible_value(head)
            || self.has_type_parameter_syntax(head)
            || self.is_visible_value(name)
            || crate::check::is_dslx_builtin_value(head)
            || (matches!(name, "fold" | "rfold") && self.ordinary_call_ahead())
        {
            return Ok(());
        }
        Err(self.error_at(
            start,
            &format!("unknown name '{head}' in literal annotation"),
        ))
    }

    fn parsed_ty(&mut self, singleton_tuples: bool) -> Result<ParsedType, String> {
        let mut ty = self.type_atom(singleton_tuples)?;
        while self.eat("[") {
            ty.name_token = None;
            let element = Box::new(ty.value);
            ty.value = if !self.dslx_type_display && !self.plain_dimension(0) {
                let size = self.type_dimension()?;
                ty.depth = ty.depth.max(size.height);
                Type::ParametricArray {
                    element,
                    size: Box::new(size.value),
                }
            } else {
                Type::Array {
                    element,
                    size: self.dimension()?,
                }
            };
            ty.depth += 1;
            if ty.depth > MAX_SYNTAX_DEPTH {
                return Err(self.error("type nesting exceeds 64 levels"));
            }
            self.expect("]")?;
        }
        Ok(ty)
    }

    /// The original concrete dimension syntax is one numeric token and a
    /// bracket.
    fn plain_dimension(&self, offset: usize) -> bool {
        number_token(self.peek(offset)) && self.peek(offset + 1) == "]"
    }

    /// Parse a postfix projection or a call with the receiver as argument zero.
    fn field_or_method(
        &mut self,
        start: usize,
        receiver: ParsedExpr,
    ) -> Result<ParsedExpr, String> {
        let id = self.pos;
        let name = self.field_selector()?;
        let method = self.eat("(");
        self.record_selector(id, start, receiver.name_token, method);
        if !method {
            return self.compose(
                receiver.height,
                Expr::Field {
                    value: Box::new(receiver.value),
                    name: LocatedName {
                        location: self.node_location(start, id),
                        name,
                    },
                },
            );
        }
        if name == "to_bits" {
            self.expect(")")?;
            return self.compose(
                receiver.height,
                Expr::TypeBuiltin {
                    name,
                    types: Vec::new(),
                    args: vec![receiver.value],
                },
            );
        }
        if !is_use_identifier(&name) {
            return Err(self.error("expected a method name after '.'"));
        }
        let site = self.call_site(id);
        let mut args = vec![receiver];
        args.extend(self.list(")", Self::expr)?);
        let name = LocatedName {
            location: self.node_location(start, id),
            name,
        };
        self.aggregate(args, |args| Expr::MethodCall { site, name, args })
    }

    /// Read a named field or a tuple index following a dot.
    fn field_selector(&mut self) -> Result<String, String> {
        if number_token(self.peek(0)) {
            let offset = self.tokens[self.pos].start;
            let index = u32::try_from(self.dimension()?)
                .map_err(|_| self.error_at(offset, "tuple index must fit in u32"))?;
            Ok(index.to_string())
        } else if self.value_context == ValueContext::BlockLambda && self.eat("out") {
            Ok("out".to_owned())
        } else {
            self.take_identifier(is_dslx_member_name)
        }
    }

    /// Read a concrete bit width or array dimension without truncation.
    fn dimension(&mut self) -> Result<usize, String> {
        let text = self.peek(0);
        if !text.as_bytes().first().is_some_and(u8::is_ascii_digit) {
            return Err(self.error("expected a concrete nonnegative size"));
        }
        let text = normalized_integer(text)
            .ok_or_else(|| self.error("expected a concrete nonnegative size"))?;
        let (digits, radix) = radix_digits(&text);
        let size = usize::from_str_radix(digits, radix)
            .map_err(|_| self.error("expected a concrete nonnegative size that fits usize"))?;
        self.pos += 1;
        Ok(size)
    }

    /// Read each explicit argument using its formal's type or value grammar.
    fn struct_arguments(&mut self, name: &str) -> Result<StructArguments, String> {
        let Some(grammar) = self.type_structs.get(name).cloned() else {
            let arguments = self.parsed_angle_arguments()?;
            return self.classify_struct_arguments(arguments);
        };
        self.expect("<")?;
        let singleton_tuples = self.dslx_value_grammar();
        let mut height = 0;
        self.nested(|p| match grammar {
            StructArgumentGrammar::Types => {
                let args = p.list(">", |p| {
                    let arg = p.parsed_ty(singleton_tuples)?;
                    height = height.max(arg.depth);
                    Ok(arg.value)
                })?;
                Ok(StructArguments::Types { args, height })
            }
            StructArgumentGrammar::Mixed(kinds) => {
                let mut formals = kinds.iter();
                let args = p.list(">", |p| match formals.next() {
                    Some(StructParametricKind::Type) => {
                        let arg = p.parsed_ty(singleton_tuples)?;
                        height = height.max(arg.depth);
                        Ok(StructArgument::Type(arg.value))
                    }
                    Some(StructParametricKind::Value) => {
                        let start = p.tokens[p.pos];
                        let arg = p.parametric_argument()?;
                        p.validate_struct_value_argument(start, &arg.value)?;
                        height = height.max(arg.height);
                        Ok(StructArgument::Value(arg.value))
                    }
                    None => Err(p.error(&format!(
                        "struct '{name}' accepts at most {} parametric arguments",
                        kinds.len()
                    ))),
                })?;
                Ok(StructArguments::Mixed { args, height })
            }
        })
    }

    /// Read explicit value arguments before their enclosing syntax is known.
    fn parsed_angle_arguments(&mut self) -> Result<ParsedAngleArguments, String> {
        self.expect("<")?;
        let mut starts = Vec::new();
        let mut height = 0;
        let args = self.list(">", |p| {
            starts.push(p.pos);
            let actual = p.parametric_argument()?;
            height = height.max(actual.height);
            Ok(actual.value)
        })?;
        Ok(ParsedAngleArguments {
            args,
            starts,
            height,
        })
    }

    /// Compact unannotated decimal arguments. Keep the radix of bit-pattern
    /// literals because a signed formal can accept `0xff` and reject `255`.
    fn classify_struct_arguments(
        &self,
        ParsedAngleArguments {
            args,
            starts,
            height,
        }: ParsedAngleArguments,
    ) -> Result<StructArguments, String> {
        let mut concrete = Vec::new();
        for (arg, start) in args.iter().zip(starts) {
            let start = self.tokens[start];
            self.validate_struct_value_argument(start, arg)?;
            if start.text != "{"
                && let Expr::Literal { ty: None, text } = arg
                && let Ok(value) = text.parse::<u32>()
            {
                concrete.push(value);
            }
        }
        Ok(if concrete.len() == args.len() {
            StructArguments::Concrete(concrete)
        } else {
            StructArguments::Computed { args, height }
        })
    }

    /// Bare struct arguments name DSLX values. A braced expression follows
    /// its own lexical expression grammar.
    fn validate_struct_value_argument(&self, start: Token<'_>, arg: &Expr) -> Result<(), String> {
        if start.text != "{"
            && let Expr::Name(name) = arg
        {
            validate_dslx_value_path(name).map_err(|e| self.error_at(start.start, &e))?;
        }
        Ok(())
    }

    fn type_atom(&mut self, singleton_tuples: bool) -> Result<ParsedType, String> {
        if self.eat("(") {
            return self.nested(|parser| {
                let member = |p: &mut Self| p.parsed_ty(singleton_tuples);
                if singleton_tuples {
                    let fields = parser.list(")", member)?;
                    parser.tuple_type(fields)
                } else {
                    parser.parenthesized(member, Self::tuple_type)
                }
            });
        }
        let spelling = self.peek(0);
        let mut name_token = None;
        let value = if self.eat("bool") {
            Type::Bool
        } else if matches!(spelling, "bits" | "uN" | "sN" | "xN") {
            let concrete = if spelling == "xN" {
                matches!(self.peek(2), "true" | "false")
                    && self.peek(3) == "]"
                    && self.plain_dimension(5)
            } else {
                self.plain_dimension(2)
            };
            if !self.dslx_type_display && !concrete {
                let (signed, width) = self.bit_type_expressions(Self::type_dimension)?;
                return Ok(ParsedType {
                    value: Type::ParametricBits {
                        signed: Box::new(signed.value),
                        width: Box::new(width.value),
                    },
                    depth: signed.height.max(width.height),
                    name_token: None,
                });
            }
            self.pos += 1;
            let signed = if spelling == "xN" {
                self.expect("[")?;
                let signed = match self.peek(0) {
                    "true" => true,
                    "false" => false,
                    _ => return Err(self.error("expected a concrete boolean signedness")),
                };
                self.pos += 1;
                self.expect("]")?;
                signed
            } else {
                spelling == "sN"
            };
            self.expect("[")?;
            let width = self.dimension()?;
            self.expect("]")?;
            Type::Bits { signed, width }
        } else if !self.dslx_type_display
            && let Some(width) = fixed_width(spelling)
        {
            // Native DSLX bits display as uN[W] or sN[W]. A displayed name
            // such as u84 can instead denote an enum declared by DSLX.
            self.pos += 1;
            Type::Bits {
                signed: spelling.starts_with('s'),
                width,
            }
        } else if self.dslx_type_display {
            return Err(self.error("unsupported DSLX result type (expected bits, tuple, or array)"));
        } else {
            if spelling == "self"
                && self.literal_type_head(spelling)
                && !self.has_type_parameter_syntax(spelling)
            {
                return Err(self.error("the keyword 'self' cannot refer to a type alias"));
            }
            if spelling == "_"
                && (self.literal_type_head(spelling) || self.is_visible_value(spelling))
                && !self.has_type_parameter_syntax(spelling)
                && !self.visible_literal_type(spelling, false)
            {
                return Err(self.error("'_' does not name a type in this scope"));
            }
            // A cast can be followed immediately by a less-than comparison.
            // Type parameters can name scalar cast targets, including
            // in a tuple of comparisons such as (x as T < 1, 2 > (y)).
            let after_as = self.pos > 0 && self.tokens[self.pos - 1].text == "as";
            let name = self.name_or_qualified_member()?;
            name_token = self.source_token(self.pos - 1);
            if self.literal_type_context == LiteralTypeContext::Overwritten
                || self.in_discarded_function_dimension()
            {
                self.record_overwritten_type(&name)?;
            }
            if self.eat_turbofish()
                || (self.peek(0) == "<"
                    && (!after_as || self.struct_arguments_end(self.pos).is_some()))
            {
                let (value, depth) = match self.struct_arguments(&name)? {
                    StructArguments::Concrete(args) => (Type::Applied { name, args }, 0),
                    StructArguments::Computed { args, height } => {
                        (Type::ParametricStruct { name, args }, height + 1)
                    }
                    StructArguments::Types { args, height } => {
                        (Type::TypeApplied { name, args }, height + 1)
                    }
                    StructArguments::Mixed { args, height } => {
                        (Type::MixedApplied { name, args }, height + 1)
                    }
                };
                if depth > MAX_SYNTAX_DEPTH {
                    return Err(self.error("type nesting exceeds 64 levels"));
                }
                return Ok(ParsedType {
                    value,
                    depth,
                    name_token,
                });
            } else {
                Type::Named(name)
            }
        };
        Ok(ParsedType {
            value,
            depth: 0,
            name_token,
        })
    }

    fn tuple_type(&self, fields: Vec<ParsedType>) -> Result<ParsedType, String> {
        let depth = 1 + fields.iter().map(|field| field.depth).max().unwrap_or(0);
        if depth > 64 {
            return Err(self.error("type nesting exceeds 64 levels"));
        }
        Ok(ParsedType {
            value: Type::Tuple(fields.into_iter().map(|field| field.value).collect()),
            depth,
            name_token: None,
        })
    }

    /// Distinguish grouping (x) from a singleton tuple (x,).
    fn parenthesized<T>(
        &mut self,
        mut item: impl FnMut(&mut Self) -> Result<T, String>,
        tuple: impl FnOnce(&Self, Vec<T>) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.eat(")") {
            return tuple(self, Vec::new());
        }
        let first = item(self)?;
        if self.eat(")") {
            return Ok(first);
        }
        self.expect(",")?;
        let mut fields = vec![first];
        fields.extend(self.list(")", item)?);
        tuple(self, fields)
    }

    fn block_body_contents(
        &mut self,
        mut lemmas: Option<&mut Vec<InvariantLemma>>,
        guarded: bool,
    ) -> Result<Body, String> {
        let mut statements = Vec::new();
        let mut statement_spans = Vec::new();
        let mut origins = Vec::new();
        let mut initializer_spans = Vec::new();
        while !self.eat("}") {
            let start_token = self.pos;
            let start = self.tokens[start_token].start;
            let mut origin_start = start;
            let mut origin = None;
            let mut nested = Vec::new();
            // A DSLX use leaf can be named reg. A following name distinguishes
            // a register declaration from a call or constructor.
            if self.peek(0) == "reg" && is_identifier(self.peek(1)) {
                self.pos += 1;
                let id = self.pos;
                let param = self.param()?;
                // Unlike a let initializer, the reset is checked with the
                // register name already in scope.
                let visible = self.pos;
                self.bind_local_value(&param.name);
                let reset = if self.eat("=") {
                    Some(self.expr()?.value)
                } else {
                    None
                };
                self.record_local(id, start_token..self.pos, visible, param.ty.name_token);
                statements.push(Stmt::Reg {
                    name: param.name,
                    ty: param.ty.value,
                    reset,
                });
            } else if self.eat_attribute_start("lemma") {
                self.expect("]")?;
                self.record_attribute(start_token);
                let lemmas = lemmas.as_deref_mut().ok_or_else(|| {
                    self.error("#[lemma] requires the top level of an #[invariant] block")
                })?;
                self.expect("let")?;
                let position = self.position_at(self.tokens[self.pos].start);
                let head = self.let_head(true)?;
                let mut statement = self.let_stmt(head, None)?.statement;
                let Stmt::Let {
                    name: binding, ty, ..
                } = &mut statement
                else {
                    return Err(self.error("#[lemma] requires a single named let binding"));
                };
                ty.get_or_insert(Type::Bool);
                let observation = Stmt::Let {
                    instance_name: None,
                    name: InvariantLemma::observation_name(lemmas.len()).into(),
                    ty: Some(Type::Bool),
                    value: Expr::Name(binding.name.clone()),
                };
                lemmas.push(InvariantLemma {
                    name: binding.name.clone(),
                    position,
                });
                statements.push(statement);
                statement_spans.push(self.span_since(start));
                if self.retain_sources {
                    origins.push(StatementOrigin::leaf(self.span_since(start)));
                }
                statements.push(observation);
            } else if let Some(parsed) = self.try_parse_block_let()? {
                origin = parsed.initializer;
                if !guarded && let Some(span) = parsed.initializer {
                    initializer_spans.push((statements.len(), span));
                }
                statements.push(parsed.statement);
            } else if self.peek(0) == "const_assert!" {
                if guarded {
                    return Err(self.error("const_assert! requires the top level of a block body"));
                }
                self.pos += 1;
                let (assertion, _) = self.with_value_grammar(Self::const_assert_predicate)?;
                statements.push(Stmt::ConstAssert(assertion));
            } else if self.peek(0) == "assert!"
                && self.peek(1) == "("
                && self.delimited_followed_by(2, "(", ")", ";")
            {
                // A BX function may also be named assert!. Only the statement
                // spelling consumes a standalone call and its semicolon.
                self.pos += 1;
                let position = self.position_at(start);
                let (predicate, label) = self.assert_arguments(/* hardware= */ true)?;
                self.needs_body_source = true;
                statements.push(Stmt::Assert {
                    predicate: predicate.value,
                    label,
                    position,
                });
            } else if self.peek(0) == "inst" && is_identifier(self.peek(1)) && self.peek(2) == ":" {
                return Err(self.error("use `let name = child(args);` to instantiate a block"));
            } else if self.peek(1) == ":=" {
                let name = self.ident()?;
                self.expect(":=")?;
                origin_start = self.tokens.get(self.pos).map_or(start, |t| t.start);
                statements.push(Stmt::Write {
                    name,
                    value: self.expr()?.value,
                });
            } else if self.peek(1) == "=" {
                let driver = self.wire_driver()?;
                origin = driver.initializer;
                statements.push(driver.statement);
            } else if self.peek(1) == "." && self.peek(3) == ":=" {
                return Err(self.error(
                    "pass child inputs as call arguments; use a deferred let for feedback",
                ));
            } else if self.eat("if") {
                let keyword = self.pos - 1;
                origin_start = self.tokens.get(self.pos).map_or(start, |t| t.start);
                let condition = self.full_expr(Braces::Body)?;
                origin = Some(self.span_since(origin_start));
                self.expect("{")?;
                if self.delimited_followed_by(0, "{", "}", "else") {
                    let then_value = self.nested(Self::expression_scope)?;
                    let expr =
                        self.if_tail(condition, then_value, ConditionalKind::Runtime, false)?;
                    let output = self.expr_tail(keyword, expr, 0, Braces::Struct)?;
                    let span = self.span_since(start);
                    self.expect("}")?;
                    return Ok(Body {
                        statements,
                        origins,
                        statement_spans,
                        initializer_spans,
                        output: Some((output, span)),
                    });
                }
                let then_body = self.nested(|p| {
                    p.with_name_scope(|p| p.block_body_contents(None, /* guarded= */ true))
                })?;
                if then_body.output.is_some() {
                    return Err(self.error("value-producing if requires an else arm"));
                }
                nested = then_body.origins;
                statements.push(Stmt::If {
                    condition: condition.value,
                    body: then_body.statements,
                });
            } else {
                let output = self.expr()?;
                let span = self.span_since(start);
                if self.peek(0) == ";" && output.value.call_site().is_some() {
                    // A standalone helper call wires the same circuit as
                    // `let _ = check(x);`, including any runtime assertions.
                    statements.push(Stmt::LetPattern(LetBinding {
                        instance_name: None,
                        pattern: BindingPattern::Name("_".into()),
                        ty: None,
                        value: output.value,
                    }));
                } else {
                    self.expect("}")?;
                    return Ok(Body {
                        statements,
                        origins,
                        statement_spans,
                        initializer_spans,
                        output: Some((output, span)),
                    });
                }
            }
            if self.retain_sources {
                origins.push(StatementOrigin {
                    location: origin.unwrap_or_else(|| self.span_since(origin_start)),
                    body: nested,
                });
            }
            if !matches!(statements.last(), Some(Stmt::If { .. })) {
                self.expect(";")?;
            }
            statement_spans.push(self.span_since(start));
        }
        Ok(Body {
            statements,
            origins,
            statement_spans,
            initializer_spans,
            output: None,
        })
    }

    /// Cover the tokens consumed since the given source offset.
    fn span_since(&self, start: usize) -> SourceSpan {
        let last = self.tokens[self.pos - 1];
        SourceSpan {
            start,
            end: last.start + last.text.len(),
        }
    }

    /// Look past the contents of a delimited group to distinguish an expression
    /// from a block statement. The offset starts just past the opening token.
    fn delimited_followed_by(&self, offset: usize, open: &str, close: &str, after: &str) -> bool {
        self.after_delimited(offset, open, close)
            .is_some_and(|end| self.peek(end) == after)
    }

    /// Return the offset after the matching delimiter, starting just inside it.
    fn after_delimited(&self, offset: usize, open: &str, close: &str) -> Option<usize> {
        let mut depth = 0;
        for (i, token) in self.tokens[self.pos + offset..].iter().enumerate() {
            if token.text == open {
                depth += 1;
            } else if token.text == close {
                if depth == 0 {
                    return Some(offset + i + 1);
                }
                depth -= 1;
            }
        }
        None
    }

    /// Parse a driver in a block or structural unroll, preserving the height
    /// of its expression for the enclosing unroll's syntax depth check.
    fn wire_driver(&mut self) -> Result<ParsedBindingStatement, String> {
        let name = self.ident()?;
        self.expect("=")?;
        let start = self.tokens[self.pos].start;
        let value = self.expr()?;
        Ok(ParsedBindingStatement {
            statement: Stmt::DriveWire {
                name,
                value: value.value,
            },
            height: value.height,
            initializer: self.retain_sources.then(|| self.span_since(start)),
        })
    }

    /// Parse a plain or annotated let in a block or structural unroll.
    fn try_parse_block_let(&mut self) -> Result<Option<ParsedBindingStatement>, String> {
        let start = self.pos;
        let instance_name = if self.eat("let") {
            None
        } else if self.eat_attribute_start("instance_name") {
            let name = self.instance_name_argument()?;
            self.expect("]")?;
            self.record_attribute(start);
            self.expect("let")?;
            Some(name)
        } else {
            return Ok(None);
        };
        let head = self.let_head(true)?;
        if instance_name.is_none() && self.peek(0) == ";" {
            let (mut binding, ty) = match (head.pattern, head.ty) {
                (BindingPattern::Name(binding), Some(ty)) if !binding.is_wildcard() => {
                    (binding, ty)
                }
                _ => {
                    return Err(
                        self.error("deferred let requires a single name and an explicit type")
                    );
                }
            };
            self.record_value_binding(head.start + 1, ty.name_token);
            binding.location = self.node_location(head.start, head.start + 1);
            self.bind_local_value(&binding.name);
            self.needs_body_source = true;
            return Ok(Some(ParsedBindingStatement {
                statement: Stmt::Wire {
                    name: binding,
                    ty: ty.value,
                },
                height: 0,
                initializer: None,
            }));
        }
        self.let_stmt(head, instance_name).map(Some)
    }

    /// Name the source site once, before unrolling or specialization.
    fn instance_name_argument(&mut self) -> Result<String, String> {
        self.expect("(")?;
        let name = self
            .peek_quoted_string()
            .filter(|s| is_identifier_word(s))
            .ok_or_else(|| {
                self.error("expected a quoted instance name matching [A-Za-z_][A-Za-z0-9_]*")
            })?
            .to_owned();
        if !xlsynth_pir::ir_builder::is_valid_identifier(&name)
            || xlsynth_vast::is_system_verilog_keyword(&name)
        {
            return Err(self.error(&format!(
                "reserved instance name '{name}' in XLS IR or SystemVerilog"
            )));
        }
        let Some(names) = &mut self.instance_names else {
            return Err(self.error("#[instance_name] requires a design block"));
        };
        if !names.insert(name.clone()) {
            return Err(self.error(&format!("duplicate instance name '{name}' in block")));
        }
        self.pos += 1;
        self.expect(")")?;
        Ok(name)
    }

    /// Keep the named block statement representation for a simple binding.
    fn let_stmt(
        &mut self,
        head: LetHead,
        instance_name: Option<String>,
    ) -> Result<ParsedBindingStatement, String> {
        let equals = self.pos;
        let (binding, height) = self.let_initializer(head, instance_name)?;
        let initializer = (self.retain_sources || self.diagnostic_body_spans.is_some())
            .then(|| self.span_since(self.tokens[equals + 1].start));
        let statement = match binding {
            LetBinding {
                pattern: BindingPattern::Name(binding),
                ty,
                value,
                instance_name,
            } if !binding.is_wildcard() => Stmt::Let {
                name: binding,
                ty,
                value,
                instance_name,
            },
            binding => Stmt::LetPattern(binding),
        };
        Ok(ParsedBindingStatement {
            statement,
            height,
            initializer,
        })
    }

    /// Parse block and function let patterns alike. Each name enters scope
    /// after the entire initializer, including its annotation.
    fn let_binding(&mut self, dslx_tuple_patterns: bool) -> Result<(LetBinding, usize), String> {
        let head = self.let_head(dslx_tuple_patterns)?;
        self.let_initializer(head, None)
    }

    /// Parse a let pattern and its optional type without binding its names.
    fn let_head(&mut self, dslx_tuple_patterns: bool) -> Result<LetHead, String> {
        let start = self.pos - 1;
        let mut names = BTreeMap::new();
        let tuple_pattern = self.peek(0) == "(";
        // DSLX accepts a struct pattern only as the whole left-hand side.
        let pattern = if self.dialect == Dialect::Bx
            && !tuple_pattern
            && matches!(self.peek(1), "{" | "<" | "::")
        {
            let ty = self.type_atom(self.dslx_value_grammar())?;
            self.expect("{")?;
            self.struct_pattern(ty, &mut names)?
        } else {
            self.binding_pattern(
                &mut names,
                self.pattern_identifier_predicate(dslx_tuple_patterns),
                PatternSite::Binding,
            )?
        };
        let pattern_end = self.pos;
        let ty = if self.eat(":") {
            // DSLX treats `(T)` as a singleton tuple at every nesting level.
            // Ordinary BX annotations retain their parenthesized type grammar.
            Some(if tuple_pattern && dslx_tuple_patterns {
                self.parsed_ty(true)?
            } else {
                self.annotation()?
            })
        } else {
            None
        };
        Ok(LetHead {
            start,
            pattern_end,
            pattern,
            ty,
            names,
        })
    }

    /// Parse the initializer in the enclosing scope and introduce the names.
    fn let_initializer(
        &mut self,
        mut head: LetHead,
        instance_name: Option<String>,
    ) -> Result<(LetBinding, usize), String> {
        let equals = self.pos;
        self.expect("=")?;
        let value = self.expr()?;
        // DSLX's single-name let hides a type named '_'. A wildcard inside a
        // destructuring pattern discards the value without hiding the type.
        if self.literal_type_head("_")
            && matches!(&head.pattern, BindingPattern::Name(binding) if binding.is_wildcard())
        {
            self.bind_local_value("_");
        }
        if self.locations.is_some() {
            self.locate_let_pattern(&mut head.pattern, head.start, &head.names);
        }
        let annotation = head.ty.as_ref().and_then(|ty| ty.name_token);
        for (name, id) in head.names {
            self.record_local(id, head.start..self.pos, self.pos, annotation);
            self.record_initializer(
                id,
                head.start + 1..head.pattern_end,
                equals,
                value.name_token,
            );
            self.bind_local_value(&name);
        }
        Ok((
            LetBinding {
                instance_name,
                pattern: head.pattern,
                ty: head.ty.map(|ty| ty.value),
                value: value.value,
            },
            value.height,
        ))
    }

    fn expr(&mut self) -> Result<ParsedExpr, String> {
        self.full_expr(Braces::Struct)
    }

    fn full_expr(&mut self, braces: Braces) -> Result<ParsedExpr, String> {
        self.full_expr_at(0, braces)
    }

    /// DSLX ends a full expression at the closing brace of a standalone scope
    /// or the closing parenthesis of a fold that begins that expression.
    fn full_expr_at(&mut self, min: u8, braces: Braces) -> Result<ParsedExpr, String> {
        if self.peek(0) == "{" && (self.in_value_body() || self.peek(1) == "let") {
            self.pos += 1;
            return self.nested(Self::expression_scope);
        }
        let dslx_precedence =
            self.dslx_value_grammar() || self.expression_grammar == ExpressionGrammar::DslxOperand;
        if dslx_precedence && self.eat("unroll_for!") {
            return self.nested(Self::unroll_for);
        }
        if dslx_precedence && self.starts_counted_for() {
            self.pos += 1;
            return self.nested(Self::counted_for);
        }
        self.expr_at(min, braces)
    }

    /// Parse the condition and the opening brace. An unparenthesized name here
    /// refers to the condition signal even when a brace follows it.
    fn condition(&mut self) -> Result<ParsedExpr, String> {
        let condition = self.full_expr(Braces::Body)?;
        self.expect("{")?;
        Ok(condition)
    }

    /// In a function scope `const` also introduces a declaration. In block
    /// expressions the word alone remains a legal BX identifier.
    fn starts_const_if(&self) -> bool {
        self.peek(0) == "const" && self.peek(1) == "if"
    }

    fn if_expr(&mut self, kind: ConditionalKind, statement: bool) -> Result<ParsedExpr, String> {
        let condition = self.condition()?;
        let then_value = self.if_arm(statement)?;
        self.if_tail(condition, then_value, kind, statement)
    }

    /// Test conditionals retain the assertion syntax of a statement body.
    fn if_arm(&mut self, statement: bool) -> Result<ParsedExpr, String> {
        if statement {
            self.with_name_scope(|p| p.value_scope_contents(ValueScopeKind::StatementBody, None))
        } else {
            self.expression_scope()
        }
    }

    /// Enable DSLX tuple lets in a block's pure expression scope while
    /// preserving its fold precedence and the grammar of existing operands.
    fn expression_scope(&mut self) -> Result<ParsedExpr, String> {
        if self.dslx_value_grammar() || self.expression_grammar == ExpressionGrammar::DslxOperand {
            return self.value_scope();
        }
        let outer = std::mem::replace(&mut self.expression_grammar, ExpressionGrammar::BlockScope);
        let result =
            self.with_name_scope(|p| p.value_scope_contents(ValueScopeKind::BlockExpression, None));
        self.expression_grammar = outer;
        result
    }

    /// Braced match subjects and arm results introduce a pure value scope
    /// in both functions and blocks.
    fn match_value(&mut self, braces: Braces) -> Result<ParsedExpr, String> {
        if self.eat("{") {
            self.nested(Self::value_scope)
        } else {
            self.full_expr(braces)
        }
    }

    /// Retain arms in source order without constructing a nested condition
    /// tree. The result height depends on the deepest arm, not their count.
    fn match_expr(&mut self, kind: ConditionalKind) -> Result<ParsedExpr, String> {
        let subject = self.match_value(Braces::MatchArms)?;
        self.expect("{")?;
        let mut height = subject.height;
        let mut spellings = MatchPatternSpellings::default();
        let arms = self.list("}", |parser| {
            parser.with_name_scope(|parser| {
                let first_binding = parser.visible_names.mark();
                let mut patterns = vec![parser.match_arm_pattern(&mut spellings)?];
                while parser.eat("|") {
                    patterns.push(parser.match_arm_pattern(&mut spellings)?);
                }
                if patterns.len() > 1
                    && let Some(name) = parser.visible_names.names_since(first_binding).next()
                {
                    return Err(parser.error(&format!(
                        "cannot bind '{name}' in a match arm with multiple patterns"
                    )));
                }
                parser.expect("=>")?;
                let value = parser.match_value(Braces::Struct)?;
                height = height.max(value.height);
                Ok(MatchArm {
                    patterns,
                    value: value.value,
                })
            })
        })?;
        let subject = Box::new(subject.value);
        let value = match kind {
            ConditionalKind::Runtime => Expr::Match { subject, arms },
            ConditionalKind::Const => Expr::ConstMatch { subject, arms },
        };
        self.compose(height, value)
    }

    /// Detect repeated spellings even when the pattern has an empty domain.
    fn match_arm_pattern(
        &mut self,
        spellings: &mut MatchPatternSpellings,
    ) -> Result<MatchPattern, String> {
        let first = self.pos;
        spellings.current.clear();
        spellings.bindings.clear();
        let pattern = self.match_pattern(spellings)?;
        let message = match &pattern {
            MatchPattern::Wildcard => "exact-duplicate wildcard match pattern",
            MatchPattern::Tuple(_) | MatchPattern::Binding(_) => "exact-duplicate match pattern",
            MatchPattern::Range { .. } => "duplicate range pattern",
            // Scalar literal equality is checked at the subject's concrete
            // type. A rest marker occurs only inside a tuple.
            MatchPattern::Literal(_) | MatchPattern::Rest => return Ok(pattern),
        };
        if !spellings.seen.insert(spellings.current.clone()) {
            return Err(self.error_at(self.tokens[first].start, message));
        }
        Ok(pattern)
    }

    /// Parse tuple patterns recursively, building a key for the full pattern.
    fn match_pattern(
        &mut self,
        spellings: &mut MatchPatternSpellings,
    ) -> Result<MatchPattern, String> {
        if self.eat("_") {
            self.record_wildcard(self.pos - 1);
            spellings.current.push('_');
            return Ok(MatchPattern::Wildcard);
        }
        if self.eat("(") {
            spellings.current.push('(');
            return self.nested(|parser| {
                let mut seen_rest = false;
                let fields = parser.list(")", |parser| {
                    let field = if parser.eat("..") {
                        if seen_rest {
                            return Err(parser.error("duplicate rest marker in tuple pattern"));
                        }
                        seen_rest = true;
                        spellings.current.push_str("..");
                        MatchPattern::Rest
                    } else {
                        parser.match_pattern(spellings)?
                    };
                    spellings.current.push(',');
                    Ok(field)
                })?;
                spellings.current.push(')');
                Ok(MatchPattern::Tuple(fields))
            });
        }
        if self.peek(0) == ".." {
            return Err(self.error("rest marker requires a tuple pattern"));
        }
        let first = self.pos;
        let mut end = 1;
        while end < 5 && self.peek(end) == "::" && is_function_identifier(self.peek(end + 1)) {
            end += 2;
        }
        if is_function_identifier(self.peek(0)) && matches!(self.peek(end), "=>" | "|" | "," | ")")
        {
            let token = self.peek(0);
            if end == 1 && spellings.bindings.contains(token) {
                return Err(self.error(&format!("duplicate match binding '{token}'")));
            }
            if end == 1
                && self.visible_name(token).is_none()
                && !self.match_module_names.contains(token)
                && !self.literal_type_heads.contains(token)
                && is_match_binding_name(token)
            {
                self.bind_local_value(token);
                spellings.current.push_str(token);
                spellings.bindings.insert(token.to_owned());
                self.pos += 1;
                self.record_parameter(first, None);
                return Ok(MatchPattern::Binding(token.to_owned()));
            }
            if self.in_discarded_function_dimension()
                && end == 1
                && self.visible_name(self.peek(0)).is_none()
                && !crate::check::is_dslx_builtin_value(self.peek(0))
            {
                // An unbound bare pattern introduces a name for this arm.
                self.bind_local_value(self.peek(0));
            }
            // The checker resolves a scalar constant, value parametric, or enum
            // member. DSLX requires numeric literals on both sides of a range.
            let name = self.name_or_qualified_member()?;
            let value = self.named_value(name)?;
            spellings
                .current
                .extend(self.tokens[first..self.pos].iter().map(|token| token.text));
            return Ok(MatchPattern::Literal(value));
        }
        if self.named_literal_type_at(0) && !self.has_type_parameter_syntax(self.peek(0)) {
            return Err(self.error("a match pattern cannot start with an alias-annotated literal"));
        }
        let start = self.pattern_literal()?;
        append_literal_pattern_spelling(&mut spellings.current, &self.tokens[first..self.pos]);
        let separator = self.pos;
        let inclusive = self.eat("..=");
        if inclusive || self.eat("..") {
            let end = self.pattern_literal()?;
            spellings.current.push_str(self.tokens[separator].text);
            append_literal_pattern_spelling(
                &mut spellings.current,
                &self.tokens[separator + 1..self.pos],
            );
            Ok(MatchPattern::Range {
                start,
                end,
                inclusive,
            })
        } else {
            Ok(MatchPattern::Literal(start))
        }
    }

    /// DSLX range endpoints use the same number grammar as literal patterns.
    fn pattern_literal(&mut self) -> Result<Expr, String> {
        if self.eat("true") {
            return Ok(Expr::Bool(true));
        }
        if self.eat("false") {
            return Ok(Expr::Bool(false));
        }
        let literal = if self.starts_bit_literal()? {
            let ty = self.parsed_ty(self.dslx_value_grammar())?;
            if !matches!(
                ty.value,
                Type::Bool | Type::Bits { .. } | Type::ParametricBits { .. } | Type::Named(_)
            ) {
                return Err(self.error("match patterns require a scalar literal type"));
            }
            self.expect(":")?;
            self.annotated_literal(ty)?
        } else if number_token(self.peek(0)) || self.tokens[self.pos].character.is_some() {
            self.literal(None)?
        } else {
            return Err(self.error("expected a scalar match pattern (literal, range, or _)"));
        };
        if !matches!(&literal.value, Expr::Literal { .. }) {
            return Err(self.error("match patterns require a scalar literal"));
        }
        Ok(literal.value)
    }

    /// In a match subject, distinguish a struct constructor from the pattern
    /// list by what follows the opening brace.
    fn struct_braces(&self, braces: Braces) -> bool {
        match braces {
            Braces::Struct => true,
            Braces::Body => false,
            // An unrolled range can begin with a struct projection. The
            // iteration body's closing brace is followed by the seed.
            Braces::UnrollIterable => {
                if !matches!(self.peek(1), "}" | "..") && !matches!(self.peek(2), "," | ":" | "}") {
                    return false;
                }
                let mut depth = 0;
                for (offset, token) in self.tokens[self.pos..].iter().enumerate() {
                    match token.text {
                        "{" => depth += 1,
                        "}" => {
                            depth -= 1;
                            if depth == 0 {
                                return self.peek(offset + 1) != "(";
                            }
                        }
                        _ => { /* Only braces delimit the struct literal or loop body. */ }
                    }
                }
                false
            }
            Braces::MatchArms => {
                let first = self.peek(1);
                let next = self.peek(2);
                if first == ".." {
                    return true;
                }
                if first == "}" {
                    return matches!(next, "." | "[" | "as" | "{" | ".." | "..=")
                        || BinaryOp::from_spelling(next).is_some();
                }
                let field = is_function_identifier(first)
                    || !self.dslx_value_grammar() && is_identifier(first);
                if next == ":" && self.named_literal_type_at(1) {
                    // Both a field initializer and an annotated integer pattern
                    // can start with `T:0`. Only the latter continues to an arm
                    // arrow before a comma or brace.
                    return self.tokens[self.pos + 3..]
                        .iter()
                        .find(|t| matches!(t.text, "=>" | "," | "{" | "}"))
                        .is_none_or(|t| t.text != "=>");
                }
                field && matches!(next, ":" | "," | "}")
            }
        }
    }

    /// BX block names predate the match keyword. An arrow in the following
    /// braces distinguishes `match (x) { ... }` from a call named `match`,
    /// and `match - x { ... }` from a subtraction in an existing guard.
    fn block_match_ahead(&self) -> bool {
        let next = self.peek(1);
        if !matches!(next, "(" | "[" | "{" | "-") {
            return next != "as"
                && (is_dslx_member_name(next)
                    || number_token(next)
                    || self.tokens[self.pos + 1].character.is_some()
                    || next == "!");
        }
        let mut depth = 0usize;
        let mut brace_offset = None;
        for (offset, token) in self.expression_lookahead(self.pos + 1) {
            match token.text {
                "(" | "[" | "{" => {
                    if depth == 0 {
                        brace_offset = (token.text == "{").then_some(offset);
                    }
                    depth += 1;
                }
                "=>" if depth == 1 && brace_offset.is_some_and(|start| start > 0) => return true,
                "," | ";" | "=>" if depth == 0 => return false,
                ")" | "]" | "}" => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                    if depth == 0 && brace_offset.is_some() {
                        let after = self.peek(offset + 2);
                        if !matches!(after, "{" | "." | "[" | "as" | ".." | "..=")
                            && BinaryOp::from_spelling(after).is_none()
                        {
                            return false;
                        }
                    }
                }
                _ => { /* Other tokens can occur inside the subject or arm. */ }
            }
        }
        false
    }

    /// Both loop spellings allow an optional element and accumulator type pair.
    fn loop_annotation(
        &mut self,
        binders: &BTreeMap<String, usize>,
    ) -> Result<Option<(Type, Type)>, String> {
        if !self.eat(":") {
            return Ok(None);
        }
        // The names are in scope while parsing the binder annotation. The
        // iterable and seed are parsed in the enclosing scope.
        self.with_name_scope(|p| {
            for (name, &id) in binders {
                p.record_local(id, id..id + 1, p.pos, None);
                p.bind_loop_annotation_value(name);
            }
            p.expect("(")?;
            let element = p.ty()?;
            p.expect(",")?;
            let accumulator = p.ty()?;
            p.eat(",");
            p.expect(")")?;
            Ok(Some((element, accumulator)))
        })
    }

    /// Loop bindings enter scope only in the body, not the iterable or seed.
    fn bind_loop_names(&mut self, names: BTreeMap<String, usize>) {
        for (name, id) in names {
            self.record_local(id, id..id + 1, self.pos, None);
            self.bind_local_value(&name);
        }
    }

    /// Parse a pure counted fold in either a block or a local function.
    fn counted_for(&mut self) -> Result<ParsedExpr, String> {
        // Each nested fold retains its entire expression parser frame.
        stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
            self.with_value_grammar(Self::counted_for_contents)
        })
    }

    /// A seedless loop can bind an entire tuple as its element. Keep that
    /// pattern intact until we know whether the body is followed by a seed.
    fn loop_head(&mut self, site: PatternSite) -> Result<LoopHead, String> {
        let mut names = BTreeMap::new();
        let possible_table = self.in_function_body && matches!(site, PatternSite::Binding);
        if !possible_table {
            self.expect("(")?;
        }
        let dslx = self.dslx_value_grammar();
        let element =
            self.binding_pattern(&mut names, self.pattern_identifier_predicate(dslx), site)?;
        let accumulator = if possible_table {
            BindingPattern::Name("_".into())
        } else {
            self.expect(",")?;
            let accumulator =
                self.binding_pattern(&mut names, self.pattern_identifier_predicate(dslx), site)?;
            self.eat(",");
            self.expect(")")?;
            accumulator
        };
        let annotation = self.loop_annotation(&names)?;
        self.expect("in")?;
        Ok(LoopHead {
            element,
            accumulator,
            names,
            annotation,
        })
    }

    /// An empty `()` after a table is the next expression, not a seed.
    fn has_counted_seed(&self, offset: usize) -> bool {
        self.peek(offset) == "(" && self.peek(offset + 1) != ")"
    }

    /// A seedless table is a fold with a wildcard accumulator and unit seed.
    fn counted_seed(&mut self, head: &mut LoopHead) -> Result<ParsedExpr, String> {
        if self.in_function_body {
            if !self.has_counted_seed(0) {
                if head.annotation.is_some() {
                    return Err(self.error("an annotated for requires an initial accumulator"));
                }
                return Ok(ParsedExpr::leaf(Expr::Tuple(Vec::new())));
            }
            let BindingPattern::Tuple(fields) = &mut head.element else {
                return Err(self.error("expected (element, accumulator) for a seeded loop"));
            };
            if fields.contains(&BindingPattern::Rest) {
                return Err(self.error("expected both element and accumulator patterns"));
            }
            [head.element, head.accumulator] = std::mem::take(fields)
                .try_into()
                .map_err(|_| self.error("expected (element, accumulator) for a seeded loop"))?;
        }
        self.expect("(")?;
        let seed = self.expr()?;
        self.expect(")")?;
        Ok(seed)
    }

    fn counted_for_contents(&mut self) -> Result<ParsedExpr, String> {
        let mut head = self.loop_head(PatternSite::Binding)?;
        let (iterable, height) = self.for_iterable(Braces::Body)?.into_iterable();
        self.expect("{")?;
        let body = self.with_name_scope(|p| {
            p.bind_loop_names(std::mem::take(&mut head.names));
            // Only tests need lookahead: at the tail of a seedless loop
            // their assertion syntax takes precedence over visible helpers.
            if p.test_function.is_some()
                && p.after_delimited(0, "{", "}")
                    .is_some_and(|end| !p.has_counted_seed(end))
            {
                p.with_name_scope(|p| p.value_scope_contents(ValueScopeKind::StatementBody, None))
            } else {
                p.value_scope()
            }
        })?;
        let seed = self.counted_seed(&mut head)?;
        self.compose(
            height.max(body.height).max(seed.height),
            Expr::For(Box::new(ForLoop {
                element: head.element,
                accumulator: head.accumulator,
                syntax: ForSyntax::Counted(head.annotation),
                iterable,
                body: body.value,
                seed: seed.value,
            })),
        )
    }

    fn in_value_body(&self) -> bool {
        self.dslx_value_grammar() || self.expression_grammar != ExpressionGrammar::Block
    }

    /// Enable value blocks with pure lets without hiding BX port names.
    fn with_value_grammar<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let outer = std::mem::replace(&mut self.expression_grammar, ExpressionGrammar::DslxOperand);
        let result = parse(self);
        self.expression_grammar = outer;
        result
    }

    /// Iterables also admit braced value scopes in BX block bodies. Keep that
    /// grammar through grouping and restore ordinary precedence for
    /// projections.
    fn for_iterable(&mut self, braces: Braces) -> Result<ParsedExpr, String> {
        let start = if self.peek(0) == "(" && !self.starts_array_literal_type() && self.eat("(") {
            let open = self.pos - 1;
            let mut grouped = self.nested(|p| {
                p.parenthesized(
                    |p| p.for_iterable(Braces::Struct),
                    |p, fields| p.aggregate(fields, Expr::Tuple),
                )
            })?;
            grouped.spelling = ExprSpelling::Parenthesized;
            self.expr_tail(open, grouped, 1, braces)?
        } else if self.eat("{") {
            // A braced iterable introduces its own lexical expression scope.
            self.nested(Self::expression_scope)?
        } else if braces == Braces::UnrollIterable {
            // A fold at the start of an unrolled range is an operand, so its
            // postfix or binary operators still belong to that endpoint.
            self.expr_at(1, braces)?
        } else {
            self.full_expr_at(1, braces)?
        };
        self.range_tail(start, braces)
    }

    /// A range binds below logical OR. Parsing its limit above range
    /// precedence leaves a second unparenthesized range operator unconsumed.
    fn range_tail(&mut self, start: ParsedExpr, braces: Braces) -> Result<ParsedExpr, String> {
        let inclusive = self.eat("..=");
        if !inclusive && !self.eat("..") {
            return Ok(start);
        }
        let limit = self.expr_at(
            1,
            if braces == Braces::UnrollIterable {
                Braces::Body
            } else {
                braces
            },
        )?;
        self.compose(
            start.height.max(limit.height),
            Expr::Range {
                start: Box::new(start.value),
                limit: Box::new(limit.value),
                inclusive,
            },
        )
    }

    /// In blocks, `for` is also a legal legacy name. A parenthesized binder
    /// followed by `in` or a type annotation identifies the counted loop.
    fn starts_counted_for(&self) -> bool {
        if self.peek(0) != "for" {
            return false;
        }
        if self.peek(1) != "(" {
            return self.in_function_body && self.identifier_predicate()(self.peek(1));
        }
        if self.dslx_value_grammar() {
            return true;
        }
        let mut depth = 1usize;
        for (i, token) in self.tokens[self.pos + 2..].iter().enumerate() {
            match token.text {
                "(" => depth += 1,
                ")" => {
                    depth -= 1;
                    if depth == 0 {
                        return matches!(self.peek(i + 3), "in" | ":");
                    }
                }
                _ => { /* Only parentheses affect the binder's closing position. */ }
            }
        }
        false
    }

    /// Parse the binders, iterable, iteration body, and initial accumulator of
    /// a DSLX-style unrolled fold.
    fn unroll_for(&mut self) -> Result<ParsedExpr, String> {
        let head = self.loop_head(PatternSite::UnrolledLoop)?;
        let (iterable, height) = self.for_iterable(Braces::UnrollIterable)?.into_iterable();
        let body = self.unrolled_body(head.names)?;
        self.expect("(")?;
        let seed = self.expr()?;
        self.expect(")")?;
        self.compose(
            height.max(body.height).max(seed.height),
            Expr::UnrollFor(Box::new(UnrollFor {
                element: head.element,
                accumulator: head.accumulator,
                annotation: head.annotation,
                iterable,
                body: body.statements,
                body_spans: body.spans,
                result: body.result,
                seed: seed.value,
            })),
        )
    }

    /// The element pattern followed by `in` distinguishes the map from a
    /// value reference or ordinary call to a function named `unroll_map!`.
    fn starts_unroll_map(&self) -> bool {
        self.peek(0) == "unroll_map!"
            && if self.peek(1) == "(" {
                self.delimited_followed_by(2, "(", ")", "in")
            } else {
                is_value_identifier(self.peek(1)) && self.peek(2) == "in"
            }
    }

    /// Parse the iterable outside the element's scope, followed by its body.
    fn unroll_map(&mut self) -> Result<ParsedExpr, String> {
        let mut names = BTreeMap::new();
        let element = self.binding_pattern(
            &mut names,
            self.pattern_identifier_predicate(self.dslx_value_grammar()),
            PatternSite::UnrolledLoop,
        )?;
        self.expect("in")?;
        let (iterable, height) = self.for_iterable(Braces::Body)?.into_iterable();
        let body = self.unrolled_body(names)?;
        self.compose(
            height.max(body.height),
            Expr::UnrollMap(Box::new(UnrollMap {
                element,
                iterable,
                body: body.statements,
                body_spans: body.spans,
                result: body.result,
            })),
        )
    }

    /// Parse lexical declarations in a value scope, or lets and wire drivers
    /// in a structural block iteration.
    fn unrolled_body(&mut self, names: BTreeMap<String, usize>) -> Result<UnrolledBody, String> {
        self.expect("{")?;
        self.with_name_scope(|p| {
            p.bind_loop_names(names);
            let mut statements = Vec::new();
            let mut height = 0;
            let mut spans = None;
            let result = if p.in_value_body() {
                p.expression_scope()?
            } else {
                let mut statement_spans = Vec::new();
                loop {
                    let start = p.tokens[p.pos].start;
                    let parsed = if let Some(parsed) = p.try_parse_block_let()? {
                        parsed
                    } else if p.peek(1) == "=" {
                        p.wire_driver()?
                    } else {
                        break;
                    };
                    p.expect(";")?;
                    height = height.max(parsed.height);
                    statements.push(parsed.statement);
                    statement_spans.push(p.span_since(start));
                }
                let start = p.tokens[p.pos].start;
                let result = p.expr()?;
                // Nested child calls may consume a wire from an outer scope.
                spans = p.needs_body_source.then(|| {
                    Box::new(BodySpans {
                        statements: statement_spans,
                        output: p.span_since(start),
                    })
                });
                p.expect("}")?;
                result
            };
            Ok(UnrolledBody {
                statements,
                spans: UnrollSpans(spans),
                result: result.value,
                height: height.max(result.height),
            })
        })
    }

    /// Parse the remaining arms, inheriting compile-time evaluation through
    /// an else-if chain.
    fn if_tail(
        &mut self,
        condition: ParsedExpr,
        then_value: ParsedExpr,
        kind: ConditionalKind,
        statement: bool,
    ) -> Result<ParsedExpr, String> {
        let else_value = if self.eat("else") {
            if self.eat("if") {
                self.nested(|p| p.if_expr(kind, statement))?
            } else {
                self.expect("{")?;
                self.if_arm(statement)?
            }
        } else if kind == ConditionalKind::Const || self.in_value_body() {
            ParsedExpr::leaf(Expr::Tuple(Vec::new()))
        } else {
            return Err(self.error("expected 'else'"));
        };
        let height = condition
            .height
            .max(then_value.height)
            .max(else_value.height);
        let condition = Box::new(condition.value);
        let then_value = Box::new(then_value.value);
        let else_value = Box::new(else_value.value);
        let expr = match kind {
            ConditionalKind::Const => Expr::ConstIf {
                condition,
                then_value,
                else_value,
            },
            ConditionalKind::Runtime => Expr::If {
                condition,
                then_value,
                else_value,
            },
        };
        self.compose(height, expr)
    }

    /// Check each new node before it can become part of a deeper tree. Thus
    /// both checking and destruction recurse over a bounded path.
    fn compose(&self, child_height: usize, value: Expr) -> Result<ParsedExpr, String> {
        if child_height >= 64 {
            return Err(self.error("expression tree exceeds 64 levels"));
        }
        Ok(ParsedExpr {
            value,
            height: child_height + 1,
            spelling: ExprSpelling::Ordinary,
            name_token: None,
        })
    }

    /// Compute a variadic node's height once from the direct children's
    /// heights.
    fn aggregate(
        &self,
        items: impl IntoIterator<Item = ParsedExpr>,
        make: impl FnOnce(Vec<Expr>) -> Expr,
    ) -> Result<ParsedExpr, String> {
        let mut height = 0;
        let args = items
            .into_iter()
            .map(|item| {
                height = height.max(item.height);
                item.value
            })
            .collect();
        self.compose(height, make(args))
    }

    /// Parse operators according to DSLX precedence, highest for field access.
    fn expr_at(&mut self, min: u8, braces: Braces) -> Result<ParsedExpr, String> {
        self.nested(|parser| {
            let start = parser.pos;
            let left = parser.atom(braces)?;
            parser.expr_tail(start, left, min, braces)
        })
    }

    fn expr_tail(
        &mut self,
        start: usize,
        mut left: ParsedExpr,
        min: u8,
        braces: Braces,
    ) -> Result<ParsedExpr, String> {
        loop {
            if left.spelling == ExprSpelling::AnnotatedLiteral
                && matches!(left.value, Expr::ArrayLiteral { .. })
                && matches!(self.peek(0), "." | "[")
            {
                return Err(self
                    .error("parenthesize a typed array literal before field access or indexing"));
            }
            if self.dslx_value_grammar()
                && left.spelling == ExprSpelling::Ordinary
                && matches!(left.value, Expr::If { .. } | Expr::ConstIf { .. })
                && matches!(self.peek(0), "." | "[")
            {
                return Err(
                    self.error("parenthesize a conditional before field access or indexing")
                );
            }
            if self.eat(".") {
                let id = self.pos;
                left = self.field_or_method(start, left)?;
                left.name_token = self.source_token(id);
            } else if self.peek(0) == "[" {
                left = self.subscript(left)?;
            } else if min <= 10 && self.eat("as") {
                let ty = self.ty()?;
                left = self.compose(
                    left.height,
                    Expr::Cast {
                        value: Box::new(left.value),
                        ty,
                    },
                )?;
            } else {
                // DSLX outlines lex closing angles separately for nested
                // types. Only adjacent angles in an expression form a shift.
                let shift = self.dialect == Dialect::Dslx
                    && self.peek(0) == ">"
                    && self.peek(1) == ">"
                    && self.tokens[self.pos].start + 1 == self.tokens[self.pos + 1].start;
                let spelling = if shift { ">>" } else { self.peek(0) };
                let Some(op) =
                    BinaryOp::from_spelling(spelling).filter(|op| op.precedence() >= min)
                else {
                    return if min == 0 {
                        self.range_tail(left, braces)
                    } else {
                        Ok(left)
                    };
                };
                if op.is_comparison()
                    && left.spelling != ExprSpelling::Parenthesized
                    && matches!(left.value, Expr::Binary { op: prev, .. } if prev.is_comparison())
                {
                    return Err(self.error("comparison operators cannot be chained"));
                }
                self.pos += if shift { 2 } else { 1 };
                let right = self.expr_at(op.precedence() + 1, braces)?;
                left = self.compose(
                    left.height.max(right.height),
                    Expr::Binary {
                        op,
                        left: Box::new(left.value),
                        right: Box::new(right.value),
                    },
                )?;
            }
        }
    }

    /// The separator after the first operand distinguishes indexing, width
    /// slices and static slices. Only a static slice can omit that operand.
    fn subscript(&mut self, left: ParsedExpr) -> Result<ParsedExpr, String> {
        let needs_parens = left.spelling == ExprSpelling::AnnotatedLiteral
            || (left.spelling == ExprSpelling::Ordinary
                && matches!(left.value, Expr::If { .. } | Expr::ConstIf { .. }));
        self.expect("[")?;
        let mut height = left.height;
        let mut operand = |parser: &mut Self| -> Result<Box<Expr>, String> {
            let expr = parser.expr()?;
            height = height.max(expr.height);
            Ok(Box::new(expr.value))
        };
        let start =
            self.with_slice_start(true, |p| (p.peek(0) != ":").then(|| operand(p)).transpose())?;
        let value = Box::new(left.value);
        if needs_parens && matches!(self.peek(0), ":" | "+:") {
            return Err(self.error("parenthesize a typed literal or conditional before slicing"));
        }
        let expr = if self.eat(":") {
            // The outer literal annotation replaces this type before the
            // ordinary declaration-level allowance check can see the slice.
            if self.literal_type_context != LiteralTypeContext::Live && !self.allow_static_slices {
                return Err(self.error_at(
                    self.tokens[self.pos - 1].start,
                    "static slices in discarded literal types require #[allow(static_slices)]; prefer a width slice",
                ));
            }
            let limit = (self.peek(0) != "]").then(|| operand(self)).transpose()?;
            Expr::StaticSlice {
                value,
                start,
                limit,
            }
        } else {
            let start = start.expect("only a leading colon omits the first operand");
            if self.eat("+:") {
                let (width, type_height) = self.width_slice_type()?;
                height = height.max(type_height);
                Expr::WidthSlice {
                    value,
                    start,
                    width,
                }
            } else {
                Expr::Index {
                    value,
                    index: start,
                }
            }
        };
        self.expect("]")?;
        self.compose(height, expr)
    }

    /// Restrict colon disambiguation to expressions that can start a slice.
    fn with_slice_start<T>(&mut self, enabled: bool, parse: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.in_subscript, enabled);
        let result = parse(self);
        self.in_subscript = outer;
        result
    }

    fn atom(&mut self, braces: Braces) -> Result<ParsedExpr, String> {
        let text = self.peek(0);
        if self.eat("[") {
            return self.array_literal(None);
        }
        let fixed_width_qualifier = self.peek(1) == "::" && fixed_width(text).is_some();
        if !fixed_width_qualifier
            && (self.starts_bit_literal()? || self.starts_array_literal_type())
        {
            return self.parse_annotated_literal();
        }
        if self.dslx_value_grammar()
            && text == "_"
            && !(self.peek(1) == "{" && self.visible_literal_type(text, false))
        {
            return Err(self.error("wildcard pattern '_' cannot be used as a reference"));
        }
        if self.eat("(") {
            let mut expr = self.parenthesized(Self::expr, |parser, fields| {
                parser.aggregate(fields, Expr::Tuple)
            })?;
            expr.spelling = ExprSpelling::Parenthesized;
            return Ok(expr);
        }
        if self.eat("if") {
            return self.if_expr(ConditionalKind::Runtime, false);
        }
        if self.starts_const_if() {
            self.pos += 2;
            return self.if_expr(ConditionalKind::Const, false);
        }
        if text == "const" && self.peek(1) == "match" {
            self.pos += 2;
            return self.match_expr(ConditionalKind::Const);
        }
        if text == "match" && (self.dslx_value_grammar() || self.block_match_ahead()) {
            self.pos += 1;
            return self.match_expr(ConditionalKind::Runtime);
        }
        if self.eat("unroll_for!") {
            return self.unroll_for();
        }
        if self.starts_unroll_map() {
            self.pos += 1;
            return stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || self.unroll_map());
        }
        if self.starts_counted_for() {
            self.pos += 1;
            return self.counted_for();
        }
        let angle_offset = if self.peek(1) == "::" { 2 } else { 1 };
        // An empty list supplies no type. Keep it on the ordinary call path,
        // including for names shared with typed intrinsics.
        if self.peek(angle_offset) == "<" && self.peek(angle_offset + 1) != ">" {
            let angle = self.pos + angle_offset;
            if text == "zero!" && !self.zero_parametric_call(angle) {
                let site = self.call_site(self.pos);
                self.pos = angle + 1;
                let ty = self.annotation()?;
                self.expect(">")?;
                self.expect("(")?;
                self.expect(")")?;
                let mut expr = ParsedExpr::leaf(Expr::Zero { site, ty: ty.value });
                expr.name_token = ty.name_token;
                return Ok(expr);
            }
            if self.type_builtin_at(self.pos) {
                return self.type_builtin_call(angle);
            }
        }
        if self.eat("true") || self.eat("false") {
            return Ok(ParsedExpr::leaf(Expr::Bool(text == "true")));
        }
        if let Some(op) = UnaryOp::from_spelling(text) {
            self.pos += 1;
            let value = self.unary_operand(braces)?;
            return self.compose(
                value.height,
                Expr::Unary {
                    op,
                    value: Box::new(value.value),
                },
            );
        }
        if number_token(text) || self.tokens[self.pos].character.is_some() {
            return self.literal(None);
        }
        if text.starts_with('"') {
            let bytes = decode_byte_string(text)
                .map_err(|error| self.error_at(self.tokens[self.pos].start, &error))?;
            if bytes.is_empty() {
                return Err(self.error_at(
                    self.tokens[self.pos].start,
                    "zero-length DSLX strings are not supported",
                ));
            }
            self.pos += 1;
            return Ok(ParsedExpr::leaf(Expr::ByteString(bytes)));
        }
        if let Some(separator) = self.bit_method_separator(0, BitMethodUse::Call) {
            let start = self.pos;
            let owner = self.bit_method_owner(separator)?;
            self.expect("::")?;
            self.expect("from_bits")?;
            self.record_selector(self.pos - 1, start, owner.name_token, true);
            self.pos += self.empty_parametric_len(0);
            let mut call = self.type_builtin_arguments(
                "from_bits".to_owned(),
                vec![owner.value],
                owner.depth,
            )?;
            call.name_token = owner.name_token;
            return Ok(call);
        }
        let name = if fixed_width_qualifier {
            self.pos += 2;
            let member = self.take_identifier(is_use_identifier)?;
            self.record_qualified();
            format!("{text}::{member}")
        } else {
            self.name_or_qualified_member()?
        };
        let name_token = self.pos - 1;
        let mut atom = self.named_atom(name, braces)?;
        // Parentheses preserve this link, but operators constructing a new
        // expression do not. An enum value may have one more path component.
        if self.locations.is_some() {
            atom.name_token = match &atom.value {
                Expr::Name(_) => self.source_token(self.pos - 1),
                Expr::Call { .. } | Expr::ParametricCall { .. } => self.source_token(name_token),
                expr if expr.struct_literal().is_some() => self.source_token(name_token),
                _ => None,
            };
        }
        Ok(atom)
    }

    /// Parse the arguments or initializer following a value or constructor
    /// name.
    fn named_atom(&mut self, name: String, braces: Braces) -> Result<ParsedExpr, String> {
        let name_token = self.pos - 1;
        let turbofish = self.eat_turbofish();
        let type_struct = self.type_structs.contains_key(&name) && !self.has_local_binding(&name);
        if self.ordinary_call_ahead()
            || (!turbofish || !type_struct)
                && self.parametric_arguments_end(self.pos, &["("]).is_some()
        {
            let site = self.call_site(name_token);
            let mut height = 0;
            let parametrics = self.parametric_arguments(&name, &mut height)?;
            if !parametrics.is_empty() {
                return self.parametric_call(site, name, parametrics, height);
            }
            self.expect("(")?;
            if matches!(name.as_str(), "fold" | "rfold") && !self.fold_shadowed(&name) {
                return self.fold_call(name == "rfold");
            }
            if name == "map" && self.peek(0) != ")" {
                let lambda = self.has_lambda_argument();
                if lambda || self.dslx_value_grammar() {
                    let syntax = if self.map_shadowed() {
                        MapOperandSyntax::OrdinaryArguments
                    } else {
                        MapOperandSyntax::SpecializeRange
                    };
                    return self.map_call(site, name, lambda, syntax);
                }
                if !self.map_shadowed() {
                    if self.forward_map_import {
                        return self.map_before_use(site, name);
                    }
                    return self.map_call(site, name, false, MapOperandSyntax::SpecializeRange);
                }
            }
            return self
                .ordinary_call(name, /* assertion_label= */ false)?
                .into_expr(self, site);
        }
        let struct_args = if turbofish && type_struct {
            let args = self.struct_arguments(&name)?;
            if self.peek(0) != "{" {
                return Err(self.error("expected '{' after struct type arguments"));
            }
            Some(args)
        } else if turbofish {
            let arguments = self.parsed_angle_arguments()?;
            if self.peek(0) != "{" {
                return Err(self.error("expected '(' or '{' after explicit value arguments"));
            }
            Some(self.classify_struct_arguments(arguments)?)
        } else if self.struct_arguments_end(self.pos).is_some_and(|end| {
            (self.tokens[end].text == ">" || type_struct && self.tokens[end].text == ">>")
                && self.tokens[end + 1].text == "{"
        }) {
            Some(self.struct_arguments(&name)?)
        } else {
            None
        };
        if self.peek(0) == "{" && self.struct_braces(braces) {
            if name == "self" && self.literal_type_head("self") {
                return Err(self.error("the keyword 'self' cannot introduce a struct literal"));
            }
            self.pos += 1;
            let mut height = match &struct_args {
                Some(
                    StructArguments::Computed { height, .. }
                    | StructArguments::Types { height, .. }
                    | StructArguments::Mixed { height, .. },
                ) => *height,
                _ => 0,
            };
            let StructMembers { fields, base } = self.struct_members(&mut height, name_token)?;
            let value = match struct_args {
                Some(StructArguments::Concrete(args)) => Expr::AppliedStruct {
                    name,
                    args,
                    fields,
                    base,
                },
                Some(StructArguments::Computed { args, .. }) => Expr::ParametricStruct {
                    name,
                    args,
                    fields,
                    base,
                },
                Some(StructArguments::Types { args, .. }) => Expr::TypeAppliedStruct {
                    name,
                    args,
                    fields,
                    base,
                },
                Some(StructArguments::Mixed { args, .. }) => Expr::MixedAppliedStruct {
                    name,
                    args,
                    fields,
                    base,
                },
                None => Expr::Struct { name, fields, base },
            };
            return self.compose(height, value);
        }
        if struct_args.is_some() {
            return Err(self.error("parenthesize the struct literal in this expression"));
        }
        Ok(ParsedExpr::leaf(self.named_value(name)?))
    }

    /// A range following a bare conditional belongs inside its unary operand
    /// in DSLX. Other binary tails retain BX's existing unary precedence.
    fn unary_conditional_has_range_tail(&self, braces: Braces) -> bool {
        if matches!(self.peek(0), ".." | "..=") {
            return true;
        }
        if BinaryOp::from_spelling(self.peek(0)).is_none() && self.peek(0) != "as" {
            return false;
        }
        let mut depth = 0;
        for (_, token) in self.expression_lookahead(self.pos) {
            match token.text {
                ".." | "..=" if depth == 0 => return true,
                ";" | "," | ")" | "]" | "}" | "=>" if depth == 0 => return false,
                "{" if depth == 0 && braces != Braces::Struct => return false,
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                _ => { /* Ordinary operands and operators can precede the range. */ }
            }
        }
        false
    }

    /// DSLX parses a bare conditional under a unary operator as a full
    /// expression. An immediate field or index instead ends that expression
    /// and attaches to the conditional before applying the unary operator.
    fn unary_operand(&mut self, braces: Braces) -> Result<ParsedExpr, String> {
        let start = self.pos;
        let kind = if self.starts_const_if() {
            self.pos += 2;
            ConditionalKind::Const
        } else if (self.dslx_value_grammar()
            || self.expression_grammar == ExpressionGrammar::DslxOperand)
            && self.eat("if")
        {
            ConditionalKind::Runtime
        } else {
            return self.expr_at(11, braces);
        };
        self.nested(|p| {
            let mut conditional = p.if_expr(kind, false)?;
            if kind == ConditionalKind::Runtime && !p.unary_conditional_has_range_tail(braces) {
                return p.expr_tail(start, conditional, 11, braces);
            }
            if matches!(p.peek(0), "." | "[") {
                conditional.spelling = ExprSpelling::ConditionalUnaryOperand;
                p.expr_tail(start, conditional, 11, braces)
            } else {
                p.expr_tail(start, conditional, 0, braces)
            }
        })
    }

    /// Parse fields and an optional DSLX-style splat before the closing brace.
    fn struct_members(&mut self, height: &mut usize, name: usize) -> Result<StructMembers, String> {
        let mut fields = Vec::new();
        while !self.eat("}") {
            if self.eat("..") {
                let position = self.position_at(self.tokens[self.pos - 1].start);
                let base = self.expr()?;
                *height = (*height).max(base.height);
                self.expect("}")?;
                return Ok(StructMembers {
                    fields,
                    base: Some(Box::new(StructSplat {
                        value: base.value,
                        position: Some(position),
                    })),
                });
            }
            let field = self.take_identifier(is_dslx_member_name)?;
            let value = if self.eat(":") {
                self.record_field_label(self.pos - 2, self.source_token(name));
                self.expr()?
            } else {
                if self.in_discarded_function_dimension() {
                    self.check_discarded_name(&field, self.tokens[self.pos - 1].start, false)?;
                }
                ParsedExpr::leaf(Expr::Name(field.clone()))
            };
            *height = (*height).max(value.height);
            fields.push((field, value.value));
            if self.eat("}") {
                break;
            }
            self.expect(",")?;
        }
        Ok(StructMembers { fields, base: None })
    }

    /// Parse the ordinary call syntax after its opening parenthesis.
    ///
    /// Assertions use this same call parser. The second operand of a standalone
    /// assert! is a literal diagnostic label rather than a DSLX value; retain
    /// argument locations for subsequent assertion-specific validation.
    fn ordinary_call(&mut self, name: String, assertion_label: bool) -> Result<ParsedCall, String> {
        let mut arg_index = 0;
        let args = self.list(")", |p| {
            arg_index += 1;
            if assertion_label && arg_index == 2 {
                return p.grouped_operand(|p| {
                    let token = p.tokens[p.pos];
                    if !token.text.starts_with('"') {
                        return Err(p.error("expected a string literal for the assertion label"));
                    }
                    let bytes = decode_byte_string(token.text).map_err(|e| p.error(&e))?;
                    p.pos += 1;
                    Ok(ParsedArgument {
                        expr: ParsedExpr::leaf(Expr::ByteString(bytes)),
                        span: p.span_since(token.start),
                    })
                });
            }
            let start = p.tokens[p.pos].start;
            Ok(ParsedArgument {
                expr: p.expr()?,
                span: p.span_since(start),
            })
        })?;
        Ok(ParsedCall { name, args })
    }

    /// Parse the runtime arguments of a call with explicit value arguments.
    fn parametric_call(
        &mut self,
        site: CallSite,
        name: String,
        parametrics: Vec<Expr>,
        mut height: usize,
    ) -> Result<ParsedExpr, String> {
        self.expect("(")?;
        let args = self.list(")", |p| {
            let arg = p.expr()?;
            height = height.max(arg.height);
            Ok(arg.value)
        })?;
        self.compose(
            height,
            Expr::ParametricCall {
                site,
                name,
                parametrics,
                args,
            },
        )
    }

    /// A lexical binding or callable template can shadow a typed builtin.
    fn type_builtin_at(&self, name: usize) -> bool {
        let token = self.tokens[name];
        matches!(
            token.text,
            "all_ones!"
                | "bit_count"
                | "element_count"
                | "decode"
                | "widening_cast"
                | "checked_cast"
        ) && self.visible_name(token.text).is_none()
            && self
                .visible_template(token.text)
                .and_then(|binding| binding.direct)
                .is_none()
    }

    /// Parse the type list and value arguments of a typed builtin.
    fn type_builtin_call(&mut self, angle: usize) -> Result<ParsedExpr, String> {
        let name = self.peek(0).to_owned();
        self.pos = angle + 1;
        let mut height = 0;
        let types = self.list(">", |parser| {
            let ty = parser.parsed_ty(true)?;
            height = height.max(ty.depth);
            Ok(ty.value)
        })?;
        self.type_builtin_arguments(name, types, height)
    }

    /// Parse value arguments after the explicit types or associated type.
    fn type_builtin_arguments(
        &mut self,
        name: String,
        types: Vec<Type>,
        mut height: usize,
    ) -> Result<ParsedExpr, String> {
        self.expect("(")?;
        let args = self.list(")", |parser| {
            let arg = parser.expr()?;
            height = height.max(arg.height);
            Ok(arg.value)
        })?;
        self.compose(height, Expr::TypeBuiltin { name, types, args })
    }

    /// Omitted and empty lists both supply zero explicit arguments.
    fn parametric_arguments(
        &mut self,
        name: &str,
        height: &mut usize,
    ) -> Result<Vec<Expr>, String> {
        if !self.eat("<") || self.eat(">") {
            return Ok(Vec::new());
        }
        let (head, member) = name
            .split_once("::")
            .map_or((name, None), |(h, m)| (h, Some(m)));
        // Without a signature, preserve type arguments for the checker.
        let accepts_types = self.call_grammar(head, member) != Some(CallArgumentGrammar::Values);
        self.list(">", |p| {
            let actual = p.call_parametric_argument(accepts_types)?;
            *height = (*height).max(actual.height);
            Ok(actual.value)
        })
    }

    /// An angle-bracket actual can be a type, a typed literal, or a value.
    /// Leave names of unknown import members for the checker to resolve.
    fn call_parametric_argument(&mut self, accepts_types: bool) -> Result<ParsedExpr, String> {
        let head = self.peek(0);
        if (fixed_width(head).is_some() || head == "bool") && self.peek(1) == "::" {
            self.pos += 2;
            let member = self.take_identifier(is_use_identifier)?;
            self.record_qualified();
            return Ok(ParsedExpr::leaf(Expr::Name(format!("{head}::{member}"))));
        }
        let end = if self.peek(1) == "::" && self.peek(2) != "<" {
            3
        } else {
            1
        };
        let type_syntax = head == "("
            || self.starts_bit_literal()?
            || (is_value_identifier(head)
                && (matches!(self.peek(end), "[" | "<")
                    || (self.peek(end) == "::" && self.peek(end + 1) == "<")));
        if type_syntax {
            return self.nested(|p| {
                let ty = p.parsed_ty(p.dslx_value_grammar())?;
                if p.eat(":") {
                    return p.annotated_literal(ty);
                }
                if !accepts_types {
                    return Err(p.error("expected a value parametric argument"));
                }
                p.compose(ty.depth, Expr::TypeArgument(ty.value))
            });
        }
        let start = self.tokens[self.pos].start;
        let actual = self.parametric_argument()?;
        if accepts_types && let Expr::Name(name) = &actual.value {
            let root = name
                .split_once("::")
                .map_or(name.as_str(), |(root, _)| root);
            let local_type = matches!(
                self.visible_name(name.as_str()),
                Some(NameKind::TypeParameter | NameKind::LocalType | NameKind::ModuleType)
            );
            let module_type = (!self.is_visible_value(root)
                || self.visible_template(root).is_some())
                && self
                    .qualified_heads
                    .get(name)
                    .is_some_and(|entry| entry.is_type);
            if local_type || module_type {
                if head == "{" {
                    return Err(self.error_at(
                        start,
                        "expected a value inside a braced parametric argument",
                    ));
                }
                return Ok(ParsedExpr::leaf(Expr::TypeArgument(Type::Named(
                    name.clone(),
                ))));
            }
            if head == "{" {
                // Even an unresolved import or forward declaration must be
                // consumed as a value or callback when braces enclose its name.
                return self.compose(actual.height, actual.value.in_parametric_braces());
            }
        }
        Ok(actual)
    }

    /// DSLX accepts bare names, numbers and typed literals. Braces enclose
    /// other value expressions so their operators cannot consume the closing
    /// angle.
    fn parametric_argument(&mut self) -> Result<ParsedExpr, String> {
        if self.eat("{") {
            // A scoped expression in an explicit DSLX actual is parenthesized,
            // as in f<{({ let k = u32:1; k })}>(x).
            if self.peek(0) == "{" {
                return Err(self.error("parenthesize a scoped parametric argument"));
            }
            let expr = self.with_value_grammar(Self::expr)?;
            self.expect("}")?;
            return Ok(expr);
        }
        let text = self.peek(0);
        if self.eat("true") || self.eat("false") {
            return Ok(ParsedExpr::leaf(Expr::Bool(text == "true")));
        }
        if number_token(text) {
            return self.literal(None);
        }
        if self.starts_bit_literal()? || self.starts_array_literal_type() {
            return self.nested(Self::parse_annotated_literal);
        }
        let name = self.name_or_qualified_member()?;
        Ok(ParsedExpr::leaf(self.named_value(name)?))
    }

    /// A use without an import outline can refer to a template of either kind.
    fn call_grammar(&self, head: &str, member: Option<&str>) -> Option<CallArgumentGrammar> {
        let binding = self.visible_template(head)?;
        match member {
            None => binding.direct.map(|(_, grammar)| grammar),
            Some(member) => binding
                .members
                .as_ref()
                .map_or(Some(CallArgumentGrammar::Mixed), |known| {
                    known.get(member).copied()
                }),
        }
    }

    /// Find the closing angle of a call or map callback reference, skipping
    /// braced expressions, dependent dimensions and parenthesized typed
    /// literals.
    fn parametric_arguments_end(&self, angle: usize, following: &[&str]) -> Option<usize> {
        if self.tokens[angle].text != "<" || angle == 0 {
            return None;
        }
        if self.turbofish_at(angle) {
            let end = self.type_arguments_end(angle)?;
            return following
                .contains(&self.tokens[end + 1].text)
                .then_some(end);
        }
        // In `pair(x < y, z > (w))` a comma can separate two comparisons.
        // At the start of a standalone expression it can only belong to the
        // parametric list, even if a nearer value shadows the function name.
        let name = self.tokens[angle - 1].text;
        let head = if angle >= 3 && self.tokens[angle - 2].text == "::" {
            angle - 3
        } else {
            angle - 1
        };
        let standalone = head
            .checked_sub(1)
            .is_some_and(|i| matches!(self.tokens[i].text, "{" | ";" | "="));
        let grammar =
            self.call_grammar(self.tokens[head].text, (head != angle - 1).then_some(name));
        // In a tuple, a lexical value after a type-only template name can
        // still be the right operand of '<', followed by a second comparison.
        let template_comma = grammar.is_some()
            && !(grammar == Some(CallArgumentGrammar::Types)
                && self.is_visible_value(self.tokens[angle + 1].text)
                && self.visible_template(self.tokens[angle + 1].text).is_none()
                && self.tokens[angle + 2].text == ",");
        let end = self.actual_arguments_end(
            angle,
            standalone || template_comma,
            false,
            // A value-only template can still take an annotated array literal
            // whose element type is a tuple or another parametric type.
            grammar.is_some(),
        )?;
        following
            .contains(&self.tokens[end + 1].text)
            .then_some(end)
    }

    /// Find the first top-level closing angle without scanning into the
    /// enclosing expression.
    fn actual_arguments_end(
        &self,
        angle: usize,
        allow_comma: bool,
        allow_combined_close: bool,
        allow_types: bool,
    ) -> Option<usize> {
        let mut depth = 0usize;
        let mut angles = 1usize;
        for index in angle + 1..self.tokens.len() {
            let token = &self.tokens[index];
            let previous = self.tokens[index - 1].text;
            match token.text {
                "" => return None,
                "<" if depth == 0
                    && allow_types
                    && (is_value_identifier(previous) || previous == "::") =>
                {
                    angles += 1
                }
                ">" | ">>" | ">=" if depth == 0 => {
                    let closes = if token.text == ">>" { 2 } else { 1 };
                    if closes > angles || token.text == ">=" {
                        return allow_combined_close.then_some(index);
                    }
                    angles -= closes;
                    if angles == 0 {
                        return Some(index);
                    }
                }
                "{" if depth != 0 || matches!(previous, "<" | ",") => depth += 1,
                "(" if depth != 0
                    || previous == ":"
                    || allow_types && matches!(previous, "<" | ",") =>
                {
                    depth += 1
                }
                "[" => depth += 1,
                ")" | "]" | "}" if depth != 0 => depth -= 1,
                _ if depth != 0 => { /* A delimited expression can contain any value operator. */ }
                "," if allow_comma => { /* The template owns this separator. */ }
                text if is_dslx_member_name(text)
                    || number_token(text)
                    || token.character.is_some()
                    || matches!(text, ":" | "::") =>
                { /* Part of an unbraced name or literal. */ }
                _ => return None,
            }
        }
        None
    }

    /// Recognize struct argument lists in expressions without consuming the
    /// comma in a pair of comparisons such as `(x < 1, 2 > y)`.
    fn struct_arguments_end(&self, angle: usize) -> Option<usize> {
        if self.tokens[angle].text != "<" {
            return None;
        }
        let type_struct = self.type_struct_before(angle);
        let end = if type_struct {
            self.type_arguments_end(angle)?
        } else {
            self.actual_arguments_end(angle, true, true, false)?
        };
        let close = self.tokens[end].text;
        let next = self.tokens[end + 1].text;
        if next == "::" && matches!(self.tokens[end + 2].text, "to_bits" | "from_bits") {
            // Commas inside the receiver type belong to the specialization,
            // even in a tuple or another call's argument list.
            return Some(end);
        }
        if next == "[" && self.dimensions_before_colon(end + 1) {
            // An annotated array can start with a struct application whose
            // arguments have their own commas, e.g. Pair<A, B>[2]:[p, ...].
            return Some(end);
        }
        let (before_name, bare_name) = match &self.tokens[..angle] {
            [before @ .., _, separator, _] if separator.text == "::" => (before, None),
            [before @ .., name] => (before, Some(name.text)),
            [] => return None,
        };
        if (close == ">" || type_struct && close == ">>") && next == "{" {
            // Imports have template placeholders even when they could name a
            // type. A known bare value cannot start a symbolic constructor.
            let known_value = bare_name.is_some_and(|name| {
                self.is_visible_value(name) && self.visible_template(name).is_none()
            });
            if !known_value
                || self.tokens[angle + 1..end].iter().all(|token| {
                    number_token(token.text) || matches!(token.text, "u32" | ":" | ",")
                })
            {
                return Some(end);
            }
        }
        // Types directly inside zero! or following 'as' can have commas at
        // expression nesting depth zero. Tuples and arrays delimit their own
        // contents in expression_lookahead.
        match before_name {
            [.., zero, Token { text: "::", .. }, open] | [.., zero, open]
                if zero.text == "zero!" && open.text == "<" =>
            {
                Some(end)
            }
            [.., cast]
                if cast.text == "as"
                    && !bare_name.is_some_and(|name| self.has_type_parameter_syntax(name))
                    && (matches!(
                        next,
                        "." | "[" | "as" | "," | ")" | "]" | "}" | ";" | "{" | ".." | "..="
                    ) || BinaryOp::from_spelling(next).is_some()) =>
            {
                Some(end)
            }
            _ => None,
        }
    }

    /// Whether this angle follows a known type-parametric struct name.
    fn type_struct_before(&self, angle: usize) -> bool {
        let end = angle - usize::from(self.turbofish_at(angle));
        let visible_type =
            |name: &str| !self.is_visible_value(name) || self.visible_template(name).is_some();
        match &self.tokens[..end] {
            [.., head, separator, member] if separator.text == "::" => {
                visible_type(head.text)
                    && self
                        .type_structs
                        .contains_key(&format!("{}::{}", head.text, member.text))
            }
            [.., name] => visible_type(name.text) && self.type_structs.contains_key(name.text),
            [] => false,
        }
    }

    /// Skip callback and struct argument lists while looking for expression
    /// delimiters. Offsets still refer to the enclosing token stream.
    fn expression_lookahead(&self, start: usize) -> impl Iterator<Item = (usize, &Token<'s>)> {
        let mut index = start;
        std::iter::from_fn(move || {
            let token = self.tokens.get(index)?;
            let offset = index - start;
            index = self
                .type_builtin_arguments_end(index)
                .or_else(|| {
                    self.turbofish_at(index)
                        .then(|| self.actual_arguments_end(index, true, true, true))
                        .flatten()
                })
                .or_else(|| self.parametric_arguments_end(index, &["("]))
                .or_else(|| self.struct_arguments_end(index))
                .unwrap_or(index)
                + 1;
            Some((offset, token))
        })
    }

    /// Skip a typed builtin's annotation list when looking for outer commas.
    fn type_builtin_arguments_end(&self, angle: usize) -> Option<usize> {
        let name = angle.checked_sub(if self.turbofish_at(angle) { 2 } else { 1 })?;
        if self.tokens[angle].text != "<"
            || !self.type_builtin_at(name)
            || (name > 0 && self.tokens[name - 1].text == "::")
        {
            return None;
        }
        let end = self.type_arguments_end(angle)?;
        (self.tokens[end + 1].text == "(").then_some(end)
    }

    /// Find the closing angle of a type argument list, including nested types.
    fn type_arguments_end(&self, angle: usize) -> Option<usize> {
        let mut angles = 1usize;
        let mut groups = 0usize;
        for (index, token) in self.tokens.iter().enumerate().skip(angle + 1) {
            match token.text {
                "(" | "[" | "{" => groups += 1,
                ")" | "]" | "}" => groups = groups.checked_sub(1)?,
                "<" if groups == 0 => angles += 1,
                close @ (">" | ">>") if groups == 0 => {
                    angles = angles.checked_sub(if close == ">>" { 2 } else { 1 })?;
                    if angles == 0 {
                        return Some(index);
                    }
                }
                "" | ";" if groups == 0 => break,
                _ => { /* Other tokens do not delimit the type argument list. */ }
            }
        }
        None
    }

    /// Distinguish the typed zero intrinsic from a visible callback template
    /// with the same name. Without import hints, preserve the intrinsic for a
    /// single type argument and no value arguments.
    fn zero_parametric_call(&self, angle: usize) -> bool {
        if self.has_local_binding("zero!") {
            return true;
        }
        let Some(binding) = self.visible_template("zero!") else {
            return false;
        };
        if binding.direct.is_none() {
            return false;
        }
        if binding.members.is_some() {
            return true;
        }
        self.parametric_arguments_end(angle, &["("])
            .is_some_and(|end| {
                let mut depth = 0usize;
                self.tokens[end + 2].text != ")"
                    || matches!(self.tokens[angle + 1].text, "{" | "true" | "false")
                    || number_token(self.tokens[angle + 1].text)
                    || self.tokens[angle + 1..end].iter().any(|t| {
                        match t.text {
                            "[" | "(" => depth += 1,
                            "]" | ")" => depth = depth.saturating_sub(1),
                            "," | ":" if depth == 0 => return true,
                            _ => { /* A single type can have expressions inside its dimensions. */ }
                        }
                        false
                    })
            })
    }

    /// An imported callable keeps ordinary block argument syntax. An enum
    /// imported later leaves the builtin's pure operand and range syntax
    /// available. Try each interpretation once for the whole call, including
    /// nested calls in its arguments, then let the checker resolve the use.
    fn map_before_use(&mut self, site: CallSite, target: String) -> Result<ParsedExpr, String> {
        let start = self.pos;
        // A type argument can consume the first character of >> or >= in
        // place. Save just those tokens inside this argument list so both
        // interpretations see the same input.
        let mut split_candidates = Vec::new();
        let mut depth = 0;
        for (index, &token) in self.tokens.iter().enumerate().skip(start) {
            match token.text {
                "(" => depth += 1,
                ")" if depth == 0 => break,
                ")" => depth -= 1,
                ">>" | ">=" => split_candidates.push((index, token)),
                _ => { /* Other tokens are immutable during parsing. */ }
            }
        }
        let position_start = self.position_cursor;
        let ordinary = self.with_name_scope(|p| {
            p.bind_local_value("map");
            p.list(")", Self::expr)
        });
        let ordinary_end = self.pos;
        let ordinary_position = self.position_cursor;
        for &(index, token) in &split_candidates {
            self.tokens[index] = token;
        }
        self.pos = start;
        self.position_cursor = position_start;
        self.forward_map_import = false;
        let syntax = if ordinary.is_err() {
            MapOperandSyntax::BuiltinOnly
        } else {
            MapOperandSyntax::OrdinaryArguments
        };
        let builtin = self.map_call(site, target.clone(), false, syntax);
        self.forward_map_import = true;
        match ordinary {
            Ok(args) => {
                self.pos = ordinary_end;
                self.position_cursor = ordinary_position;
                for (index, token) in split_candidates {
                    self.tokens[index] = token;
                }
                let height = args.iter().map(|arg| arg.height).max().unwrap_or(0);
                let args: Vec<_> = args.into_iter().map(|arg| arg.value).collect();
                let (builtin_args, builtin_height) = match builtin {
                    Ok(ParsedExpr {
                        value: Expr::Call { args: pure, .. },
                        height,
                        ..
                    }) => {
                        if pure == args {
                            return self.compose(
                                height - 1,
                                Expr::Call {
                                    site,
                                    name: target,
                                    args,
                                },
                            );
                        }
                        (Some(pure), height - 1)
                    }
                    Ok(
                        mapped @ ParsedExpr {
                            value: Expr::Map(_),
                            ..
                        },
                    ) => {
                        // An imported type or an out-of-scope native function
                        // leaves the builtin visible. A visible function
                        // receives ordinary values, including enum members.
                        return if !self.forward_callables && self.native_map_import
                            || self
                                .qualified_heads
                                .get("map")
                                .is_some_and(|head| head.is_type)
                        {
                            Ok(mapped)
                        } else {
                            self.compose(
                                height,
                                Expr::Call {
                                    site,
                                    name: target,
                                    args,
                                },
                            )
                        };
                    }
                    // A specialized callback cannot be passed as an ordinary
                    // value argument.
                    Ok(_) => return Err(self.error("expected ordinary map arguments")),
                    Err(_) => (None, 0),
                };
                self.compose(
                    height.max(builtin_height),
                    Expr::MapBeforeUse {
                        site,
                        name: target,
                        args,
                        builtin_args,
                    },
                )
            }
            Err(_) => builtin,
        }
    }

    /// Preserve direct range bounds and accept inline or specialized callbacks
    /// when the call resolves to the builtin.
    fn map_call(
        &mut self,
        site: CallSite,
        target: String,
        lambda: bool,
        syntax: MapOperandSyntax,
    ) -> Result<ParsedExpr, String> {
        let iterable = self.with_value_grammar(|p| p.for_iterable(Braces::Struct))?;
        let callback = self.map_callback_syntax();
        if !lambda
            && syntax != MapOperandSyntax::BuiltinOnly
            && matches!(callback, MapCallbackSyntax::Ordinary)
        {
            let rest = if self.eat(")") {
                Vec::new()
            } else {
                self.expect(",")?;
                self.list(")", Self::expr)?
            };
            if syntax == MapOperandSyntax::SpecializeRange
                && matches!(iterable.value, Expr::Range { .. })
                && let [
                    ParsedExpr {
                        value: Expr::Name(callback),
                        ..
                    },
                ] = rest.as_slice()
            {
                return self.named_map(site, target, iterable, callback.clone());
            }
            let mut args = vec![iterable];
            args.extend(rest);
            return self.aggregate(args, |args| Expr::Call {
                site,
                name: target,
                args,
            });
        }
        self.expect(",")?;
        let mapped = if let MapCallbackSyntax::BitMethod { separator } = callback {
            self.grouped_operand(|p| p.map_bit_method(target, iterable, separator))?
        } else if matches!(callback, MapCallbackSyntax::SpecializedFunction) {
            self.grouped_operand(|p| p.specialized_named_map(site, target, iterable))?
        } else if !lambda {
            let offset = self.tokens[self.pos].start;
            let callback = self.expr()?;
            let Expr::Name(callback) = callback.value else {
                return Err(self.error_at(offset, "expected a named map function"));
            };
            self.named_map(site, target, iterable, callback)?
        } else {
            self.callback_operand("map", |p| p.map_lambda(iterable))?
        };
        self.eat(",");
        self.expect(")")?;
        Ok(mapped)
    }

    /// Build a map whose iterable syntax requires builtin resolution and
    /// whose callback names a function without explicit parametrics.
    fn named_map(
        &self,
        site: CallSite,
        target: String,
        iterable: ParsedExpr,
        callback: String,
    ) -> Result<ParsedExpr, String> {
        let (iterable, height) = iterable.into_iterable();
        self.compose(
            height,
            Expr::NamedMap {
                site,
                target,
                iterable: Box::new(iterable),
                callback,
                parametrics: Vec::new(),
            },
        )
    }

    /// Parse lookahead for grouped or bare named callbacks. A two-component
    /// path can name either a module function or a derived method.
    fn map_callback_syntax(&self) -> MapCallbackSyntax {
        if self.peek(0) != "," {
            return MapCallbackSyntax::Ordinary;
        }
        let mut offset = 1;
        while self.peek(offset) == "(" {
            offset += 1;
        }
        if !is_value_identifier(self.peek(offset)) {
            return MapCallbackSyntax::Ordinary;
        }
        // A user function can receive an enum member spelled Type::to_bits.
        if !self.map_shadowed()
            && let Some(separator) = self.bit_method_separator(offset, BitMethodUse::MapCallback)
        {
            return MapCallbackSyntax::BitMethod { separator };
        }
        let offset = self.qualified_tail_offset(offset);
        if self.peek(offset) == "<"
            && self
                .parametric_arguments_end(self.pos + offset, &[",", ")"])
                .is_some()
        {
            return MapCallbackSyntax::SpecializedFunction;
        }
        MapCallbackSyntax::Ordinary
    }

    /// Skip an optional module qualifier and the separator in `Name::<...>`.
    fn qualified_tail_offset(&self, start: usize) -> usize {
        let mut offset = start + 1;
        if self.peek(offset) == "::" && self.peek(offset + 1) != "<" {
            offset += 2;
        }
        if self.peek(offset) == "::" && self.peek(offset + 1) == "<" {
            offset += 1;
        }
        offset
    }

    /// Locate the final path separator in a derived call or callback.
    /// A bare head must resolve to a type, whereas an explicit specialization
    /// or a module-qualified type is already unambiguous.
    fn bit_method_separator(&self, start: usize, usage: BitMethodUse) -> Option<usize> {
        let method_at = |offset| {
            if self.peek(offset) != "::" {
                return false;
            }
            let method = self.peek(offset + 1);
            let tail = offset + 2;
            let next = self.peek(tail + self.empty_parametric_len(tail));
            match usage {
                BitMethodUse::Call => method == "from_bits" && next == "(",
                BitMethodUse::MapCallback => {
                    matches!(method, "to_bits" | "from_bits") && matches!(next, "," | ")")
                }
            }
        };
        let offset = start + 1;
        if method_at(offset) {
            let head = self.peek(start);
            // A local type owns its conversions. A local value cannot
            // borrow conversion syntax from a hidden module declaration.
            match self.visible_name(head) {
                Some(NameKind::LocalType | NameKind::TypeParameter) => {
                    return Some(self.pos + offset);
                }
                Some(NameKind::LocalValue { .. } | NameKind::LoopAnnotationValue) => return None,
                _ => {} // Consult the module only after a local miss.
            }
            let method = self.peek(offset + 1);
            let bindings = self.qualified_heads.get(head).copied().unwrap_or_default();
            let has_extern = if method == "to_bits" {
                bindings.extern_methods.to_bits
            } else {
                bindings.extern_methods.from_bits
            };
            let visible_extern = has_extern
                && (self.forward_callables
                    || self
                        .visible_names
                        .contains_key(&format!("{head}::{method}")));
            return (!visible_extern && bindings.is_type).then_some(self.pos + offset);
        }
        let mut offset = self.qualified_tail_offset(start);
        if self.peek(offset) == "<" {
            offset = self.struct_arguments_end(self.pos + offset)? + 1 - self.pos;
        }
        method_at(offset).then_some(self.pos + offset)
    }

    /// A simple head must leave the method's separator unconsumed.
    fn bit_method_owner(&mut self, separator: usize) -> Result<ParsedType, String> {
        if self.pos + 1 == separator {
            let name = self.path_head()?;
            if self.in_discarded_function_dimension() {
                self.record_overwritten_type(&name)?;
            }
            Ok(ParsedType {
                value: Type::Named(name),
                depth: 0,
                name_token: self.source_token(self.pos - 1),
            })
        } else {
            self.type_atom(self.dslx_value_grammar())
        }
    }

    /// Elaborate an associated method reference as a typed unary map lambda.
    fn map_bit_method(
        &mut self,
        target: String,
        iterable: ParsedExpr,
        separator: usize,
    ) -> Result<ParsedExpr, String> {
        let start = self.pos;
        let owner = self.bit_method_owner(separator)?;
        self.expect("::")?;
        let name = self.take_identifier(is_function_identifier)?;
        self.record_selector(self.pos - 1, start, owner.name_token, true);
        self.pos += self.empty_parametric_len(0);
        let (iterable, height) = iterable.into_iterable();
        let (parameter_type, types) = if name == "to_bits" {
            (Some(owner.value), Vec::new())
        } else {
            (None, vec![owner.value])
        };
        let parameter = MAP_BITS_ELEMENT_NAME.to_owned();
        self.compose(
            height.max(owner.depth).max(2),
            Expr::Map(Box::new(MapExpr {
                target,
                iterable,
                parameter_type,
                result_type: None,
                body: Expr::TypeBuiltin {
                    name,
                    types,
                    args: vec![Expr::Name(parameter.clone())],
                },
                parameter,
            })),
        )
    }

    /// Parse a named map callback with explicit parametric arguments.
    fn specialized_named_map(
        &mut self,
        site: CallSite,
        target: String,
        iterable: ParsedExpr,
    ) -> Result<ParsedExpr, String> {
        let callback = self.name_or_qualified_member()?;
        self.eat_turbofish();
        let (iterable, mut height) = iterable.into_iterable();
        let parametrics = self.parametric_arguments(&callback, &mut height)?;
        self.compose(
            height,
            Expr::NamedMap {
                site,
                target,
                iterable: Box::new(iterable),
                callback,
                parametrics,
            },
        )
    }

    /// Each pair of parentheses consumes one level of the parser's nesting
    /// budget.
    fn grouped_operand<T>(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        if !self.eat("(") {
            return parse(self);
        }
        let callback = self.nested(|p| p.grouped_operand(parse))?;
        self.expect(")")?;
        Ok(callback)
    }

    /// Parse a callback operand, re-lexing inline block lambdas with function
    /// tokens.
    fn callback_operand<T>(
        &mut self,
        builtin: &str,
        parse: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.value_context != ValueContext::Block
            || !self.tokens[self.pos..]
                .iter()
                .find(|t| t.text != "(")
                .is_some_and(|t| matches!(t.text, "|" | "||"))
        {
            return self.grouped_operand(parse);
        }
        let mut depth = 0usize;
        let end = self.tokens[self.pos..]
            .iter()
            .position(|token| match token.text {
                "(" => {
                    depth += 1;
                    false
                }
                ")" if depth > 0 => {
                    depth -= 1;
                    false
                }
                ")" | "" => true,
                _ => false,
            })
            .expect("the token stream ends with EOF")
            + self.pos;
        let callback_end = if self.tokens[end - 1].text == "," {
            end - 1
        } else {
            end
        };
        let start = self.tokens[self.pos - 1].start + 1; // Immediately after the comma.
        let span = start..self.tokens[callback_end].start;
        let tokens =
            lex(self.source, Dialect::Bx, Some(span)).map_err(|e| self.remember_error(e))?;
        self.record_callback_tokens(&tokens);
        let outer_tokens = std::mem::replace(&mut self.tokens, tokens);
        let outer_angles = self.saved_angle_tokens.take();
        self.pos = 0;
        self.value_context = ValueContext::BlockLambda;
        let parsed = self.grouped_operand(parse).and_then(|value| {
            if self.peek(0).is_empty() {
                Ok(value)
            } else {
                Err(self.error(&format!("expected end of {builtin} lambda")))
            }
        });
        self.value_context = ValueContext::Block;
        self.tokens = outer_tokens;
        self.saved_angle_tokens = outer_angles;
        self.pos = callback_end;
        parsed
    }

    /// Find the separator after the array without interpreting commas in
    /// nested calls, aggregate literals, or lexical blocks.
    fn has_lambda_argument(&self) -> bool {
        let mut tokens = self.expression_lookahead(self.pos).map(|(_, token)| token);
        let mut depth = 0;
        while let Some(token) = tokens.next() {
            match token.text {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" if depth == 0 => return false,
                ")" | "]" | "}" => depth -= 1,
                "," if depth == 0 => {
                    return tokens
                        .find(|t| t.text != "(")
                        .is_some_and(|t| matches!(t.text, "|" | "||"));
                }
                _ => { /* Other tokens leave the argument nesting unchanged. */ }
            }
        }
        false
    }

    /// Parse the iterable and initial accumulator before entering the callback
    /// scope.
    fn fold_call(&mut self, reverse: bool) -> Result<ParsedExpr, String> {
        let iterable = self.with_value_grammar(|p| p.for_iterable(Braces::Struct))?;
        self.expect(",")?;
        let seed = self.with_value_grammar(Self::expr)?;
        self.expect(",")?;
        let fold = self.callback_operand(if reverse { "rfold" } else { "fold" }, |p| {
            p.fold_callback(iterable, seed, reverse)
        })?;
        self.eat(",");
        self.expect(")")?;
        Ok(fold)
    }

    /// Lower a binary callback to a counted-loop body with carry-first
    /// arguments.
    fn fold_callback(
        &mut self,
        iterable: ParsedExpr,
        seed: ParsedExpr,
        reverse: bool,
    ) -> Result<ParsedExpr, String> {
        let (accumulator, element, result_type, body) = if self.eat("|") {
            self.with_name_scope(|p| {
                let accumulator = p.lambda_parameter(/* visible_in_annotation= */ false)?;
                p.bind_pattern_name(&accumulator.name);
                p.expect(",")?;
                let element = p.lambda_parameter(/* visible_in_annotation= */ false)?;
                if element.name != "_" && element.name == accumulator.name {
                    return Err(p.error(&format!("duplicate lambda parameter '{}'", element.name)));
                }
                p.bind_pattern_name(&element.name);
                let (result_type, body) = p.lambda_body()?;
                Ok((accumulator, element, result_type, body))
            })?
        } else {
            let name = self.name_or_qualified_member()?;
            let site = self.call_site(self.pos - 1);
            self.eat_turbofish();
            // These binders cannot be spelled in BX, so explicit parametric
            // arguments continue to refer to the surrounding lexical scope.
            let accumulator = LambdaParameter {
                name: FOLD_ACCUMULATOR_NAME.into(),
                ty: None,
            };
            let element = LambdaParameter {
                name: FOLD_ELEMENT_NAME.into(),
                ty: None,
            };
            let args = vec![
                Expr::Name(accumulator.name.clone()),
                Expr::Name(element.name.clone()),
            ];
            let mut height = 0;
            let parametrics = self.parametric_arguments(&name, &mut height)?;
            let call = if parametrics.is_empty() {
                Expr::Call { site, name, args }
            } else {
                Expr::ParametricCall {
                    site,
                    name,
                    parametrics,
                    args,
                }
            };
            (accumulator, element, None, self.compose(height, call)?)
        };
        let (iterable, height) = iterable.into_iterable();
        self.compose(
            height.max(seed.height).max(body.height),
            Expr::For(Box::new(ForLoop {
                element: BindingPattern::Name(element.name.into()),
                accumulator: BindingPattern::Name(accumulator.name.into()),
                syntax: ForSyntax::Callback(FoldCallback {
                    reverse,
                    accumulator_type: accumulator.ty,
                    element_type: element.ty,
                    result_type,
                }),
                iterable,
                body: body.value,
                seed: seed.value,
            })),
        )
    }

    /// Parse a unary map lambda in DSLX's pure expression grammar. An
    /// explicit return annotation requires a braced body.
    fn map_lambda(&mut self, iterable: ParsedExpr) -> Result<ParsedExpr, String> {
        self.expect("|")?;
        let (parameter, result_type, body) = self.with_name_scope(|p| {
            // DSLX's map parameter is visible in its own annotation.
            p.bind_pattern_name(p.peek(0));
            let parameter = p.lambda_parameter(/* visible_in_annotation= */ true)?;
            let (result_type, body) = p.lambda_body()?;
            Ok((parameter, result_type, body))
        })?;
        let (iterable, height) = iterable.into_iterable();
        self.compose(
            height.max(body.height),
            Expr::Map(Box::new(MapExpr {
                target: "map".into(),
                iterable,
                parameter: parameter.name,
                parameter_type: parameter.ty,
                result_type,
                body: body.value,
            })),
        )
    }

    /// Read a lambda parameter's name and annotation in the supplied scope.
    fn lambda_parameter(&mut self, visible_in_annotation: bool) -> Result<LambdaParameter, String> {
        let id = self.pos;
        let name = self.take_identifier(is_use_identifier)?;
        let ty = self.eat(":").then(|| self.annotation()).transpose()?;
        if name == "_" {
            self.record_wildcard(id);
        } else {
            let visible = if visible_in_annotation { id } else { self.pos };
            self.record_local(
                id,
                id..self.pos,
                visible,
                ty.as_ref().and_then(|ty| ty.name_token),
            );
        }
        Ok(LambdaParameter {
            name,
            ty: ty.map(|ty| ty.value),
        })
    }

    /// Parse a pure lambda body with every parameter shadowing outer callables.
    fn lambda_body(&mut self) -> Result<(Option<Type>, ParsedExpr), String> {
        self.eat(",");
        self.expect("|")?;
        let result_type = if self.eat("->") {
            Some(self.ty()?)
        } else {
            None
        };
        let body = if self.eat("{") {
            self.value_scope()?
        } else if result_type.is_some() {
            return Err(self.error("lambda with an explicit result type requires a braced body"));
        } else {
            self.expr()?
        };
        Ok((result_type, body))
    }

    /// Recognize a type formal, module alias or imported name before a literal
    /// colon.
    fn named_literal_type_at(&self, offset: usize) -> bool {
        let head = self.peek(offset);
        let bare = self.peek(offset + 1) == ":";
        if bare && self.has_type_parameter_syntax(head) {
            return true;
        }
        let qualified = self.peek(offset + 1) == "::" && self.peek(offset + 3) == ":";
        (bare || qualified)
            && self.visible_literal_type(head, qualified)
            && self.peek(offset + if qualified { 4 } else { 2 }) != "]"
            && !(self.in_subscript && self.known_value_at(offset))
    }

    /// In `x[A:4]` and `x[A[i]:4]`, a value starts a slice bound, whereas
    /// a type can annotate a literal. Without import signatures, retain the
    /// literal interpretation for ambiguous imported names.
    fn known_value_at(&self, offset: usize) -> bool {
        let head = self.peek(offset);
        let Some(binding) = self.visible_template(head) else {
            return self.is_visible_value(head);
        };
        if binding.members.is_none() {
            return false;
        }
        let qualified;
        let name = if self.peek(offset + 1) == "::" {
            qualified = format!("{head}::{}", self.peek(offset + 2));
            &qualified
        } else {
            head
        };
        !self.qualified_heads.get(name).is_some_and(|h| h.is_type)
    }

    /// A lexical binding can hide a module alias or an imported type name.
    fn visible_literal_type(&self, head: &str, qualified: bool) -> bool {
        if self.visible_name(head) == Some(NameKind::LocalType) {
            return !qualified;
        }
        if !self.literal_type_heads.contains(head) {
            return false;
        }
        let allow_forward = self.value_context != ValueContext::DslxItem;
        if self.visible_template(head).is_some() {
            // All use bindings have a template entry until a local shadows
            // them.
            allow_forward || self.is_visible_value(head)
        } else {
            !qualified
                && !self.is_visible_value(head)
                && (allow_forward || self.visible_name(head) == Some(NameKind::ModuleType))
        }
    }

    /// Retain module references from each type atom, including the elements
    /// of discarded arrays and tuples. Lexical binders are resolved here.
    fn record_overwritten_type(&mut self, name: &str) -> Result<(), String> {
        let (head, qualified) = name
            .split_once("::")
            .map_or((name, false), |(h, _)| (h, true));
        if self.has_type_parameter_syntax(head)
            || self.visible_name(head) == Some(NameKind::LocalType)
            || crate::check::is_dslx_builtin_type(head)
        {
            return Ok(());
        }
        if !self.visible_literal_type(head, qualified) {
            // A qualified reference only needs its head to be bound. A bare
            // name must be a type and a local value can shadow a module type.
            if qualified && crate::check::is_dslx_builtin_value(head) {
                return Ok(());
            }
            if self.is_visible_value(head) {
                return if qualified {
                    Ok(())
                } else {
                    Err(self.error(&format!(
                        "'{head}' does not name a type in literal annotation"
                    )))
                };
            }
            if self.visible_name(head).is_none() && self.value_context == ValueContext::DslxItem {
                return Err(self.error(&format!("unknown name '{head}' in literal annotation")));
            }
        }
        self.overwritten_literal_types.insert(name.to_owned());
        Ok(())
    }

    /// Recognize a bit literal's annotation and suggest the DSLX spelling
    /// when a formerly accepted shorthand is followed by a colon.
    fn starts_bit_literal(&self) -> Result<bool, String> {
        let name = self.peek(0);
        if matches!(name, "bits" | "uN" | "sN" | "xN" | "bool")
            || fixed_width(name).is_some()
            || self.named_literal_type_at(0)
        {
            return Ok(true);
        }
        if self.peek(1) == ":"
            && let Some(hint) = explicit_width_hint(name)
            && !(self.in_subscript && self.known_value_at(0))
        {
            return Err(self.error(&hint));
        }
        Ok(false)
    }

    /// Skip a delimited type atom or dimension during literal lookahead.
    fn after_group(&self, start: usize, open: &str, close: &str) -> Option<usize> {
        let mut depth = 1;
        for (index, token) in self.tokens.iter().enumerate().skip(start + 1) {
            if token.text == open {
                depth += 1;
            } else if token.text == close {
                depth -= 1;
                if depth == 0 {
                    return Some(index + 1);
                }
            }
        }
        None
    }

    /// The colon distinguishes an array type's dimensions from indexing.
    fn dimensions_before_colon(&self, mut index: usize) -> bool {
        while self.tokens[index].text == "[" {
            let Some(after) = self.after_group(index, "[", "]") else {
                return false;
            };
            index = after;
        }
        self.tokens[index].text == ":" && self.tokens[index + 1].text != "]"
    }

    /// A tuple, nominal type or type parameter can start a typed array, but
    /// the same opening tokens also occur in ordinary values and subscripts.
    fn starts_array_literal_type(&self) -> bool {
        let mut index = self.pos;
        if self.peek(0) == "(" {
            let Some(after) = self.after_group(index, "(", ")") else {
                return false;
            };
            index = after;
        } else if is_value_identifier(self.peek(0)) {
            index = self.pos + self.qualified_tail_offset(0);
            if self.tokens.get(index).is_some_and(|t| t.text == "<") {
                let Some(end) = self.struct_arguments_end(index) else {
                    return false;
                };
                index = end + 1;
            }
        } else {
            return false;
        }
        let annotated = match self.tokens.get(index).map(|t| t.text) {
            Some("[") => self.dimensions_before_colon(index),
            // A type parameter can itself denote an array.
            Some(":") => self.tokens[index + 1..]
                .iter()
                .find(|t| t.text != "(")
                .is_some_and(|t| t.text == "["),
            _ => false,
        };
        if !annotated || !self.in_subscript {
            return annotated;
        }
        // A parenthesized array value can also be indexed in a bound.
        let mut head = 0;
        while self.peek(head) == "(" {
            head += 1;
        }
        // A tuple type starts with a type name or is empty. In particular,
        // `(0):[...]` is a slice whose limit starts with an array literal.
        (is_identifier_word(self.peek(head)) || self.peek(head) == ")")
            && (head == 0 || self.peek(head + 1) != ":")
            && !self.known_value_at(head)
    }

    fn parse_annotated_literal(&mut self) -> Result<ParsedExpr, String> {
        let ty = self.parsed_ty(self.dslx_value_grammar())?;
        self.expect(":")?;
        self.annotated_literal(ty)
    }

    /// Parse explicit array members once, retaining an optional trailing fill.
    fn array_literal(&mut self, annotation: Option<ParsedType>) -> Result<ParsedExpr, String> {
        let mut height = annotation.as_ref().map_or(0, |ty| ty.depth);
        let mut members = Vec::new();
        let mut has_ellipsis = false;
        while !self.eat("]") {
            if self.eat("...") {
                if members.is_empty() {
                    return Err(self.error("array ellipsis requires a preceding member"));
                }
                has_ellipsis = true;
                self.eat(",");
                self.expect("]")?;
                break;
            }
            let member = self.expr()?;
            height = height.max(member.height);
            members.push(member.value);
            if self.eat("]") {
                break;
            }
            self.expect(",")?;
        }
        let annotated = annotation.is_some();
        let value = if annotated || has_ellipsis {
            Expr::ArrayLiteral {
                annotation: annotation.map(|ty| ty.value),
                members,
                has_ellipsis,
            }
        } else {
            Expr::Array(members)
        };
        let mut literal = self.compose(height, value)?;
        if annotated {
            literal.spelling = ExprSpelling::AnnotatedLiteral;
        }
        Ok(literal)
    }

    /// Parse a literal term after a type annotation. Parentheses group the
    /// literal, and the outermost annotation supplies its final type.
    fn annotated_literal(&mut self, ty: ParsedType) -> Result<ParsedExpr, String> {
        // After the first annotation colon, a second name such as
        // `lib::Hidden` in `xs[u32:lib::Hidden:0]` must be an annotation,
        // even when the import doesn't expose it as a type.
        self.with_slice_start(false, |p| p.literal_payload(ty))
    }

    /// Consume a literal and any inner annotations replaced by `ty`.
    fn literal_payload(&mut self, ty: ParsedType) -> Result<ParsedExpr, String> {
        if self.eat("[") {
            return self.array_literal(Some(ty));
        }
        let compound_type = self.starts_array_literal_type();
        if !compound_type && self.eat("(") {
            let literal = self.nested(|parser| parser.literal_payload(ty))?;
            self.expect(")")?;
            return Ok(literal);
        }
        if self.starts_bit_literal()? || compound_type {
            // DSLX resolves the head of each name as it parses this type.
            // The outer annotation subsequently replaces it, so its members,
            // signedness and widths never undergo type checking.
            let previous = self.literal_type_context;
            if previous == LiteralTypeContext::Live {
                self.literal_type_context = LiteralTypeContext::Overwritten;
            }
            let inner = self.ty();
            self.literal_type_context = previous;
            inner?;
            self.expect(":")?;
            return self.nested(|parser| parser.literal_payload(ty));
        }
        self.literal(Some(ty.value))
    }

    /// Preserve arbitrary-width numbers as text for checking against their
    /// type.
    fn literal(&mut self, ty: Option<Type>) -> Result<ParsedExpr, String> {
        let annotated = ty.is_some();
        let spelling = self.peek(0);
        let (ty, text) =
            if self.tokens[self.pos].character.is_some() || matches!(spelling, "true" | "false") {
                let ty = ty.unwrap_or(if self.tokens[self.pos].character.is_some() {
                    Type::unsigned(8)
                } else {
                    Type::Bool
                });
                let text = if matches!(&ty, Type::ParametricBits { .. } | Type::Named(_)) {
                    // Check the intrinsic width once the annotation resolves.
                    spelling.to_owned()
                } else {
                    character_or_bool_digits(spelling, &ty).map_err(|e| self.error(e))?
                };
                (Some(ty), text)
            } else {
                let text = normalized_integer(self.peek(0))
                    .ok_or_else(|| self.error("expected an integer literal"))?;
                (ty, text)
            };
        self.pos += 1;
        let mut expr = ParsedExpr::leaf(Expr::Literal { ty, text });
        if annotated {
            expr.spelling = ExprSpelling::AnnotatedLiteral;
        }
        Ok(expr)
    }
}

/// Check the intrinsic width of a character or boolean token, then spell its
/// value as a bit pattern so signed annotations retain the same bits.
pub(crate) fn character_or_bool_digits(text: &str, ty: &Type) -> Result<String, &'static str> {
    if matches!(text, "true" | "false") {
        if !matches!(ty, Type::Bool | Type::Bits { width: 1.., .. }) {
            return Err("a boolean literal requires at least one bit");
        }
        return Ok(if text == "true" { "0b1" } else { "0b0" }.to_owned());
    }
    if !matches!(ty, Type::Bits { width: 8.., .. }) {
        return Err("a character literal requires at least eight bits");
    }
    let (byte, _) = scan_character(text)
        .filter(|(_, len)| *len == text.len())
        .ok_or("invalid byte character literal")?;
    Ok(format!("0x{byte:02x}"))
}

/// DSLX retains the outer type spelling, the numeric radix and separators,
/// and whether the literal was parenthesized. Character escapes denote the
/// same literal as the corresponding byte.
fn append_literal_pattern_spelling(result: &mut String, tokens: &[Token]) {
    let parenthesized = tokens.iter().any(|t| t.text == "(");
    if parenthesized {
        result.push('(');
    }
    if let Some(colon) = tokens.iter().position(|t| t.text == ":") {
        for token in &tokens[..=colon] {
            result.push_str(token.text);
        }
    }
    let value = tokens
        .iter()
        .rfind(|t| t.text != ")")
        .expect("parsed literal");
    if let Some(byte) = value.character {
        result.push_str(&format!("'{byte}'"));
    } else {
        result.push_str(value.text);
    }
    if parenthesized {
        result.push(')');
    }
}

/// DSLX decimal digits have no leading zero unless the entire spelling is `0`.
fn is_canonical_decimal(text: &str) -> bool {
    !text.is_empty()
        && (text.len() == 1 || !text.starts_with('0'))
        && text.bytes().all(|b| b.is_ascii_digit())
}

/// Check the DSLX radix and separator rules before removing separators.
fn normalized_integer(spelling: &str) -> Option<String> {
    let magnitude = spelling.strip_prefix('-').unwrap_or(spelling);
    let (digits, radix) = radix_digits(magnitude);
    if radix == 10 {
        return is_canonical_decimal(digits).then(|| spelling.to_owned());
    }
    if !digits.chars().any(|c| c.is_digit(radix))
        || !digits.chars().all(|c| c == '_' || c.is_digit(radix))
    {
        return None;
    }
    Some(spelling.replace('_', ""))
}

/// Split an unsigned literal magnitude into digits and its DSLX radix.
pub(crate) fn radix_digits(magnitude: &str) -> (&str, u32) {
    if let Some(digits) = magnitude.strip_prefix("0x") {
        (digits, 16)
    } else if let Some(digits) = magnitude.strip_prefix("0b") {
        (digits, 2)
    } else {
        (magnitude, 10)
    }
}

fn number_token(text: &str) -> bool {
    text.strip_prefix('-')
        .unwrap_or(text)
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_digit)
}

/// DSLX reserves only u1 through u64 and s1 through s64 as bit type keywords.
pub(crate) fn fixed_width(spelling: &str) -> Option<usize> {
    let digits = spelling.strip_prefix(['u', 's'])?;
    if digits.len() > 2 || !is_canonical_decimal(digits) {
        return None;
    }
    digits.parse().ok().filter(|width| (1..=64).contains(width))
}

/// Prove that a checked DSLX literal range executes its loop body at least
/// once.
pub(crate) fn nonempty_literal_range(tokens: &[Token<'_>]) -> bool {
    let Some(separator) = tokens.iter().position(|t| matches!(t.text, ".." | "..=")) else {
        return false;
    };
    let inclusive = tokens[separator].text == "..=";
    let (Some(lower), Some(upper)) = (
        range_literal(&tokens[..separator]),
        range_literal(&tokens[separator + 1..]),
    ) else {
        return false;
    };
    let annotation = lower.annotation.or(upper.annotation);
    if annotation.is_none()
        && !(is_canonical_decimal(lower.spelling) && is_canonical_decimal(upper.spelling))
    {
        // A surrounding binder can supply a signed width for prefixed or
        // negated literals. Positive decimal literals must fit either way.
        return false;
    }
    // Each digit needs at most four bits. Once both magnitudes and a sign bit
    // fit, additional leading bits cannot affect the ordering.
    let enough_bits = lower
        .spelling
        .len()
        .max(upper.spelling.len())
        .saturating_mul(4)
        .saturating_add(1);
    let (signed, width) = annotation.unwrap_or((false, enough_bits));
    let width = width.min(enough_bits);
    let (Some(lower), Some(upper)) = (lower.bits(width), upper.bits(width)) else {
        return false;
    };
    if lower.equals(&upper) {
        inclusive
    } else if signed {
        lower.slt(&upper)
    } else {
        lower.ult(&upper)
    }
}

/// Numeric spelling and optional concrete (signedness, width) of a range bound.
struct RangeLiteral<'s> {
    spelling: &'s str,
    annotation: Option<(bool, usize)>,
}

/// Recognize a bare or bit-annotated literal, allowing checked grouping
/// parentheses.
fn range_literal<'s>(tokens: &[Token<'s>]) -> Option<RangeLiteral<'s>> {
    // Parentheses can group the whole range, either bound, or an annotated
    // literal. The typechecker has already checked their placement.
    let words: Vec<_> = tokens
        .iter()
        .map(|t| t.text)
        .filter(|t| !matches!(*t, "(" | ")"))
        .take(7)
        .collect();
    let (&spelling, prefix) = words.split_last()?;
    let annotation = match prefix {
        [] => None,
        [ty, ":"] => Some((ty.starts_with('s'), fixed_width(ty)?)),
        [ty @ ("bits" | "uN" | "sN"), "[", width, "]", ":"] => {
            let width = normalized_integer(width)?;
            let (digits, radix) = radix_digits(&width);
            Some((*ty == "sN", usize::from_str_radix(digits, radix).ok()?))
        }
        _ => return None,
    };
    Some(RangeLiteral {
        spelling,
        annotation,
    })
}

impl RangeLiteral<'_> {
    /// DSLX negates a width-checked literal magnitude, so s3:-7 represents 1.
    fn bits(&self, width: usize) -> Option<IrBits> {
        let text = normalized_integer(self.spelling)?;
        let digits = text.strip_prefix('-').unwrap_or(&text);
        let bits = IrValue::parse_typed(&format!("bits[{width}]:{digits}"))
            .ok()?
            .to_bits()
            .ok()?;
        Some(if text.starts_with('-') {
            bits.negate()
        } else {
            bits
        })
    }
}

/// Recognize DSLX expressions whose inputs are all literals or known constants.
/// The native typechecker has already accepted the syntax.
pub(crate) fn uses_only_const_assert_operands(expr: &str, constant_names: &[String]) -> bool {
    let Ok(tokens) = lex(expr, Dialect::Dslx, None) else {
        return false;
    };
    let operands = &tokens[..tokens.len() - 1]; // Exclude the EOF token.
    !operands.is_empty()
        && operands.iter().all(|token| {
            let word = token.text;
            number_token(word)
                || fixed_width(word).is_some()
                || BinaryOp::from_spelling(word).is_some()
                || matches!(
                    word,
                    "true"
                        | "false"
                        | "as"
                        | "bool"
                        | "bits"
                        | "uN"
                        | "sN"
                        | "!"
                        | ".."
                        | "..="
                        | ":"
                        | "("
                        | ")"
                        | "["
                        | "]"
                )
                || constant_names.iter().any(|name| name == word)
        })
}

/// A migration hint for an unresolved zero-width or wide bit shorthand.
pub(crate) fn explicit_width_hint(spelling: &str) -> Option<String> {
    let digits = spelling.strip_prefix(['u', 's'])?;
    (is_canonical_decimal(digits) && fixed_width(spelling).is_none())
        .then(|| format!("use '{}N[{digits}]' for this bit width", &spelling[..1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::FunctionParametricRef;

    fn names<const N: usize>(names: [&str; N]) -> [Expr; N] {
        names.map(|name| Expr::Name(name.to_owned()))
    }

    #[test]
    fn unroll_map_distinguishes_element_patterns_from_calls_and_body_braces() -> Result<(), String>
    {
        let module = parse_module(
            r#"
fn unroll_map!(x: u8) -> u8 { x }
fn first(xs: (u8, u8)[1]) -> u8 {
    unroll_map! (left, _) in xs { unroll_map!(left) }[u32:0]
}
block nested(xs: u8[1]) -> u8[1][1] {
    unroll_map! row in xs {
        let singleton = [row];
        unroll_map! col in singleton { col }
    }
}
"#,
        )?;
        let Expr::Index { value, .. } = &module.functions[1].body else {
            panic!("expected indexing of the mapped array");
        };
        let Expr::UnrollMap(map) = value.as_ref() else {
            panic!("expected an unrolled map");
        };
        assert_eq!(
            map.element,
            BindingPattern::Tuple(vec![
                BindingPattern::Name("left".into()),
                BindingPattern::Name("_".into()),
            ])
        );
        assert_eq!(
            map.result,
            Expr::Call {
                site: Default::default(),
                name: "unroll_map!".into(),
                args: names(["left"]).into(),
            }
        );
        let Expr::UnrollMap(outer) = &module.blocks[0].output else {
            panic!("expected an outer map");
        };
        assert!(
            matches!(&outer.body[..], [Stmt::Let { name: binding, .. }] if binding.name == "singleton")
        );
        let Expr::UnrollMap(inner) = &outer.result else {
            panic!("expected a nested map");
        };
        assert_eq!(
            inner.iterable,
            ForIterable::Array(Expr::Name("singleton".into()))
        );
        assert_eq!(inner.result, Expr::Name("col".into()));
        let legacy =
            parse_module("const unroll_map! = u8:2; block sum(in: u8) -> u8 { unroll_map! + in }")?;
        assert!(matches!(
            legacy.blocks[0].output,
            Expr::Binary {
                op: BinaryOp::Add,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn const_if_parses_alongside_local_constants_and_inherits_else_if() -> Result<(), String> {
        let module = parse_module(
            r#"
            fn f(x: bool) -> bool {
                const YES = true;
                const if false { x };
                const if YES { if x { YES } else { false } } else if false { x }
            }
            block b(const: bool) -> bool {
                const if true { const } else { false }
            }
            "#,
        )?;
        let Expr::Scope { statements, result } = &module.functions[0].body else {
            panic!("expected function scope");
        };
        let [
            ScopeStatement::Const(def),
            ScopeStatement::Expression(Expr::ConstIf { else_value, .. }),
        ] = statements.as_slice()
        else {
            panic!("expected a constant declaration and a discarded conditional");
        };
        assert_eq!(def.name, "YES");
        assert_eq!(**else_value, Expr::Tuple(vec![]));
        let Expr::ConstIf {
            condition,
            then_value,
            else_value,
        } = result.as_ref()
        else {
            panic!("expected compile-time conditional");
        };
        assert_eq!(**condition, Expr::Name("YES".into()));
        assert!(matches!(then_value.as_ref(), Expr::If { .. }));
        assert_eq!(
            **else_value,
            Expr::ConstIf {
                condition: Box::new(Expr::Bool(false)),
                then_value: Box::new(Expr::Name("x".into())),
                else_value: Box::new(Expr::Tuple(vec![])),
            }
        );
        let Expr::ConstIf { then_value, .. } = &module.blocks[0].output else {
            panic!("expected compile-time block output");
        };
        assert_eq!(**then_value, Expr::Name("const".into()));
        Ok(())
    }

    #[test]
    fn const_if_obeys_dslx_operand_precedence() -> Result<(), String> {
        let module = parse_module(
            r#"
            const X = u8:1 + const if true { u8:2 } else { u8:3 } as u8;
            fn f() -> bool { !const if true { false } else { true } || true }
            fn index() -> bool { (const if false { [false] } else { [true] })[u32:0] }
            fn projected() -> bool { !const if true { [false] } else { [true] }[u32:0] || true }
            fn grouped() -> bool { (!(const if true { [false] } else { [true] })[u32:0]) || true }
            "#,
        )?;
        let Expr::Binary {
            op: BinaryOp::Add,
            right,
            ..
        } = &module.constants[0].value
        else {
            panic!("expected addition");
        };
        assert!(
            matches!(right.as_ref(), Expr::Cast { value, .. } if matches!(value.as_ref(), Expr::ConstIf { .. }))
        );
        let Expr::Unary {
            op: UnaryOp::Not,
            value,
        } = &module.functions[0].body
        else {
            panic!("expected negation of the full conditional operand");
        };
        assert!(
            matches!(value.as_ref(), Expr::Binary { left, .. } if matches!(left.as_ref(), Expr::ConstIf { .. }))
        );
        assert!(
            matches!(&module.functions[1].body, Expr::Index { value, .. } if matches!(value.as_ref(), Expr::ConstIf { .. }))
        );
        assert_eq!(module.functions[2].body, module.functions[3].body);
        for body in [
            "const if true { [true] } else { [false] }[u32:0]",
            "const if true { (true,) } else { (false,) }.0",
            "const if true { true } else const if false { false }",
        ] {
            assert!(
                parse_module(&format!("fn invalid() -> bool {{ {body} }}")).is_err(),
                "{body}"
            );
        }
        Ok(())
    }
    #[test]
    fn nested_calls_have_distinct_sites_without_changing_expression_identity() -> Result<(), String>
    {
        let module = parse_module(
            r#"fn caller() {
    wrap<8>(leaf(), leaf()).check(zero!<u8>()).check()
}"#,
        )?;
        let outer = &module.functions[0].body;
        let Expr::MethodCall { args: chain, .. } = outer else {
            panic!("expected outer method");
        };
        let Expr::MethodCall { args, .. } = &chain[0] else {
            panic!("expected inner method");
        };
        let Expr::ParametricCall { args: leaves, .. } = &args[0] else {
            panic!("expected a parametric call");
        };
        assert_eq!(leaves[0], leaves[1]);
        let calls = [&args[0], &leaves[0], &leaves[1], &chain[0], &args[1], outer];
        assert_eq!(
            calls.map(Expr::call_site),
            [5, 13, 21, 29, 35, 48].map(|column| Some(SourcePosition { line: 2, column })),
        );
        Ok(())
    }

    #[test]
    fn block_assertion_statements_preserve_value_calls_and_decode_labels() -> Result<(), String> {
        let module = parse_module(
            r#"fn assert!(x: bool) -> bool { x }
block checked(clk, x: bool) -> bool {
    assert!(assert!(x), "helper_result");
    if x { assert!({ let en = x; const_assert!(true); en }, "enable\x5fset"); }
    assert!(x) && x
}"#,
        )?;
        let block = &module.blocks[0];
        let [
            Stmt::Assert {
                predicate,
                label,
                position,
            },
            Stmt::If { body, .. },
        ] = &block.statements[..]
        else {
            panic!("expected an assertion followed by a guarded assertion");
        };
        assert!(matches!(predicate, Expr::Call { name, .. } if name == "assert!"));
        assert_eq!(label, "helper_result");
        assert_eq!(*position, SourcePosition { line: 3, column: 5 });
        assert!(matches!(body.as_slice(), [Stmt::Assert { label, .. }] if label == "enable_set"));
        assert!(
            matches!(&block.output, Expr::Binary { left, .. } if matches!(left.as_ref(), Expr::Call { name, .. } if name == "assert!"))
        );
        Ok(())
    }

    #[test]
    fn unused_block_templates_validate_decoded_assertion_labels() {
        for (literal, decoded) in [
            (r#""""#, ""),
            (r#""1foo""#, "1foo"),
            (r#""two\x20words""#, "two words"),
            (r#""a$b""#, "a$b"),
            (r#""log\x69c""#, "logic"),
            (r#""\xff""#, r"\xff"),
        ] {
            let source =
                format!("block unused<T>(x: T) -> T {{\n    assert!(true, {literal});\n    x\n}}");
            assert_eq!(
                parse_module(&source).unwrap_err(),
                format!(
                    "2:19: invalid block assertion label {decoded:?}: expected a non-keyword SystemVerilog identifier matching [A-Za-z_][A-Za-z0-9_]*"
                )
            );
        }
        let duplicate = r#"block unused<T>(x: T) -> T {
    if true { assert!(true, "valid"); }
    if false { assert!(false, "val\x69d"); }
    x
}"#;
        assert_eq!(
            parse_module(duplicate).unwrap_err(),
            "3:31: duplicate block assertion label 'valid'"
        );
    }

    #[test]
    fn typed_builtins_keep_aggregate_annotations_and_shadowed_comparisons() -> Result<(), String> {
        let module = parse_module(
            r#"
fn custom<N: u32>(x: u8) -> u8 { x + (N as u8) }
fn widths(x: u8) -> (u32, s16) {
    (bit_count<(u8, lib::Packet<2, 3>)>(), widening_cast<s16, u8>(x))
}
fn shadow(bit_count: u8, x: u8) -> bool { bit_count < x }
fn decode<N: u32>(x: u8) -> u8 { custom<N>(x) }
fn local(x: u8) -> u8 { decode<1>(x) }
block mapped(clk) -> lib::Packet<2, 3>[2] {
    map(all_ones!<lib::Packet<2, 3>[2]>(), |x| x)
}
"#,
        )?;
        let Expr::Tuple(values) = &module.functions[1].body else {
            panic!("expected a tuple of builtins");
        };
        let Expr::TypeBuiltin { name, types, args } = &values[0] else {
            panic!("expected a typed builtin");
        };
        assert_eq!(name, "bit_count");
        assert!(args.is_empty());
        let [Type::Tuple(fields)] = types.as_slice() else {
            panic!("expected a tuple type argument");
        };
        assert_eq!(
            fields[1],
            Type::Applied {
                name: "lib::Packet".into(),
                args: vec![2, 3]
            }
        );
        assert!(matches!(&values[1], Expr::TypeBuiltin { name, types, args }
            if name == "widening_cast" && types.len() == 2 && args == &names(["x"])));
        assert!(matches!(
            module.functions[2].body,
            Expr::Binary {
                op: BinaryOp::Lt,
                ..
            }
        ));
        assert!(
            matches!(&module.functions[4].body, Expr::ParametricCall { name, .. } if name == "decode")
        );
        assert!(matches!(module.blocks[0].output, Expr::Map(_)));
        Ok(())
    }

    #[test]
    fn strings_preserve_escaped_and_utf8_bytes() -> Result<(), String> {
        let module = parse_module(
            r#"
const STRING = "é,\n\x00\"\u{1F410}";
block top(clk) -> u8 { configured_value_or("a\\b", u8:0) }
"#,
        )?;
        assert_eq!(
            module.constants[0].value,
            Expr::ByteString("é,\n\0\"🐐".as_bytes().to_vec())
        );
        let Expr::Call { args, .. } = &module.blocks[0].output else {
            panic!("expected a call");
        };
        assert_eq!(args[0], Expr::ByteString(b"a\\b".to_vec()));
        assert!(parse_module(r#"const BAD = "\x1";"#).is_err());
        assert!(parse_module(r#"const EMPTY = "";"#).is_err());
        Ok(())
    }

    #[test]
    fn numeric_enum_members_retain_expressions_and_module_qualified_references()
    -> Result<(), String> {
        let module = parse_module(
            r#"
const BASE = u8:2;
pub enum Phase' : u8 { First = BASE, Next! = BASE + u8:1, }
enum Inferred { Zero = 0, Two = 2 }
fn from_library(x: lib::Phase') -> lib::Phase' {
    match x { lib::Phase'::First | lib::Phase'::Next! => x, _ => lib::Phase'::First }
}
"#,
        )?;
        assert_eq!(
            module.declaration_order,
            ["BASE", "Phase'", "Inferred", "from_library"]
        );
        let def = &module.enums[0];
        assert!(def.public);
        assert_eq!(
            def.underlying,
            Some(Type::Bits {
                signed: false,
                width: 8
            })
        );
        assert_eq!(def.members[0].value, Expr::Name("BASE".into()));
        assert!(matches!(
            &def.members[1].value,
            Expr::Binary {
                op: BinaryOp::Add,
                ..
            }
        ));
        assert!(module.enums[1].underlying.is_none());
        let Expr::Match { arms, .. } = &module.functions[0].body else {
            panic!("expected a match")
        };
        assert_eq!(
            arms[0].patterns[1],
            MatchPattern::Literal(Expr::Name("lib::Phase'::Next!".into()))
        );
        assert_eq!(arms[1].value, Expr::Name("lib::Phase'::First".into()));
        for source in [
            "enum E { A }",
            "enum E { A(u8) }",
            "enum E { }",
            "enum E:u8 { A=0 B=1 }",
            "enum E:u8 { A = /* comment */ 0 }",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
        Ok(())
    }

    #[test]
    fn block_warning_attributes_and_name_positions_are_per_declaration() -> Result<(), String> {
        let source = "/* µ */ block first(clk) -> u8 { u8:1 }\n\
                      #[allow(combinational_block)]\n  pub block second(clk) -> u8 { u8:2 } block third(clk) -> u8 { u8:3 }";
        let module = parse_module(source)?;
        let [first, second, third] = module.blocks.as_slice() else {
            panic!("expected three blocks");
        };
        assert_eq!(
            first.name_position,
            Some(SourcePosition {
                line: 1,
                column: 15
            })
        );
        assert_eq!(
            second.name_position,
            Some(SourcePosition {
                line: 3,
                column: 13
            })
        );
        assert_eq!(
            third.name_position,
            Some(SourcePosition {
                line: 3,
                column: 46
            })
        );
        assert!(first.allowed_warnings.is_empty());
        assert!(second.public);
        assert_eq!(
            second.allowed_warnings,
            BTreeSet::from([BxWarningKind::CombinationalBlock])
        );
        assert!(third.allowed_warnings.is_empty());
        Ok(())
    }

    #[test]
    fn module_attributes_record_each_requirement_independently() -> Result<(), String> {
        let default = parse_module("const X = u8:0;")?;
        assert!(!default.require_define_before_use);
        assert!(!default.require_block_timing);
        assert!(!default.allow_block_reset_signal);
        let order = parse_module("#![require_define_before_use]")?;
        assert!(order.require_define_before_use);
        assert!(!order.require_block_timing);
        let timing = parse_module("#![require_block_timing]")?;
        assert!(!timing.require_define_before_use);
        assert!(timing.require_block_timing);
        for attrs in [
            "#![allow(block_reset_signal)]\n#![require_define_before_use]\n#![require_block_timing]",
            "#![require_block_timing]\n#![require_define_before_use]\n#![allow(block_reset_signal,)]",
        ] {
            let module = parse_module(&format!("{attrs}\nuse lib;"))?;
            assert!(module.require_define_before_use);
            assert!(module.require_block_timing);
            assert!(module.allow_block_reset_signal);
            assert_eq!(module.declaration_order, ["lib"]);
        }
        Ok(())
    }

    #[test]
    fn block_reset_signal_allowance_requires_a_module_header() {
        for (source, diagnostic) in [
            (
                "use lib;\n#![allow(block_reset_signal)]",
                "2:4: place #![allow(block_reset_signal)] before the first declaration, found 'allow'",
            ),
            (
                "#[allow(block_reset_signal)] block b(clk, rst) -> bool { rst }",
                "1:9: use #![allow(block_reset_signal)] at module scope, found 'block_reset_signal'",
            ),
            (
                "#![allow(other_signal)]",
                "1:10: expected 'block_reset_signal', found 'other_signal'",
            ),
        ] {
            assert_eq!(parse_module(source).unwrap_err(), diagnostic);
        }
    }

    #[test]
    fn define_before_use_attribute_requires_module_header() {
        for (source, expected) in [
            (
                "const X = u8:0;\n#![require_define_before_use]",
                "2:4: place #![require_define_before_use] before the first declaration, found 'require_define_before_use'",
            ),
            (
                "use lib;\n#![require_define_before_use]",
                "2:4: place #![require_define_before_use] before the first declaration, found 'require_define_before_use'",
            ),
            (
                "#[require_define_before_use] const X = u8:0;",
                "1:3: use #![require_define_before_use] at module scope, found 'require_define_before_use'",
            ),
            (
                "block b(clk) -> u8 { #![require_define_before_use] u8:0 }",
                "1:22: write #![...] at the top level of the BX file",
            ),
        ] {
            assert_eq!(parse_module(source).unwrap_err(), expected);
        }
    }

    #[test]
    fn define_before_use_attribute_preserves_call_syntax() -> Result<(), String> {
        let source = r#"
block before(clk) -> (u32, u8, u8) {
    (bit_count<1>(), zero!<2>(), map(u8:1, u8:2))
}
fn bit_count<N: u32>() -> u32 { N }
fn zero!<N: u32>() -> u8 { N as u8 }
fn map(x: u8, y: u8) -> u8 { x + y }
"#;
        let plain = parse_module(source)?;
        let ordered = parse_module(&format!("#![require_define_before_use]\n{source}"))?;
        assert_eq!(ordered.blocks[0].output, plain.blocks[0].output);
        Ok(())
    }

    #[test]
    fn warning_attributes_reject_unknown_names_and_misplaced_allowances() {
        for (source, diagnostic) in [
            (
                "#[require_block_timing] block b(clk) -> u8 { u8:0 }",
                "use #![require_block_timing] at module scope",
            ),
            (
                "block b(clk) -> u8 { #![require_block_timing] u8:0 }",
                "write #![...] at the top level of the BX file",
            ),
            (
                "#[allow(typo)] block b(clk) -> u8 { u8:0 }",
                "unknown BX warning in #[allow(...)], found 'typo'",
            ),
            (
                "#[allow()] block b(clk) -> u8 { u8:0 }",
                "expected a BX warning name",
            ),
            (
                "#[allow(combinational_block)] pub fn f() -> u8 { u8:0 }",
                "expected a block definition after #[allow(...)]",
            ),
            (
                "#[allow(useless_struct_splat, missing_block_timing)] const X = u8:0;",
                "expected a block definition after #[allow(...)]",
            ),
            (
                "#[allow(useless_struct_splat)] use lib;",
                "a use declaration cannot have a warning allowance",
            ),
            (
                "pub #[allow(combinational_block)] block b(clk) -> u8 { u8:0 }",
                "place a BX warning attribute before the declaration",
            ),
            (
                "block b(clk) -> u8 { #[allow(combinational_block)] u8:0 }",
                "place a BX warning attribute before the declaration",
            ),
        ] {
            let error = parse_module(source).unwrap_err();
            assert!(error.contains(diagnostic), "{error}");
        }
        let dslx = "pub #[allow(combinational_block)] fn f() {}";
        assert_eq!(
            crate::parse_dslx_outline(dslx).unwrap_err(),
            "1:5: expected a DSLX module declaration, found '#'"
        );
    }

    #[test]
    fn type_aliases_retain_visibility_order_and_rhs_syntax() -> Result<(), String> {
        let module = parse_module(
            r#"
const WIDTH = u32:4;
type Word!=uN[WIDTH + u32:1];
pub type Pair' = (Word!, lib::Lane)[2];
"#,
        )?;
        assert_eq!(module.declaration_order, ["WIDTH", "Word!", "Pair'"]);
        let word = &module.type_aliases[0];
        assert_eq!(word.name, "Word!");
        assert!(!word.public);
        assert!(matches!(&word.ty, Type::ParametricBits { width, .. }
            if matches!(width.as_ref(), Expr::Binary { op: BinaryOp::Add, .. })));
        assert_eq!(
            module.type_aliases[1],
            TypeAlias {
                location: Default::default(),
                name: "Pair'".into(),
                public: true,
                ty: Type::Array {
                    element: Box::new(Type::Tuple(vec![
                        Type::Named("Word!".into()),
                        Type::Named("lib::Lane".into()),
                    ])),
                    size: 2,
                },
            }
        );
        for malformed in [
            "type Word u8;",
            "type Word = ;",
            "type Word = u8",
            "pub type Word<T> = T;",
            "type Word<N:u32> = uN[N];",
            "type u8 = bool;",
            "fn local() { pub type Word = u8; }",
        ] {
            assert!(parse_module(malformed).is_err(), "{malformed}");
        }
        Ok(())
    }

    #[test]
    fn function_declaration_syntax_stays_in_its_lexical_scope() -> Result<(), String> {
        parse_module(
            r#"
fn f(x: u8) -> u8 {
    let Word = x;
    let y = { type Word = u4; const K = Word:3; K as u8 };
    Word + y
}
block b(clk, const: u8) -> u8 { const }
"#,
        )?;
        for source in [
            "fn f() { const _ = u8:3; }",
            "fn f() { const (a, b) = (u8:1, u8:2); }",
            "fn f() { let a = { type Word = u8; Word:3 }; Word:3 }",
            "fn f(x: u8) -> u8 { type _ = u8; let _ = x; x as _ }",
            "fn f() -> u8 { u8:uN[missing + u32:1]:3 }",
            "fn f() { type Word = u8; } block b(clk) -> u8 { Word:2 }",
            "const OUTER = { const INNER = u8:3; INNER };",
            "block b(clk) -> u8 { if true { type Word = u8; Word:2 } else { u8:0 } }",
            "block b(clk, xs: u8[2]) -> u8[2] { map(xs, |x| { const K = u8:3; x + K }) }",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
        Ok(())
    }

    #[test]
    fn module_constants_retain_types_visibility_names_and_declaration_order() -> Result<(), String>
    {
        let module = parse_module(
            r#"
const base!=u8:3;
fn read() -> u8 { base! }
pub const Pair': (u8, bool) = { let n!=read(); (n!, n! != base!) };
block top(clk, x:u8) -> bool { /* BX */ x!=Pair'.0 }
"#,
        )?;
        let byte = Type::Bits {
            signed: false,
            width: 8,
        };
        assert_eq!(module.declaration_order, ["base!", "read", "Pair'", "top"]);
        assert_eq!(
            module.constants[0],
            ConstDef {
                location: Default::default(),
                name: "base!".into(),
                public: false,
                ty: None,
                value: Expr::Literal {
                    ty: Some(byte.clone()),
                    text: "3".into()
                },
            }
        );
        let pair = &module.constants[1];
        assert_eq!(pair.name, "Pair'");
        assert!(pair.public);
        assert_eq!(pair.ty, Some(Type::Tuple(vec![byte, Type::Bool])));
        assert!(matches!(&pair.value, Expr::Scope { statements, .. } if statements.len() == 1));
        assert_eq!(module.functions[0].body, Expr::Name("base!".into()));
        assert!(matches!(
            &module.blocks[0].output,
            Expr::Binary {
                op: BinaryOp::Ne,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn constant_initializers_keep_dslx_lexical_rules_through_the_semicolon() -> Result<(), String> {
        parse_module(
            "const a = if true { u8:0 } else { u8:1 }; block const(clk, const:u8) -> bool { /* BX */ const!=u8:0 }",
        )?;
        for source in [
            "const (x, y) = (u8:0, u8:1);",
            "pub const fn = u8:1;",
            "const x: = u8:0;",
            "const x = ;",
            "const x = u8:0",
            "const x = if true { u8:0 } else { /* DSLX */ u8:1 };",
            "const x = (if true { u8:0 } else { u8:1 }) + { let a=u8:1; a!=u8:0 };",
            "const x = { reg r: u8; r };",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
        Ok(())
    }

    #[test]
    fn nonempty_ranges_require_ordered_literal_endpoints() -> Result<(), String> {
        for (source, expected) in [
            ("u32:0..u32:1", true),
            ("u32:0..u32:0", false),
            ("(u32:1)..(u32:0)", false),
            ("((u8:(1))..=(u8:1))", true),
            ("u8:255..=u8:255", true),
            ("0..1", true),
            ("0..0x1", false),
            ("s8:0x_ff..0b0", true),
            ("s8:-128..s8:0x80", false),
            ("s3:-7..s3:1", false),
            ("uN[1000000000]:0..uN[1000000000]:1", true),
            (
                "uN[96]:0x10000000000000000..uN[96]:0x10000000000000001",
                true,
            ),
            ("LIMIT..u32:1", false),
            ("u32:0..(u32:1+u32:2)", false),
            ("[u32:1]", false),
            ("", false),
        ] {
            let tokens = lex(source, Dialect::Dslx, None)?;
            assert_eq!(
                nonempty_literal_range(&tokens[..tokens.len() - 1]),
                expected,
                "{source}"
            );
        }
        Ok(())
    }

    #[test]
    fn callback_signatures_and_named_actuals_are_separate_from_data_arguments() -> Result<(), String>
    {
        let module = parse_module(
            r#"
block top(clk, x: u8[2]) -> u8 {
    transform<ops::step, ready, sink,>(x)[u32:0]
}
fn transform<F: fn(u8[2], (bool, u8)) -> u8[2], G: fn() -> bool, H: fn(u8),>(x: u8[2]) -> u8[2] {
    F(x, (G(), u8:1))
}
"#,
        )?;
        let formals = &module.functions[0].callback_params;
        assert_eq!(formals.len(), 3);
        assert_eq!(formals[0].name, "F");
        let byte = Type::Bits {
            signed: false,
            width: 8,
        };
        let array = Type::Array {
            element: Box::new(byte.clone()),
            size: 2,
        };
        assert_eq!(
            formals[0].params,
            [array.clone(), Type::Tuple(vec![Type::Bool, byte])]
        );
        assert_eq!(formals[0].result, array);
        assert_eq!(formals[1].name, "G");
        assert!(formals[1].params.is_empty());
        assert_eq!(formals[1].result, Type::Bool);
        assert_eq!(formals[2].result, Type::Tuple(Vec::new()));
        let Expr::Index { value, .. } = &module.blocks[0].output else {
            panic!("expected an index into the specialized result");
        };
        let Expr::ParametricCall {
            name,
            parametrics,
            args,
            ..
        } = value.as_ref()
        else {
            panic!("expected a callback-parametric call");
        };
        assert_eq!(name, "transform");
        assert_eq!(parametrics, &names(["ops::step", "ready", "sink"]));
        assert_eq!(args, &[Expr::Name("x".into())]);
        assert!(
            matches!(&module.functions[0].body, Expr::Call { name, args, .. } if name == "F" && args.len() == 2)
        );
        Ok(())
    }

    #[test]
    fn callback_arguments_preserve_comparisons_and_visible_zero_intrinsics() -> Result<(), String> {
        let module = parse_module(
            r#"
fn before() -> u8 { zero!<u8>() }
fn zero!<F: fn() -> u8>() -> u8 { F() }
fn get() -> u8 { u8:7 }
fn after() -> u8 { zero!<get>() }
fn cmp(x:u8, y:u8, z:u8, w:u8) -> (bool, bool) { (x < y, z > (w)) }
fn cmp_call(x:u8) -> bool { x < zero!<get>() }
use modname::K;
block cmp_import(clk, x: u8) -> (bool, bool) { (K < x + u8:1, x > (u8:0)) }
"#,
        )?;
        assert!(matches!(&module.functions[0].body, Expr::Zero { .. }));
        assert!(
            matches!(&module.functions[3].body, Expr::ParametricCall { name, parametrics, args, .. } if name == "zero!" && parametrics == &names(["get"]) && args.is_empty())
        );
        let Expr::Tuple(comparisons) = &module.functions[4].body else {
            panic!("expected a pair of comparisons");
        };
        assert!(matches!(
            &comparisons[..],
            [
                Expr::Binary {
                    op: BinaryOp::Lt,
                    ..
                },
                Expr::Binary {
                    op: BinaryOp::Gt,
                    ..
                }
            ]
        ));
        assert!(
            matches!(&module.functions[5].body, Expr::Binary { op: BinaryOp::Lt, right, .. } if matches!(right.as_ref(), Expr::ParametricCall { .. }))
        );
        assert!(matches!(&module.blocks[0].output, Expr::Tuple(pair) if pair.len() == 2));
        Ok(())
    }

    #[test]
    fn function_type_defaults_only_see_type_parameters_introduced_so_far() -> Result<(), String> {
        // A later type formal can shadow a typed builtin. In the preceding
        // default the builtin still parses with its own type-argument grammar.
        let module = parse_module(
            r#"
fn widths<F: fn(T) -> T, N: u32, T: type = uN[N], U: type = uN[bit_count<T>()], bit_count: type = U>()
    -> () { () }
"#,
        )?;
        let f = &module.functions[0];
        let declarations = &f.type_parametric_declarations;
        assert_eq!(
            declarations.iter().map(|t| t.index).collect::<Vec<_>>(),
            [2, 3, 4]
        );
        assert_eq!(f.callback_params[0].params, [Type::Named("T".into())]);
        let Some(Type::ParametricBits { width, .. }) = &declarations[1].default else {
            panic!("expected dependent width");
        };
        assert!(matches!(width.as_ref(), Expr::TypeBuiltin { name, .. } if name == "bit_count"));
        assert_eq!(declarations[2].default, Some(Type::Named("U".into())));
        assert!(parse_module("fn rejected<T = u8>(x:T) -> T { x }").is_err());
        // Even in a malformed header with two T's, the later type must not
        // make the earlier value look like a literal type in U's default.
        assert_eq!(
            parse_module("fn f<T: u32, U: type = uN[T:1], T: type = u32>() -> () { () }")
                .unwrap_err(),
            "1:28: expected ']', found ':'"
        );
        Ok(())
    }

    #[test]
    fn braced_struct_arguments_in_type_defaults_preserve_function_lexing() -> Result<(), String> {
        for args in ["{u32:1 + u32:2}, 1", "1, {u32:1 + u32:2}"] {
            let header = format!(
                "struct Cell<N:u32, M:u32> {{ x:uN[N][M] }}\nfn f<T:type=Cell<{args}>>() -> u3 {{"
            );
            // DSLX lexes the bang as part of the identifier before '='.
            parse_module(&format!("{header}\n    let a!=u3:2; a!\n}}"))?;
            assert_eq!(
                parse_module(&format!("{header}\n    /* comment */ u3:2\n}}")).unwrap_err(),
                "3:5: use a // comment in a function"
            );
        }
        Ok(())
    }

    #[test]
    fn function_type_parameters_are_visible_in_signatures_defaults_and_bodies() -> Result<(), String>
    {
        let module = parse_module(
            r#"
fn combine<A, F: fn(A, B) -> R, B: type, N: R = { R:0 }, R>(x: A, y: B) -> R {
    let result: R = F(x, y);
    match result { R:0 => zero!<R>(), _ => result }
}
fn apply(x:u8,y:u16)->u32 { combine<add, u32:1>(x, y) }
fn plain<T>(x: T) -> T { x }
fn compare(x:u8, y:u8)->(bool,bool) { (plain < x, y > (x)) }
"#,
        )?;
        let f = &module.functions[0];
        let r = Type::Named("R".into());
        assert_eq!(f.type_params, ["A", "B", "R"]);
        assert_eq!(
            f.type_parametric_declarations
                .iter()
                .map(|p| p.index)
                .collect::<Vec<_>>(),
            [0, 2, 4]
        );
        assert!(f.has_inferred_parametrics());
        assert_eq!(
            f.callback_params[0].params,
            [Type::Named("A".into()), Type::Named("B".into())]
        );
        assert_eq!(f.callback_params[0].result, r);
        assert_eq!(f.value_parametrics[0].index, 1);
        assert_eq!(
            f.value_parametrics[0].default,
            Some(Expr::Literal {
                ty: Some(r.clone()),
                text: "0".into()
            })
        );
        let Expr::Scope { statements, result } = &f.body else {
            panic!("expected local let");
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected local let");
        };
        assert_eq!(binding.ty.as_ref(), Some(&r));
        let Expr::Match { arms, .. } = result.as_ref() else {
            panic!("expected match on the result");
        };
        assert_eq!(
            arms[0].patterns,
            [MatchPattern::Literal(
                f.value_parametrics[0].default.clone().unwrap()
            )]
        );
        assert_eq!(
            arms[0].value,
            Expr::Zero {
                site: Default::default(),
                ty: r
            }
        );
        assert!(
            matches!(&module.functions[1].body, Expr::ParametricCall { parametrics, .. } if parametrics.len() == 2)
        );
        assert!(
            matches!(&module.functions[3].body, Expr::Tuple(pair) if matches!(&pair[..], [
                Expr::Binary { op: BinaryOp::Lt, .. }, Expr::Binary { op: BinaryOp::Gt, .. }
            ]))
        );
        assert!(parse_module("fn f<T>(x:T)->T{x} fn g()->u8{T:0}").is_err());
        Ok(())
    }

    #[test]
    fn value_parametrics_retain_order_defaults_and_dependent_types() -> Result<(), String> {
        let module = parse_module(
            r#"
fn transform<N:u32, F:fn(uN[N])->sN[N], S:bool={false}, M:u32={N + u32:1}>
    (xs: (bits[N], xN[S][M])[N + M]) -> xN[S][M] {
    let init: sN[M] = sN[M]:-1;
    init as xN[S][M]
}
fn concrete(x:uN[8][4])->sN[8] { x[u32:0] as s8 }
"#,
        )?;
        let f = &module.functions[0];
        assert_eq!(
            f.value_parametrics
                .iter()
                .map(|p| p.index)
                .collect::<Vec<_>>(),
            [0, 2, 3]
        );
        assert_eq!(
            f.parametric_bindings()
                .map(|p| match p {
                    crate::ast::FunctionParametricRef::Value(v) => v.name.as_str(),
                    crate::ast::FunctionParametricRef::Callback(c) => c.name.as_str(),
                })
                .collect::<Vec<_>>(),
            ["N", "F", "S", "M"]
        );
        assert_eq!(f.value_parametrics[1].default, Some(Expr::Bool(false)));
        assert!(matches!(
            f.value_parametrics[2].default,
            Some(Expr::Binary {
                op: BinaryOp::Add,
                ..
            })
        ));
        let Type::ParametricArray { element, size } = &f.params[0].ty else {
            panic!("expected a dependent array dimension");
        };
        assert!(matches!(
            size.as_ref(),
            Expr::Binary {
                op: BinaryOp::Add,
                ..
            }
        ));
        assert!(matches!(element.as_ref(), Type::Tuple(fields) if fields[1] == f.result));
        assert!(matches!(&f.result, Type::ParametricBits { signed, width }
            if signed.as_ref() == &Expr::Name("S".into()) && width.as_ref() == &Expr::Name("M".into())));
        let Expr::Scope { statements, result } = &f.body else {
            panic!("expected a binding for the dependent literal");
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected local let");
        };
        assert!(
            matches!(&binding.value, Expr::Literal { ty, text } if ty == &binding.ty && text == "-1")
        );
        assert!(matches!(result.as_ref(), Expr::Cast { ty, .. } if *ty == f.result));
        assert!(matches!(
            module.functions[1].params[0].ty,
            Type::Array { size: 4, .. }
        ));
        let self_binding = parse_module("fn f<self:u32>(x:uN[self])->uN[self]{x}")?;
        assert_eq!(self_binding.functions[0].value_parametrics[0].name, "self");
        assert!(parse_module("fn f<N:u32={8}>(x:u8)->u8 { /* still DSLX */ x }").is_err());
        let out_of_scope = parse_module(
            "fn f<N:u32>(x:uN[N])->uN[N] {x} block bad(clk,x:uN[N + 1])->u8{x as u8}",
        )?;
        assert!(crate::check_module(&out_of_scope).is_err());
        Ok(())
    }

    #[test]
    fn module_constants_in_block_and_function_dimensions_retain_their_names() -> Result<(), String>
    {
        let module = parse_module(
            r#"
use sizes;
const WORDS = u32:2;
fn pass(xs: (sN[sizes::WIDTH], bool)[WORDS]) -> (sN[sizes::WIDTH], bool)[WORDS] { xs }
block wires(clk, xs: (sN[sizes::WIDTH], bool)[WORDS]) -> (sN[sizes::WIDTH], bool)[WORDS] { xs }
"#,
        )?;
        let expected = Type::ParametricArray {
            element: Box::new(Type::Tuple(vec![
                Type::ParametricBits {
                    signed: Box::new(Expr::Bool(true)),
                    width: Box::new(Expr::Name("sizes::WIDTH".into())),
                },
                Type::Bool,
            ])),
            size: Box::new(Expr::Name("WORDS".into())),
        };
        let function = &module.functions[0];
        let block = &module.blocks[0];
        for annotation in [
            &function.params[0].ty,
            &function.result,
            &block.params[0].ty,
            &block.result,
        ] {
            assert_eq!(annotation, &expected);
        }
        for ty in [
            "xN[sizes::SIGNED][8]",
            "xN[true][WORDS]",
            "uN[self]",
            "u8[sizes::_]",
        ] {
            parse_module(&format!("fn pass(x:{ty})->{ty} {{ x }}"))?;
        }
        for (ty, message) in [
            ("u8[_]", "wildcard pattern"),
            ("uN[sizes::self]", "expected an identifier after '::'"),
        ] {
            for source in [
                format!("struct Bus {{ words: {ty} }}"),
                format!("fn f<F: fn({ty}) -> u8>(x: {ty}) -> u8 {{ F(x) }}"),
            ] {
                let error = parse_module(&source).unwrap_err();
                assert!(error.contains(message), "{source}\n{error}");
            }
        }
        for ty in ["u8[WORDS + 1]", "uN[WORDS * 2]", "xN[!SIGNED][WORDS]"] {
            let module = parse_module(&format!(
                "const WORDS = u32:3; const SIGNED = false; fn pass(x:{ty})->{ty} {{ x }}"
            ))?;
            crate::check_module(&module)?;
        }
        Ok(())
    }

    #[test]
    fn empty_parametrics_use_the_same_call_grammar_as_omission() -> Result<(), String> {
        let module = parse_module(
            r#"
fn plain(xs: u8[2]) -> u8 { fold(xs, id(u8:0), add) }
fn empty(xs: u8[2]) -> u8 { fold<>(xs, id<>(u8:0), add<>) }
fn qualified(xs: u8[2]) -> u8 { fold::<>(xs, id::<>(u8:0), add::<>) }
"#,
        )?;
        let [plain, empty, qualified] = module.functions.as_slice() else {
            panic!("expected three call spellings");
        };
        assert_eq!(plain.body, empty.body);
        assert_eq!(plain.body, qualified.body);
        Ok(())
    }

    #[test]
    fn explicit_parametric_arguments_keep_expressions_and_nested_delimiters() -> Result<(), String>
    {
        let module = parse_module(
            r#"
use lib;
fn f<N:u32>(x:uN[N])->uN[N] { x }
fn g(x:u8)->u8 {
    lib::apply<{if true { f<8,>(x) } else { x }}, u32:8, true, lib::Enum::Member,>(f<>(x))
}
"#,
        )?;
        let Expr::ParametricCall {
            parametrics, args, ..
        } = &module.functions[1].body
        else {
            panic!("expected explicit parametric arguments");
        };
        assert!(matches!(parametrics.as_slice(), [
            Expr::If { then_value, .. }, Expr::Literal { ty: Some(Type::Bits { width: 32, .. }), text },
            Expr::Bool(true), Expr::Name(name),
        ] if matches!(then_value.as_ref(), Expr::ParametricCall { parametrics, .. } if parametrics.len() == 1)
          && text == "8" && name == "lib::Enum::Member"));
        assert!(matches!(args.as_slice(), [Expr::Call { name, .. }] if name == "f"));
        Ok(())
    }

    #[test]
    fn concrete_struct_arguments_parse_in_aggregate_types_and_constructors() -> Result<(), String> {
        let module = parse_module(
            r#"
use packets::Packet;
fn build(x: u8) -> packets::Packet<0x_f_f, 0b1_0> {
    packets::Packet<255, 2> { x }
}
block stage<F: fn(u8) -> Packet<2>>(clk, xs: (Packet<2>, bool)[3]) -> Packet<2> {
    let empty:Packet<2>=zero!<Packet<2>>();
    if (Packet<2> { valid: true }).valid { empty } else { xs[u32:0].0 }
}
"#,
        )?;
        let qualified = Type::ParametricStruct {
            name: "packets::Packet".into(),
            args: vec![
                Expr::Literal {
                    ty: None,
                    text: "0xff".into(),
                },
                Expr::Literal {
                    ty: None,
                    text: "0b10".into(),
                },
            ],
        };
        let packet = Type::Applied {
            name: "Packet".into(),
            args: vec![2],
        };
        let build = &module.functions[0];
        assert_eq!(build.result, qualified);
        assert_eq!(
            build.body,
            Expr::AppliedStruct {
                name: "packets::Packet".into(),
                args: vec![255, 2],
                fields: vec![("x".into(), Expr::Name("x".into()))],
                base: None,
            }
        );
        let stage = &module.blocks[0];
        assert_eq!(stage.callback_params[0].result, packet);
        assert_eq!(stage.result, packet);
        assert_eq!(
            stage.params[0].ty,
            Type::Array {
                element: Box::new(Type::Tuple(vec![packet.clone(), Type::Bool])),
                size: 3,
            }
        );
        assert!(
            matches!(&stage.statements[..], [Stmt::Let { ty: Some(ty), value: Expr::Zero { ty: zero_ty, .. }, .. }] if ty == &packet && zero_ty == &packet)
        );
        let Expr::If { condition, .. } = &stage.output else {
            panic!("expected conditional block output");
        };
        assert!(
            matches!(condition.as_ref(), Expr::Field { value, .. } if matches!(value.as_ref(), Expr::AppliedStruct { .. }))
        );
        Ok(())
    }

    #[test]
    fn native_struct_parametrics_preserve_defaults_and_dependent_fields() -> Result<(), String> {
        let module = parse_module(
            r#"
pub struct Packet<N: u32, M: u32 = {N + u32:1},> {
    data: uN[N], nested: Other<M>, array: u8[M + u32:1],
}
fn wrap<N: u32>(data: uN[N], nested: Other<{N + u32:1}>) -> Packet<N> {
    Packet<N, {N + u32:1}> { data, nested, array: zero!<u8[N + u32:2]>() }
}
"#,
        )?;
        let definition = &module.structs[0];
        assert!(definition.public);
        assert!(matches!(&definition.value_parametrics[..], [
            ParametricBinding { name: n, index: 0, default: None, .. },
            ParametricBinding { name: m, index: 1, default: Some(Expr::Binary { op: BinaryOp::Add, .. }), .. },
        ] if n == "N" && m == "M"));
        assert!(
            matches!(&definition.fields[0].ty, Type::ParametricBits { width, .. }
            if width.as_ref() == &Expr::Name("N".into()))
        );
        assert_eq!(
            definition.fields[1].ty,
            Type::ParametricStruct {
                name: "Other".into(),
                args: vec![Expr::Name("M".into())],
            }
        );
        assert!(
            matches!(&definition.fields[2].ty, Type::ParametricArray { size, .. }
            if matches!(size.as_ref(), Expr::Binary { op: BinaryOp::Add, .. }))
        );
        let wrap = &module.functions[0];
        assert_eq!(
            wrap.result,
            Type::ParametricStruct {
                name: "Packet".into(),
                args: vec![Expr::Name("N".into())],
            }
        );
        assert!(
            matches!(&wrap.body, Expr::ParametricStruct { name, args, fields, base: None }
            if name == "Packet"
                && matches!(&args[..], [Expr::Name(n), Expr::Binary { op: BinaryOp::Add, .. }] if n == "N")
                && fields.len() == 3)
        );
        Ok(())
    }

    #[test]
    fn struct_arguments_preserve_expression_operators_and_delimiters() -> Result<(), String> {
        let module = parse_module(
            r#"
block compare<T>(clk, x: T, y: T) -> (bool, bool) {
    (x as T < WIDTH, 2 > (y >> u32:1))
}
block choose(clk, xs: u8[2]) -> u8[2] {
    let ys = map(Packet<2,3> { xs }.xs, |v| v);
    let zs = map(zero!<Packet<u32:2,{N + u32:1}>>().xs, |v| v);
    match (u8:1) + Packet<N,M> { tag: u8:0 }.tag { 0 => ys, _ => zs }
}
"#,
        )?;
        let Expr::Tuple(pair) = &module.blocks[0].output else {
            panic!("expected a pair of comparisons");
        };
        assert!(
            matches!(&pair[0], Expr::Binary { op: BinaryOp::Lt, left, .. } if matches!(left.as_ref(), Expr::Cast { ty: Type::Named(name), .. } if name == "T"))
        );
        assert!(
            matches!(&pair[1], Expr::Binary { op: BinaryOp::Gt, right, .. } if matches!(right.as_ref(), Expr::Binary { op: BinaryOp::Shr, .. }))
        );
        let choose = &module.blocks[1];
        assert!(matches!(
            &choose.statements[..],
            [
                Stmt::Let {
                    value: Expr::Map(_),
                    ..
                },
                Stmt::Let {
                    value: Expr::Map(_),
                    ..
                }
            ]
        ));
        assert!(matches!(&choose.output, Expr::Match { .. }));
        Ok(())
    }

    #[test]
    fn concrete_struct_lookahead_preserves_separate_comparisons() -> Result<(), String> {
        let module = parse_module(
            r#"
use packets::Packet;
fn compare(Packet:u32, y:u32) -> (bool,bool) {
    (Packet < u32:1, u32:2 > (y))
}
fn both(a:bool, b:bool) -> bool { a && b }
fn call(x:u32, y:u32) -> bool {
    let Packet = x;
    both(Packet < 1, 2 > (y))
}
extern fn match(x:u32) -> u32;
block classify(clk, x:u32, y:u32) -> (bool,bool) {
    (match(x) < 2, 3 > match y { _ => u32:1 })
}
"#,
        )?;
        let Expr::Tuple(pair) = &module.functions[0].body else {
            panic!("expected a pair of comparisons");
        };
        let Expr::Scope { result, .. } = &module.functions[2].body else {
            panic!("expected a shadowing binding");
        };
        let Expr::Call { args, .. } = result.as_ref() else {
            panic!("expected a call with two comparisons");
        };
        let Expr::Tuple(dispatch) = &module.blocks[0].output else {
            panic!("expected the legacy call and a match in separate comparisons");
        };
        for values in [pair, args, dispatch] {
            assert!(matches!(
                &values[..],
                [
                    Expr::Binary {
                        op: BinaryOp::Lt,
                        ..
                    },
                    Expr::Binary {
                        op: BinaryOp::Gt,
                        ..
                    }
                ]
            ));
        }
        Ok(())
    }

    #[test]
    fn symbolic_constructor_lookahead_respects_known_values() -> Result<(), String> {
        for (declarations, head) in [("", "a"), ("const LIMIT = u32:7;", "LIMIT")] {
            let signature = "fn compare(a: u32, b: u32, c: u32) -> (bool, bool)";
            let missing_parens =
                format!("{declarations} {signature} {{ ({head} < b, b > {{ c }}) }}");
            assert!(parse_module(&missing_parens).is_err(), "{missing_parens}");
            let valid = format!("{declarations} {signature} {{ ({head} < b, b > ({{ c }})) }}");
            let module = parse_module(&valid)?;
            assert!(matches!(&module.functions[0].body, Expr::Tuple(fields)
                if matches!(&fields[..], [Expr::Binary { op: BinaryOp::Lt, .. }, Expr::Binary { op: BinaryOp::Gt, .. }])));
        }

        let source = r#"
use packets;
use packets::Packet;
struct Local<W: u32> { data: uN[W] }
fn make<W: u32>(data: uN[W]) -> (Local<W>, Packet<W>, packets::Packet<W>) {
    (Local<W> { data }, Packet<W> { data }, packets::Packet<W> { data })
}
"#;
        let module = parse_with_imports(source, &BTreeMap::new(), &BTreeMap::new(), false)?;
        assert!(matches!(&module.functions[0].body, Expr::Tuple(fields)
            if fields.len() == 3 && fields.iter().all(|field| matches!(field, Expr::ParametricStruct { .. }))));
        Ok(())
    }

    #[test]
    fn turbofish_preserves_struct_types_constructors_and_intrinsics() -> Result<(), String> {
        let module = parse_module(
            r#"
use wire;
struct Packet<N: u32> { data: uN[N] }
fn wrap<N: u32>(data: uN[N]) -> (Packet::<N>, wire::Packet::<N>) {
    (Packet::<N> { data }, wire::Packet::<{N + u32:0}> { data })
}
fn empty() -> Packet::<> { zero!::<Packet::<>>() }
fn width() -> u32 { bit_count::<uN[8]>() }
"#,
        )?;
        let wrap = &module.functions[0];
        assert!(
            matches!(&wrap.result, Type::Tuple(types) if matches!(&types[..], [
            Type::ParametricStruct { name: local, .. },
            Type::ParametricStruct { name: qualified, .. },
        ] if local == "Packet" && qualified == "wire::Packet"))
        );
        assert!(
            matches!(&wrap.body, Expr::Tuple(fields) if matches!(&fields[..], [
            Expr::ParametricStruct { name: local, .. },
            Expr::ParametricStruct { name: qualified, args, .. },
        ] if local == "Packet" && qualified == "wire::Packet" && matches!(&args[..], [Expr::Binary { op: BinaryOp::Add, .. }])))
        );
        assert!(
            matches!(&module.functions[1].body, Expr::Zero { ty: Type::Applied { name, args }, .. }
            if name == "Packet" && args.is_empty())
        );
        assert!(
            matches!(&module.functions[2].body, Expr::TypeBuiltin { name, .. }
            if name == "bit_count")
        );
        Ok(())
    }

    #[test]
    fn struct_type_arguments_parse_nested_applications_and_constructors() -> Result<(), String> {
        let module = parse_module(
            r#"
struct FlowOut<T: type> { pop_valid: bool, pop_data: T }
struct Pair<A, B> { first: A, second: B }
fn compare(x: u8) -> bool {
    FlowOut<Pair<u8, u8>> { pop_valid: true, pop_data: Pair { first: x, second: x } }.pop_data.first < x
}
block stage<T>(clk, x: T) -> (FlowOut<Pair<T[2], (bool, u8)>>, Pair::<T, u8>) {
    (FlowOut<Pair<T[2], (bool, u8)>> { pop_valid: true, pop_data: x },
     Pair::<T, u8> { first: x, second: u8:0 })
}
"#,
        )?;
        assert_eq!(module.structs[0].type_params, ["T"]);
        assert_eq!(module.structs[1].type_params, ["A", "B"]);
        assert!(matches!(
            &module.functions[0].body,
            Expr::Binary {
                op: BinaryOp::Lt,
                ..
            }
        ));
        let expected = [
            Type::TypeApplied {
                name: "FlowOut".into(),
                args: vec![Type::TypeApplied {
                    name: "Pair".into(),
                    args: vec![
                        Type::Array {
                            element: Box::new(Type::Named("T".into())),
                            size: 2,
                        },
                        Type::Tuple(vec![
                            Type::Bool,
                            Type::Bits {
                                signed: false,
                                width: 8,
                            },
                        ]),
                    ],
                }],
            },
            Type::TypeApplied {
                name: "Pair".into(),
                args: vec![
                    Type::Named("T".into()),
                    Type::Bits {
                        signed: false,
                        width: 8,
                    },
                ],
            },
        ];
        let block = &module.blocks[0];
        assert_eq!(block.result, Type::Tuple(expected.to_vec()));
        let Expr::Tuple(values) = &block.output else {
            panic!("expected a pair of constructors");
        };
        for (value, expected) in values.iter().zip(expected) {
            assert!(matches!((value, expected), (
                Expr::TypeAppliedStruct { name, args, .. },
                Type::TypeApplied { name: expected_name, args: expected_args }
            ) if name == &expected_name && args == &expected_args));
        }
        Ok(())
    }

    #[test]
    fn struct_type_lookahead_respects_local_value_shadowing() -> Result<(), String> {
        let mut parser = Parser::new("struct Wrap<T> { payload: T } Wrap < x", false)?;
        let angle = parser
            .tokens
            .iter()
            .rposition(|token| token.text == "<")
            .unwrap();
        assert!(parser.type_struct_before(angle));
        parser.bind_local_value("Wrap");
        assert!(!parser.type_struct_before(angle));
        Ok(())
    }

    #[test]
    fn struct_argument_lookahead_uses_bx_formal_names() -> Result<(), String> {
        let module = parse_module(
            r#"
struct Box<trait> { data: trait }
struct Row<Self, mut: u32> { data: Self[mut] }
#[allow(combinational_block)]
pub block sample(a: Box<u8>, b: Row<u16, 2>) -> (u8, u16) {
    (a.data, b.data[u32:0])
}
"#,
        )?;
        crate::check_module(&module)?;
        Ok(())
    }

    #[test]
    fn imported_struct_type_parameters_are_disambiguated() -> Result<(), String> {
        let module = parse_with_imports(
            r#"
use library;
use library::FlowOut;
fn wrap<T>(x: T) -> (FlowOut<T>, library::FlowOut<(T, u8)>) {
    (FlowOut<T> { pop_data: x }, library::FlowOut::<(T, u8)> { pop_data: (x, u8:0) })
}
"#,
            &BTreeMap::new(),
            &BTreeMap::from([
                ("FlowOut".into(), vec![StructParametricKind::Type]),
                ("library::FlowOut".into(), vec![StructParametricKind::Type]),
            ]),
            false,
        )?;
        let function = &module.functions[0];
        assert!(matches!(&function.result, Type::Tuple(types)
            if matches!(&types[..], [Type::TypeApplied { name: local, .. }, Type::TypeApplied { name: qualified, .. }]
                if local == "FlowOut" && qualified == "library::FlowOut")));
        assert!(matches!(&function.body, Expr::Tuple(values)
            if matches!(&values[..], [Expr::TypeAppliedStruct { name: local, .. }, Expr::TypeAppliedStruct { name: qualified, .. }]
                if local == "FlowOut" && qualified == "library::FlowOut")));
        Ok(())
    }

    #[test]
    fn mixed_struct_arguments_follow_the_declaration_order() -> Result<(), String> {
        let module = parse_module(
            r#"
block wrap(clk, x: Outer<(bool, u8), 4>) -> Mixed::<1, Outer<(bool, u8), 4>, {u32:1 + u32:1}> {
    Mixed<1, Outer<(bool, u8), 4>, {u32:1 + u32:1}> { field: x }
}
struct Outer<T, L: u32> { value: T[L] }
struct Mixed<N: u32, T: type, M: u32 = {N}> { field: T }
"#,
        )?;
        let mixed = &module.structs[1];
        assert_eq!(mixed.type_params, ["T"]);
        assert!(matches!(&mixed.value_parametrics[..], [
            ParametricBinding { name: n, index: 0, default: None, .. },
            ParametricBinding { name: m, index: 2, default: Some(Expr::Name(default)), .. },
        ] if n == "N" && m == "M" && default == n));
        assert_eq!(
            mixed
                .parametric_bindings()
                .map(|p| p.kind())
                .collect::<Vec<_>>(),
            [
                StructParametricKind::Value,
                StructParametricKind::Type,
                StructParametricKind::Value
            ]
        );
        let block = &module.blocks[0];
        let Type::MixedApplied { name, args } = &block.result else {
            panic!("expected a mixed struct result annotation");
        };
        assert_eq!(name, "Mixed");
        assert!(matches!(&args[..], [
            StructArgument::Value(Expr::Literal { ty: None, text }),
            StructArgument::Type(inner),
            StructArgument::Value(Expr::Binary { op: BinaryOp::Add, .. }),
        ] if text == "1" && inner == &block.params[0].ty));
        assert!(
            matches!(&block.output, Expr::MixedAppliedStruct { name: ctor, args: actual, .. }
            if ctor == name && actual == args)
        );
        Ok(())
    }

    #[test]
    fn mixed_struct_prefixes_use_the_imported_formal_kinds() -> Result<(), String> {
        let module = parse_with_imports(
            r#"
use library;
fn wrap<T>(value: T) -> library::Row::<T, 2> { library::Row<T> { value } }
fn empty<T>(value: T) -> library::Row<T, 2> { library::Row::<> { value } }
"#,
            &BTreeMap::new(),
            &BTreeMap::from([(
                "library::Row".into(),
                vec![StructParametricKind::Type, StructParametricKind::Value],
            )]),
            false,
        )?;
        assert!(
            matches!(&module.functions[0].body, Expr::MixedAppliedStruct { args, .. }
            if args == &[StructArgument::Type(Type::Named("T".into()))])
        );
        assert!(
            matches!(&module.functions[1].body, Expr::MixedAppliedStruct { args, .. }
            if args.is_empty())
        );
        Ok(())
    }

    #[test]
    fn mixed_structs_reject_arguments_outside_the_formal_grammar() {
        for args in ["3, u8", "u8, u32", "u8, 1 + 1", "u8, _", "u8, 1, bool"] {
            let source = format!("struct Row<T, N: u32> {{ value: T[N] }} type Bad = Row<{args}>;");
            assert!(parse_module(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn turbofish_disambiguates_calls_and_named_map_callbacks() -> Result<(), String> {
        let module = parse_with_imports(
            r#"
use wire;
fn apply(x: u8) -> (u8, u8) { (local::<u8:3, true>(x), wire::apply::<u8:3, true>(x)) }
block sample(clk, xs: u8[2]) -> (u8[2], u8[2]) {
    let ys = map(Packet::<2,3> { xs }.xs, |v| v);
    (map(ys, local::<u8:3, true>), map(ys, wire::apply::<u8:3, true>))
}
"#,
            &BTreeMap::new(),
            &BTreeMap::new(),
            false,
        )?;
        let Expr::Tuple(calls) = &module.functions[0].body else {
            panic!("expected two calls");
        };
        let Expr::Tuple(maps) = &module.blocks[0].output else {
            panic!("expected two maps");
        };
        for ((call, map), expected) in calls.iter().zip(maps).zip(["local", "wire::apply"]) {
            assert!(
                matches!(call, Expr::ParametricCall { name, parametrics, args, .. }
                if name == expected && parametrics.len() == 2 && args.len() == 1)
            );
            assert!(matches!(map, Expr::NamedMap { callback, parametrics, .. }
                if callback == expected && parametrics.len() == 2));
        }
        assert!(matches!(
            &module.blocks[0].statements[0],
            Stmt::Let {
                value: Expr::Map(_),
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn map_lambda_accepts_mixed_angle_spellings_in_zero_type() -> Result<(), String> {
        for zero in [
            "zero!<S<2,3>>()",
            "zero!<S::<2,3>>()",
            "zero!::<S<2,3>>()",
            "zero!::<S::<2,3>>()",
        ] {
            let source = format!(
                r#"
struct S<N: u32, M: u32> {{ data: u8[N], tag: uN[M] }}
block sample(clk) -> u8[2] {{ map({zero}.data, |x| x) }}
"#,
            );
            let module = parse_module(&source).map_err(|error| format!("{zero}: {error}"))?;
            let Expr::Map(mapped) = &module.blocks[0].output else {
                panic!("expected a map lambda for {zero}");
            };
            assert!(
                matches!(&mapped.iterable, ForIterable::Array(Expr::Field { value, name: field })
                if field.name == "data" && matches!(value.as_ref(), Expr::Zero { ty: Type::Applied { name, args }, .. }
                    if name == "S" && args == &[2, 3]))
            );
        }
        Ok(())
    }

    #[test]
    fn struct_arguments_preserve_literal_types_and_arbitrary_widths() -> Result<(), String> {
        let module = parse_module(
            r#"
enum Mode: u8 { FIRST = 0, SECOND = 1 }
struct Tagged<S: bool, W: u8, I: s8, D: u32, X: uN[96], M: Mode> { data: xN[S][W] }
fn tag(data: s5) -> Tagged<true, u8:5, -1, u32:5, 4294967296, Mode::SECOND> {
    Tagged<true, u8:5, -1, u32:5, 4294967296, Mode::SECOND> { data }
}
struct Aggregates<T: (u8, bool), A: u8[2], R: Tagged<false, 5, 0, 5, 0, Mode::FIRST>> { v: u8 }
"#,
        )?;
        let value_types: Vec<_> = module.structs[0]
            .value_parametrics
            .iter()
            .map(|formal| &formal.ty)
            .collect();
        assert!(matches!(&value_types[..], [
            Type::Bool,
            Type::Bits { signed: false, width: 8 },
            Type::Bits { signed: true, width: 8 },
            Type::Bits { signed: false, width: 32 },
            Type::Bits { signed: false, width: 96 },
            Type::Named(name),
        ] if name == "Mode"));
        let function = &module.functions[0];
        let Type::ParametricStruct { args, .. } = &function.result else {
            panic!("expected value arguments in the result type");
        };
        assert!(matches!(&args[..], [
            Expr::Bool(true),
            Expr::Literal { ty: Some(Type::Bits { signed: false, width: 8 }), text: width },
            Expr::Literal { ty: None, text: negative },
            Expr::Literal { ty: Some(Type::Bits { signed: false, width: 32 }), text: dimension },
            Expr::Literal { ty: None, text: wide },
            Expr::Name(member),
        ] if width == "5" && negative == "-1" && dimension == "5" && wide == "4294967296" && member == "Mode::SECOND"));
        assert!(
            matches!(&function.body, Expr::ParametricStruct { args: actual, .. } if actual == args)
        );
        assert!(matches!(
            &module.structs[1].value_parametrics[..],
            [
                ParametricBinding {
                    ty: Type::Tuple(_),
                    ..
                },
                ParametricBinding {
                    ty: Type::Array { .. },
                    ..
                },
                ParametricBinding {
                    ty: Type::ParametricStruct { .. },
                    ..
                },
            ]
        ));
        Ok(())
    }

    #[test]
    fn unbraced_struct_arguments_require_names_or_literals() {
        for arguments in ["0b2", "00", "1+2", "N+2", "_", "u32", "2,,3"] {
            for source in [
                format!("fn f(x: Packet<{arguments}>) {{ }}"),
                format!("fn f() {{ Packet<{arguments}> {{ x: u8:0 }} }}"),
            ] {
                assert!(parse_module(&source).is_err(), "{source}");
            }
        }
        assert!(parse_module("fn f(x: Packet<u32:0xffff_ffff>) { }").is_ok());
        assert!(
            parse_module("fn f() -> bool { if Packet<2> { v: true }.v { true } else { false } }")
                .is_err()
        );
    }

    #[test]
    fn empty_struct_arguments_preserve_the_request_for_dslx_defaults() -> Result<(), String> {
        let module = parse_module("fn f() -> Packet<> { Packet<> { x: zero!<Tag<>>() } }")?;
        assert_eq!(
            module.functions[0].result,
            Type::Applied {
                name: "Packet".into(),
                args: vec![]
            }
        );
        assert_eq!(
            module.functions[0].body,
            Expr::AppliedStruct {
                name: "Packet".into(),
                args: vec![],
                fields: vec![(
                    "x".into(),
                    Expr::Zero {
                        site: Default::default(),
                        ty: Type::Applied {
                            name: "Tag".into(),
                            args: vec![]
                        }
                    }
                )],
                base: None,
            }
        );
        Ok(())
    }

    #[test]
    fn callback_separators_respect_lexical_shadowing_and_enclosing_expressions()
    -> Result<(), String> {
        let module = parse_module(
            r#"
fn compose<F:fn(u8)->u8, G:fn(u8)->u8>(x:u8)->u8 { F(G(x)) }
fn pair(compose:u8, x:u8, y:u8, z:u8)->(bool, bool) { (compose < x, y > (z)) }
fn id(x:u8)->u8 { x }
fn shadow(x:u8, y:u8, z:u8)->u8 {
    let (_, _) = { let compose = x; (compose < x, y > (z)) };
    compose<id,id>(x)
}
fn compose_arrays<F:fn(u8[2])->u8[2], G:fn(u8[2])->u8[2]>(xs:u8[2])->u8[2] { F(G(xs)) }
fn array_id(xs:u8[2])->u8[2] { xs }
block wrapped(clk, xs:u8[2])->u8[2] {
    let words = map(compose_arrays<array_id,array_id>(xs), |v| v);
    match (u8:0) + compose<id,id>(xs[u32:0]) { u8:0 => words, _ => xs }
}
"#,
        )?;
        let Expr::Tuple(pair) = &module.functions[1].body else {
            panic!("expected tuple with two comparisons");
        };
        assert!(matches!(
            &pair[..],
            [
                Expr::Binary {
                    op: BinaryOp::Lt,
                    ..
                },
                Expr::Binary {
                    op: BinaryOp::Gt,
                    ..
                }
            ]
        ));
        let Expr::Scope { statements, result } = &module.functions[3].body else {
            panic!("expected nested binding");
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected local let");
        };
        assert!(
            matches!(&binding.value, Expr::Scope { result, .. } if matches!(result.as_ref(), Expr::Tuple(pair) if pair.len() == 2))
        );
        assert!(
            matches!(result.as_ref(), Expr::ParametricCall { parametrics, .. } if parametrics == &names(["id", "id"]))
        );
        assert!(
            matches!(&module.blocks[0].statements[0], Stmt::Let { value: Expr::Map(map), .. } if matches!(&map.iterable, ForIterable::Array(Expr::ParametricCall { .. })))
        );
        assert!(matches!(&module.blocks[0].output, Expr::Match { .. }));
        Ok(())
    }

    #[test]
    fn imported_template_hints_disambiguate_callback_lists_and_constant_comparisons()
    -> Result<(), String> {
        let source = r#"
extern fn hardware::use(x:u8) -> u8;
use ip::helpers as lib;
use other::{apply, K};
fn invoke(x: u8) -> u8 { lib::compose<left,right>(apply<left,right>(x)) }
fn compare(a:u8, b:u8, x:u8) -> (bool,bool) { (lib::K<a,b>(x)) }
fn compare_member(a:u8, b:u8, x:u8) -> (bool,bool) { (K < a, b > (x)) }
fn shadow(apply:u8, a:u8, b:u8, x:u8) -> (bool,bool) { (apply < a, b > (x)) }
"#;
        let templates = BTreeMap::from([
            ("lib::compose".to_string(), CallArgumentGrammar::Values),
            ("apply".to_string(), CallArgumentGrammar::Values),
        ]);
        let module = parse_with_imports(source, &templates, &BTreeMap::new(), false)?;
        assert_eq!(module_uses(source)?, module.uses);
        let Expr::ParametricCall { name, args, .. } = &module.functions[0].body else {
            panic!("expected qualified template call");
        };
        assert_eq!(name, "lib::compose");
        assert!(matches!(&args[..], [Expr::ParametricCall { name, .. }] if name == "apply"));
        for function in &module.functions[1..] {
            assert!(matches!(
                &function.body,
                Expr::Tuple(fields) if matches!(&fields[..], [
                    Expr::Binary { op: BinaryOp::Lt, .. },
                    Expr::Binary { op: BinaryOp::Gt, .. },
                ])
            ));
        }
        // Syntax-only parsing can recognize an imported call before loading
        // its file, including when the use is declared after a block.
        let provisional = parse_module("block top(clk, x:u8) -> u8 { lib::f<a,b>(x) } use lib;")?;
        assert!(
            matches!(&provisional.blocks[0].output, Expr::ParametricCall { name, .. } if name == "lib::f")
        );
        Ok(())
    }

    #[test]
    fn qualified_template_hints_return_after_a_local_shadow() -> Result<(), String> {
        let source = r#"
use lib;
fn run(x: u8, a: u8, b: u8) -> u8 {
    let _ = { let lib = x; (lib::compose<a,b>(x)) };
    (lib::compose<a,b>(x))
}
"#;
        let templates = BTreeMap::from([("lib::compose".to_string(), CallArgumentGrammar::Values)]);
        let module = parse_with_imports(source, &templates, &BTreeMap::new(), false)?;
        let Expr::Scope { statements, result } = &module.functions[0].body else {
            panic!("expected a let followed by a call");
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected a let");
        };
        // With the import hidden, the angles delimit two comparisons.
        assert!(matches!(&binding.value, Expr::Scope { result, .. }
            if matches!(result.as_ref(), Expr::Tuple(pair) if pair.len() == 2)));
        assert!(
            matches!(result.as_ref(), Expr::ParametricCall { name, .. } if name == "lib::compose")
        );
        Ok(())
    }

    #[test]
    fn syntax_only_imported_zero_preserves_the_intrinsic_and_unambiguous_calls()
    -> Result<(), String> {
        let source = r#"
use wire::zero!;
block probe(clk) -> u8 { zero!<u8>() }
fn named() -> Tag { zero!<Tag>() }
fn pair() -> u8 { zero!<left,right>() }
fn apply(x: u8) -> u8 { zero!<left>(x) }
"#;
        let module = parse_module(source)?;
        assert!(matches!(&module.blocks[0].output, Expr::Zero { .. }));
        assert_eq!(
            module.functions[0].body,
            Expr::Zero {
                site: Default::default(),
                ty: Type::Named("Tag".into())
            }
        );
        assert!(matches!(
            &module.functions[1].body,
            Expr::ParametricCall { parametrics, .. } if parametrics == &names(["left", "right"])
        ));
        assert!(matches!(
            &module.functions[2].body,
            Expr::ParametricCall { parametrics, args, .. } if parametrics == &names(["left"]) && args.len() == 1
        ));
        let ambiguous = "use wire::zero!; fn f() -> u8 { zero!<Tag>() }";
        let templates = BTreeMap::from([("zero!".to_string(), CallArgumentGrammar::Values)]);
        let hinted = parse_with_imports(ambiguous, &templates, &BTreeMap::new(), false)?;
        assert!(matches!(
            &hinted.functions[0].body,
            Expr::ParametricCall { parametrics, .. } if parametrics == &names(["Tag"])
        ));
        Ok(())
    }

    #[test]
    fn parametrics_require_well_formed_bindings_and_braced_computed_actuals() {
        for declaration in [
            "fn f<>(x:u8)->u8 {x}",
            "fn f<T: type = {u8}>(x:T)->T{x}",
            "fn f<N:u32=u32:8>(x:u8)->u8 {x}",
            "fn f<F: fn(x:u8) -> u8>(x:u8)->u8 {x}",
            "fn f<F: fn(u8)->fn(u8)->u8>(x:u8)->u8 {x}",
            "fn f(self: fn(u8)->u8)->u8 {u8:0}",
            "extern block f<F: fn(u8)->u8>(clk,x:u8)->u8;",
        ] {
            assert!(parse_module(declaration).is_err(), "{declaration}");
        }
        for call in [
            "f<|v| v>(x)",
            "f<(helper)>(x)",
            "f<helper(x)>(x)",
            "f<if x { a } else { b }>(x)",
            "f<u8>(x)",
            "f<{let a = u32:1; a}>(x)",
            "f<{{let a = u32:1; a}}>(x)",
            "f<,helper>(x)",
            "f<helper,,>(x)",
        ] {
            let source = format!(
                "fn f<F: fn(u8)->u8>(x:u8)->u8 {{F(x)}} block top(clk,x:u8)->u8 {{ {call} }}"
            );
            assert!(parse_module(&source).is_err(), "{call}");
        }
    }

    #[test]
    fn scalar_match_preserves_patterns_arm_order_and_postfix_syntax() {
        let src = r#"
fn f(x: s8) -> s8 {
    match x {
        -2..s8:0 | s8:1 => (s8:3,),
        0x04..=s8:6 => { let v = x; (v,) },
        _ => (x,),
    }.0
}
block b(clk, x: s8) -> s8 { match (x) { _ => { let y = x; y } } }
"#;
        let module = parse_module(src).unwrap();
        let Expr::Field { value, name: field } = &module.functions[0].body else {
            panic!("expected projection after match");
        };
        assert_eq!(field.name, "0");
        let Expr::Match { subject, arms } = value.as_ref() else {
            panic!("expected match expression");
        };
        assert_eq!(subject.as_ref(), &Expr::Name("x".into()));
        assert!(matches!(
            &arms[0].patterns[..],
            [
                MatchPattern::Range {
                    inclusive: false,
                    ..
                },
                MatchPattern::Literal(_)
            ]
        ));
        assert!(matches!(
            &arms[1].patterns[..],
            [MatchPattern::Range {
                inclusive: true,
                ..
            }]
        ));
        assert_eq!(arms[2].patterns, [MatchPattern::Wildcard]);
        assert!(matches!(arms[1].value, Expr::Scope { .. }));
        assert!(matches!(module.blocks[0].output, Expr::Match { .. }));
    }

    #[test]
    fn const_match_shares_match_grammar_in_value_scopes_and_blocks() -> Result<(), String> {
        let module = parse_module(
            r#"
            fn f() -> u8 {
                const K = (true, u8:7);
                const match K { (true, value) => value, _ => u8:0 };
                match K { (true, value) => value, _ => u8:0 }
            }
            block b(const: u8) -> u8 {
                const match u8:0 { 0..2 | 4 => (const,), _ => (u8:0,) }.0
            }
            "#,
        )?;
        let Expr::Scope { statements, result } = &module.functions[0].body else {
            panic!("expected a value scope");
        };
        let [
            ScopeStatement::Const(def),
            ScopeStatement::Expression(Expr::ConstMatch { subject, arms }),
        ] = statements.as_slice()
        else {
            panic!("expected a constant declaration and a discarded const match");
        };
        assert_eq!(def.name, "K");
        let Expr::Match {
            subject: runtime_subject,
            arms: runtime_arms,
        } = result.as_ref()
        else {
            panic!("expected a runtime match");
        };
        assert_eq!(subject, runtime_subject);
        assert_eq!(arms, runtime_arms);
        let Expr::Field { value, name: field } = &module.blocks[0].output else {
            panic!("expected a projection");
        };
        assert_eq!(field.name, "0");
        assert!(
            matches!(value.as_ref(), Expr::ConstMatch { arms, .. } if arms[0].patterns.len() == 2)
        );
        for body in ["reg q: u8; q", "q := u8:1; q", "let q: u8; q"] {
            let source =
                format!("block b(clk) -> u8 {{ const match true {{ _ => {{ {body} }} }} }}");
            assert!(parse_module(&source).is_err(), "{body}");
        }
        Ok(())
    }

    #[test]
    fn match_is_contextual_in_existing_bx_block_expressions() {
        let src = r#"
extern fn match(x: u8) -> u8;
block existing(clk, match: u8) -> u8 {
    let n = match(match);
    let m = match as u8;
    if match == n { n } else { m }
}
struct Data { match: u8 }
block dispatch(clk, match: u8) -> u8 {
    match Data { match: match }.match {
        0 => match match { 1 => u8:1, _ => u8:2 },
        _ => match (match + u8:1) { _ => match },
    }
}
"#;
        let module = parse_module(src).unwrap();
        let Stmt::Let { value, .. } = &module.blocks[0].statements[0] else {
            panic!("expected binding");
        };
        assert!(
            matches!(value, Expr::Call { name, args, .. } if name == "match" && args == &[Expr::Name("match".into())])
        );
        let Expr::Match { subject, arms } = &module.blocks[1].output else {
            panic!("expected scalar match");
        };
        assert!(
            matches!(subject.as_ref(), Expr::Field { value, .. } if matches!(value.as_ref(), Expr::Struct { .. }))
        );
        assert!(
            matches!(&arms[0].value, Expr::Match { subject, .. } if subject.as_ref() == &Expr::Name("match".into()))
        );
        assert!(matches!(arms[1].value, Expr::Match { .. }));
    }

    #[test]
    fn struct_splat_disambiguates_the_match_subject() -> Result<(), String> {
        let module = parse_module(
            r#"
struct S { flag: bool }
fn test(x: S) -> u8 {
    match S { ..x }.flag { true => u8:1, false => u8:0 }
}
"#,
        )?;
        let Expr::Match { subject, .. } = &module.functions[0].body else {
            panic!("expected match");
        };
        let Expr::Field { name: field, value } = subject.as_ref() else {
            panic!("expected field projection");
        };
        assert_eq!(field.name, "flag");
        let Expr::Struct {
            name,
            fields,
            base: Some(base),
        } = value.as_ref()
        else {
            panic!("expected struct update");
        };
        assert_eq!(name, "S");
        assert!(fields.is_empty());
        assert_eq!(base.value, Expr::Name("x".into()));
        assert_eq!(
            base.position,
            Some(SourcePosition {
                line: 4,
                column: 15
            })
        );
        Ok(())
    }

    #[test]
    fn struct_splat_must_end_the_constructor() {
        for tail in ["..x,", "..x, a: u8:0", "..x, ..x"] {
            let source = format!("struct S {{ a: u8 }} fn test(x: S) -> S {{ S {{ {tail} }} }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn struct_splat_position_survives_reparsing_a_forward_map_import() -> Result<(), String> {
        let module = parse_module(
            r#"struct S { a: u8 }
block first(clk, x: S) -> S { map(S { a: u8:3, ..x }, x) }
use helpers::map;
block second(clk, x: S) -> S { S { ..x } }
"#,
        )?;
        let Expr::Struct {
            base: Some(base), ..
        } = &module.blocks[1].output
        else {
            panic!("expected a struct update");
        };
        assert_eq!(
            base.position,
            Some(SourcePosition {
                line: 4,
                column: 36
            })
        );
        Ok(())
    }

    #[test]
    fn match_patterns_require_punctuated_arms_and_literal_range_endpoints() {
        for arms in [
            "0 => x 1 => x",
            "0 -> x",
            "0 = > x",
            "_ | => x",
            "0 .. = 1 => x",
            "0 .. x => x",
            "- 1 => x",
            "(0 | 1,) => x",
            ".. => x",
            "(_, .., ..) => x",
            "(..u8:1) => x",
            "[0] => x",
            "NAME .. u8:1 => x",
            "u8[1]:0 => x",
        ] {
            let src = format!("fn f(x:u8) -> u8 {{ match x {{ {arms} }} }}");
            assert!(parse_module(&src).is_err(), "{src}");
        }
    }

    #[test]
    fn tuple_match_patterns_preserve_shape_and_leaf_order() -> Result<(), String> {
        let module = parse_module(
            r#"
fn f(x: ((bool,), (), u8)) -> bool {
    match x {
        ((false), (), u8:1..u8:2) | ((true,), (), limits::MAX,) => true,
        (_, _, _) => false,
    }
}
"#,
        )?;
        let Expr::Match { arms, .. } = &module.functions[0].body else {
            panic!("expected match");
        };
        let literal = |text: &str| Expr::Literal {
            ty: Some(Type::Bits {
                signed: false,
                width: 8,
            }),
            text: text.into(),
        };
        assert_eq!(
            arms[0].patterns,
            [
                MatchPattern::Tuple(vec![
                    MatchPattern::Tuple(vec![MatchPattern::Literal(Expr::Bool(false))]),
                    MatchPattern::Tuple(vec![]),
                    MatchPattern::Range {
                        start: literal("1"),
                        end: literal("2"),
                        inclusive: false,
                    },
                ]),
                MatchPattern::Tuple(vec![
                    MatchPattern::Tuple(vec![MatchPattern::Literal(Expr::Bool(true))]),
                    MatchPattern::Tuple(vec![]),
                    MatchPattern::Literal(Expr::Name("limits::MAX".into())),
                ]),
            ]
        );
        assert_eq!(
            arms[0].patterns[0].literals().cloned().collect::<Vec<_>>(),
            [Expr::Bool(false), literal("1"), literal("2")]
        );
        Ok(())
    }

    #[test]
    fn match_patterns_preserve_rest_bindings_and_repeated_constants() -> Result<(), String> {
        let module = parse_module(
            r#"
            const TAG = u8:7;
            fn f(p: ((u8, u8, u8), u8, u8, u8)) -> u8 {
                match p {
                    ((.., x), TAG, .., TAG) => x,
                    ((x, ..), u8:0, .., _) => x,
                    whole => whole.1,
                }
            }
        "#,
        )?;
        let Expr::Match { arms, .. } = &module.functions[0].body else {
            panic!("expected match");
        };
        assert_eq!(
            arms[0].patterns,
            [MatchPattern::Tuple(vec![
                MatchPattern::Tuple(vec![MatchPattern::Rest, MatchPattern::Binding("x".into())]),
                MatchPattern::Literal(Expr::Name("TAG".into())),
                MatchPattern::Rest,
                MatchPattern::Literal(Expr::Name("TAG".into())),
            ])]
        );
        assert_eq!(arms[0].binding_names().collect::<Vec<_>>(), ["x"]);
        assert_eq!(arms[1].binding_names().collect::<Vec<_>>(), ["x"]);
        assert_eq!(arms[2].patterns, [MatchPattern::Binding("whole".into())]);
        Ok(())
    }

    #[test]
    fn repeated_fresh_match_binders_are_rejected_across_tuple_levels() {
        for (ty, pattern) in [
            ("(u8, u8)", "(v, v)"),
            ("(u8, bool, u8)", "(v, .., v)"),
            ("((u8, bool), bool)", "((.., v), v)"),
            ("(bool, (u8, bool))", "(v, (.., v))"),
        ] {
            let source =
                format!("fn f(p: {ty}) -> bool {{ match p {{ {pattern} => true, _ => false }} }}");
            let error = parse_module(&source).unwrap_err();
            assert!(
                error.contains("duplicate match binding 'v'"),
                "{source}: {error}"
            );
        }
    }

    #[test]
    fn match_alternatives_cannot_introduce_names() {
        for patterns in ["v | _", "_ | v", "(v, ..) | (..)", "(..) | (.., v)"] {
            let source = format!("fn f(p: (u8, u8)) -> u8 {{ match p {{ {patterns} => u8:0 }} }}");
            let error = parse_module(&source).unwrap_err();
            assert!(
                error.contains("cannot bind 'v' in a match arm with multiple patterns"),
                "{source}: {error}"
            );
        }
    }

    #[test]
    fn duplicate_catch_all_spellings_are_rejected_in_skipped_matches() {
        for (arms, diagnostic) in [
            (
                "_ => true, _ => false",
                "exact-duplicate wildcard match pattern",
            ),
            ("v => v, v => v", "exact-duplicate match pattern"),
        ] {
            let source = format!(
                "fn f(x: bool) -> bool {{ const if true {{ x }} else {{ match x {{ {arms} }} }} }}"
            );
            let error = parse_module(&source).unwrap_err();
            assert!(error.contains(diagnostic), "{source}: {error}");
        }
    }

    #[test]
    fn scalar_constant_names_are_preserved_in_match_alternatives() -> Result<(), String> {
        let module = parse_module(
            "const Lo=u8:1; const Hi!=u8:2; fn f(x:u8) -> bool { match x { Lo | Hi! => true, _ => false } }",
        )?;
        let Expr::Match { arms, .. } = &module.functions[0].body else {
            panic!("expected match");
        };
        assert_eq!(
            arms[0].patterns,
            [
                MatchPattern::Literal(Expr::Name("Lo".into())),
                MatchPattern::Literal(Expr::Name("Hi!".into())),
            ]
        );
        Ok(())
    }

    #[test]
    fn repeated_range_spelling_is_checked_before_literal_normalization() {
        for (left, right, duplicate) in [
            ("u8:3", "uN[8]:3", false),
            ("0b1_1", "0b11", false),
            ("u8:(3)", "u8:3", false),
            ("u8:(3)", "u8:((3))", true),
            ("u8:u4:3", "u8:3", true),
            ("'A'", "'\\x41'", true),
        ] {
            let src = format!(
                "fn f(x:u8) -> u8 {{ match x {{ {left}..{left} => x, {right}..{right} => x, _ => x }} }}"
            );
            assert_eq!(parse_module(&src).is_err(), duplicate, "{src}");
        }
    }

    #[test]
    fn range_spelling_is_compared_as_part_of_the_whole_tuple_pattern() {
        let left = "((u2:1..u2:1, _), false)";
        for (right, duplicate) in [
            (left, true),
            ("((u2:1 .. u2:1, _,), false,)", true),
            ("((uN[2]:1..uN[2]:1, _), false)", false),
            ("((u2:1..u2:1, _), true)", false),
        ] {
            for between in ["=> true,", "|"] {
                let src = format!(
                    "fn f(x: ((u2, bool), bool)) -> bool {{ match x {{ {left} {between} {right} => false, _ => true }} }}"
                );
                assert_eq!(parse_module(&src).is_err(), duplicate, "{src}");
            }
        }
    }

    #[test]
    fn use_trees_bind_each_leaf_and_preserve_its_full_path() -> Result<(), String> {
        let source = r#"use std as bits_lib;
use device::{math::{mac, Header'}, constants::BIAS, timing as clock};"#;
        let module = parse_module(source)?;
        assert_eq!(module_uses(source)?, module.uses);
        assert_eq!(
            module.declaration_order,
            ["bits_lib", "mac", "Header'", "BIAS", "clock"]
        );
        let paths: Vec<_> = module
            .uses
            .iter()
            .map(|path| (path.components.join("::"), path.binding().unwrap()))
            .collect();
        assert_eq!(
            paths,
            [
                ("std".into(), "bits_lib"),
                ("device::math::mac".into(), "mac"),
                ("device::math::Header'".into(), "Header'"),
                ("device::constants::BIAS".into(), "BIAS"),
                ("device::timing".into(), "clock"),
            ]
        );
        Ok(())
    }

    #[test]
    fn use_declarations_reject_ambiguous_bindings_and_invalid_trees() {
        for (source, error) in [
            ("use std; use std;", "duplicate use binding 'std'"),
            ("use a::math; use b::math;", "duplicate use binding 'math'"),
            ("use a::{b::item, c::item};", "duplicate use binding 'item'"),
            ("use {foo, bar};", "expected identifier"),
            ("use a::{};", "expected identifier"),
            ("use a::{b,};", "expected identifier"),
            ("use a::{b c};", "expected ','"),
            ("use a::{b", "expected ','"),
            ("use a::;", "expected identifier"),
            ("use ::a;", "expected identifier"),
            ("use a::*;", "expected identifier"),
            ("use foo.bar;", "expected ';'"),
            ("use foo as ;", "expected identifier"),
            ("use foo as fn;", "expected identifier"),
            ("use foo as a::b;", "expected ';'"),
            ("use foo as f; use bar as f;", "duplicate use binding 'f'"),
            ("use foo as f; use pkg::f;", "duplicate use binding 'f'"),
            ("use lib::fn;", "expected identifier"),
            ("use lib::u64;", "expected identifier"),
            ("use std", "expected ';'"),
            (
                "pub use std;",
                "expected block, const, enum, fn, struct, or type after pub",
            ),
            ("import a.b;", "replace `import` with `use`"),
        ] {
            assert!(
                parse_module(source).unwrap_err().contains(error),
                "{source}"
            );
        }
        let deep = format!("use {}leaf;", "a::".repeat(64));
        assert!(parse_module(&deep).unwrap_err().contains("syntax nesting"));
    }

    #[test]
    fn uses_can_bind_dslx_identifiers_that_are_special_to_bx() {
        let module = parse_module(
            r#"
use ip::reg;
use packet::{Header', inst};
block b(clk, x: u8) -> u8 { reg::block(x) }
block h(clk, x: u8) -> Header' { Header' { field: x } }
block i(clk, x: u8) -> u8 { inst(x) }
"#,
        )
        .unwrap();
        assert!(
            matches!(&module.blocks[0].output, Expr::Call { name, .. } if name == "reg::block")
        );
        assert!(matches!(&module.blocks[1].output, Expr::Struct { name, .. } if name == "Header'"));
        assert!(matches!(&module.blocks[2].output, Expr::Call { name, .. } if name == "inst"));
        assert!(parse_module("block import(clk, import: u8) -> u8 { import }").is_ok());
        assert!(parse_module("block inst(clk, x: u8) -> u8 { let inst = x; inst }").is_ok());
    }

    #[test]
    fn concrete_dslx_result_types_preserve_singletons_and_check_layout_limits() {
        let singleton = Type::Tuple(vec![Type::Bits {
            signed: true,
            width: 8,
        }]);
        assert_eq!(
            parse_value_type("(sN[8])[3]").unwrap(),
            Type::Array {
                element: Box::new(singleton),
                size: 3
            },
        );
        assert_eq!(parse_value_type("()").unwrap(), Type::Tuple(vec![]));
        let bx_group = parse_module("block b(clk) -> (s8) { s8:0 }").unwrap();
        assert_eq!(
            bx_group.blocks[0].result,
            Type::Bits {
                signed: true,
                width: 8
            }
        );
        assert_eq!(
            parse_value_type("uN[8][2147483647]").unwrap(),
            Type::array(Type::unsigned(8), 2_147_483_647),
        );
        for invalid in [
            "(uN[8], Ordering)[3]",
            "(u84, uN[8])",
            "uN[8] extra",
            "uN[10000000]",
            "uN[8][2147483648]",
            "uN[WIDTH]",
            "uN[8][WORDS]",
        ] {
            assert!(parse_value_type(invalid).is_err(), "{invalid}");
        }
        let grouped = format!("(uN[8]{})[1]", "[1]".repeat(63));
        assert!(
            parse_value_type(&grouped)
                .unwrap_err()
                .contains("type nesting")
        );
    }

    #[test]
    fn block_output_cycle_distinguishes_absent_from_explicit_zero() {
        for (suffix, expected) in [
            ("", None),
            (
                " @0",
                Some(OutputCycles::Uniform(StageAnnotation::Literal(0))),
            ),
            (
                " @3",
                Some(OutputCycles::Uniform(StageAnnotation::Literal(3))),
            ),
            (
                " @W",
                Some(OutputCycles::Uniform(StageAnnotation::Constant("W".into()))),
            ),
        ] {
            let source = format!("block b(clk, x: u8) -> u8{suffix} {{ x }}");
            let module = parse_module(&source).unwrap();
            assert_eq!(module.blocks[0].output_cycles, expected);
        }
    }

    #[test]
    fn block_output_cycles_parse_named_ports() {
        let source = r#"
struct Ports { saved: u8, live: u8 }
block tap(clk, x: u8) -> Ports @(saved: 1, live: 0) {
    reg q: u8;
    q := x;
    Ports { saved: q, live: x }
}
"#;
        let module = parse_module(source).unwrap();
        assert_eq!(
            module.blocks[0].output_cycles,
            Some(OutputCycles::ByPort(BTreeMap::from([
                ("saved".to_owned(), StageAnnotation::Literal(1)),
                ("live".to_owned(), StageAnnotation::Literal(0)),
            ])))
        );
    }

    #[test]
    fn output_stages_must_be_fixed() {
        let source = "block b(op: bool) -> bool @stage(op) { op }";
        assert_eq!(
            parse_module(source).unwrap_err(),
            "1:33: expected a fixed output stage, found '('"
        );
    }

    #[test]
    fn block_output_cycles_reject_duplicate_ports() {
        let source = "block b(clk, x: u8) -> u8 @(saved: 1, saved: 0) { x }";
        assert_eq!(
            parse_module(source).unwrap_err(),
            "1:49: duplicate output cycle for 'saved', found '{'"
        );
    }

    #[test]
    fn block_input_cycles_distinguish_absent_from_explicit_zero() {
        let source = "block b(clk, x: u8, y: u8 @1, z: u8 @0) -> u8 @2 { x }";
        let module = parse_module(source).unwrap();
        let block = &module.blocks[0];
        assert_eq!(block.input_cycles.get("x"), None);
        assert_eq!(
            block.input_cycles.get("y"),
            Some(&StageAnnotation::Literal(1))
        );
        assert_eq!(
            block.input_cycles.get("z"),
            Some(&StageAnnotation::Literal(0))
        );
        assert_eq!(
            block.output_cycles,
            Some(OutputCycles::Uniform(StageAnnotation::Literal(2)))
        );
    }

    #[test]
    fn distinguishes_a_guarded_update_from_a_final_if_expression() {
        let module = parse_module(
            r#"
            pub block accumulator(clk, rst, en: bool, x: uN[80]) -> uN[80] {
                reg sum: uN[80] = uN[80]:0x1000_0000_0000_0000_0000;
                if en { sum := sum + x; }
                if en { sum + x } else { sum }
            }
        "#,
        )
        .unwrap();
        let block = &module.blocks[0];
        assert_eq!(block.reset.as_deref(), Some("rst"));
        assert!(
            matches!(&block.statements[..], [Stmt::Reg { reset: Some(_), .. }, Stmt::If { body, .. }] if matches!(&body[..], [Stmt::Write { name, .. }] if name == "sum"))
        );
        assert!(matches!(&block.output, Expr::If { .. }));
    }

    #[test]
    fn block_type_parameters_are_retained_in_ports_and_body_annotations() -> Result<(), String> {
        let module = parse_module(
            r#"
            pub block pipe_reg<T>(clk, rst, valid_in: bool, data_in: T) -> (bool, T) {
                reg data: T = zero!<T>();
                let next: T = data_in;
                data := next;
                (valid_in, data)
            }
            block pair<R: type, L>(clk, input: (L, R[2])[3]) -> (L, R[2])[3] { input }
            block plain(clk) -> () { () }
            "#,
        )?;
        let pipe = &module.blocks[0];
        let t = Type::Named("T".into());
        assert_eq!(pipe.type_params, ["T"]);
        assert_eq!(pipe.params[1].ty, t);
        assert_eq!(pipe.result, Type::Tuple(vec![Type::Bool, t.clone()]));
        assert!(matches!(
            &pipe.statements[..],
            [Stmt::Reg { ty, reset: Some(Expr::Zero { ty: zero_ty, .. }), .. }, Stmt::Let { ty: Some(let_ty), .. }, Stmt::Write { .. }]
                if ty == &t && zero_ty == &t && let_ty == &t
        ));
        let pair = &module.blocks[1];
        assert_eq!(pair.type_params, ["R", "L"]);
        assert_eq!(
            pair.params[0].ty,
            Type::Array {
                element: Box::new(Type::Tuple(vec![
                    Type::Named("L".into()),
                    Type::Array {
                        element: Box::new(Type::Named("R".into())),
                        size: 2
                    },
                ])),
                size: 3,
            }
        );
        assert_eq!(pair.result, pair.params[0].ty);
        assert!(module.blocks[2].type_params.is_empty());
        Ok(())
    }

    #[test]
    fn block_callbacks_preserve_symbolic_signatures_and_named_actuals() -> Result<(), String> {
        let module = parse_module(
            r#"
block chain(clk, rst, packet: (bool, u8)) -> (bool, u32) {
    let result = advance<math::widen, square>(packet);
    result
}
block advance<In: type, Mid, F: fn(In) -> Mid, Out, G: fn(Mid) -> Out>(
    clk, rst, prev: (bool, In)
) -> (bool, Out) {
    (prev.0, G(F(prev.1)))
}
block consume<Sink: fn(u8)>(clk, x: u8) -> () { Sink(x) }
block compare(clk, advance: u8, x: u8, y: u8, z: u8) -> (bool, bool) {
    (advance < x, y > (z))
}
"#,
        )?;
        let advance = &module.blocks[1];
        assert_eq!(advance.type_params, ["In", "Mid", "Out"]);
        assert_eq!(
            advance.callback_params,
            [
                CallbackParam {
                    name: "F".into(),
                    params: vec![Type::Named("In".into())],
                    result: Type::Named("Mid".into())
                },
                CallbackParam {
                    name: "G".into(),
                    params: vec![Type::Named("Mid".into())],
                    result: Type::Named("Out".into())
                }
            ]
        );
        assert!(matches!(&module.blocks[0].statements[..],
            [Stmt::Let {value: Expr::ParametricCall {name, parametrics, args, ..}, ..}]
                if name == "advance" && parametrics == &names(["math::widen", "square"]) && args == &[Expr::Name("packet".into())]
        ));
        assert!(module.blocks[2].type_params.is_empty());
        assert_eq!(
            module.blocks[2].callback_params[0].result,
            Type::Tuple(vec![])
        );
        let Expr::Tuple(pair) = &module.blocks[3].output else {
            panic!("expected comparisons using the shadowing data port");
        };
        assert!(matches!(
            &pair[..],
            [
                Expr::Binary {
                    op: BinaryOp::Lt,
                    ..
                },
                Expr::Binary {
                    op: BinaryOp::Gt,
                    ..
                }
            ]
        ));
        Ok(())
    }

    #[test]
    fn callable_formals_preserve_the_lexical_rules_of_the_enclosing_item() -> Result<(), String> {
        parse_module("block compare<F!: fn(u8) -> u8>(clk, x: u8) -> bool { /* BX */ x!=F!(x) }")?;
        let error =
            parse_module("fn compare<F: fn(u8) -> u8>(x: u8) -> bool { /* DSLX */ x != F(x) }")
                .unwrap_err();
        assert!(error.contains("use a // comment in a function"), "{error}");
        Ok(())
    }

    #[test]
    fn block_type_arguments_and_defaults_preserve_declared_types() -> Result<(), String> {
        let module = parse_with_imports(
            r#"
use sizes;
struct Wrapped<T> { item: T }
fn pass(x: (u8, bool)[2]) -> (u8, bool)[2] { x }
block make<N: u32, T: type = uN[N], F: fn(T) -> T, U: type = T[2]>(clk, x: T) -> T { x }
block top(clk, x: (u8, bool)[2]) -> ((u8, bool)[2], (u8, bool)[2]) {
    (make<8, (u8, bool)[2], pass, Wrapped<u8>>(x),
     make::<sizes::Word::MAX, (u8, bool)[2], pass, Wrapped<(u8, bool)>>(x))
}
"#,
            &BTreeMap::new(),
            &BTreeMap::from([("sizes::Word".into(), vec![])]),
            false,
        )?;
        let formals = &module.blocks[0].type_parametric_declarations;
        assert_eq!(formals.len(), 2);
        assert_eq!(formals[0].index, 1);
        assert!(
            matches!(&formals[0].default, Some(Type::ParametricBits { width, .. }) if **width == Expr::Name("N".into()))
        );
        assert_eq!(formals[1].index, 3);
        assert_eq!(
            formals[1].default,
            Some(Type::Array {
                element: Box::new(Type::Named("T".into())),
                size: 2
            })
        );

        let Expr::Tuple(pair) = &module.blocks[1].output else {
            panic!("expected a pair of specializations");
        };
        let [
            Expr::ParametricCall {
                parametrics: first, ..
            },
            Expr::ParametricCall {
                parametrics: last, ..
            },
        ] = pair.as_slice()
        else {
            panic!("expected two block calls");
        };
        assert!(matches!(
            first[1],
            Expr::TypeArgument(Type::Array { size: 2, .. })
        ));
        assert!(matches!(
            first[3],
            Expr::TypeArgument(Type::TypeApplied { .. })
        ));
        assert_eq!(last[0], Expr::Name("sizes::Word::MAX".into()));
        assert_eq!(last[1], first[1]);
        assert!(parse_module("type Word = u8; block width<T>() -> u32 { bit_count<T>() } block top() -> u32 { width<{Word}>() }").is_err());
        Ok(())
    }

    #[test]
    fn block_value_and_callback_parameters_share_explicit_argument_order() -> Result<(), String> {
        let module = parse_module(
            r#"
const BASE = u32:3;
fn identity(x: u8) -> u8 { x }
block caller(clk, x: u8) -> (u8, u8) {
    let a = stage<2, identity, {BASE + u32:1}>(x);
    let b = stage::<BASE, identity, u32:6>(x);
    (a, b)
}
block stage<T, N: u32, F: fn(T) -> T, M: u32>(clk, x: T) -> T {
    unroll_for! (_, acc) in N..M { F(acc) }(x)
}
"#,
        )?;
        let stage = &module.blocks[1];
        assert!(stage.is_parametric());
        assert_eq!(stage.type_params, ["T"]);
        assert_eq!(stage.value_parametrics[0].index, 0);
        assert_eq!(stage.value_parametrics[1].index, 2);
        assert_eq!(
            stage
                .parametric_bindings()
                .map(|formal| match formal {
                    FunctionParametricRef::Value(value) => value.name.as_str(),
                    FunctionParametricRef::Callback(callback) => callback.name.as_str(),
                })
                .collect::<Vec<_>>(),
            ["N", "F", "M"]
        );
        let [Stmt::Let { value: a, .. }, Stmt::Let { value: b, .. }] =
            module.blocks[0].statements.as_slice()
        else {
            panic!("expected two call bindings");
        };
        assert!(matches!(a, Expr::ParametricCall { name, parametrics, .. }
            if name == "stage"
                && matches!(parametrics.as_slice(),
                    [Expr::Literal { ty: None, .. }, Expr::Name(f), Expr::Binary { .. }] if f == "identity")));
        assert!(matches!(b, Expr::ParametricCall { name, parametrics, .. }
            if name == "stage"
                && matches!(parametrics.as_slice(),
                    [Expr::Name(base), Expr::Name(f), Expr::Literal { ty: Some(_), .. }]
                        if base == "BASE" && f == "identity")));
        Ok(())
    }

    #[test]
    fn block_and_function_value_annotations_share_generic_syntax() -> Result<(), String> {
        let formals = "W: u8, E: Mode, T: type, K: T = {T:0}, V: sN[W], R: Record<T, W>";
        let source = format!(
            "enum Mode : u2 {{ A = 0 }} struct Record<U, N: u8> {{ x: U }}
             fn sample<{formals}>(x: T) -> T {{ x }}
             block stage<{formals}>(clk, x: T) -> T {{ x }}"
        );
        let module = parse_module(&source)?;
        let function = &module.functions[0];
        let block = &module.blocks[0];
        assert_eq!(block.type_params, function.type_params);
        assert_eq!(block.value_parametrics, function.value_parametrics);
        Ok(())
    }

    #[test]
    fn block_parameter_lists_require_distinct_binders() {
        for (params, error) in [
            ("<>", "expected a block type parameter"),
            ("<T, T: type>", "duplicate block type parameter 'T'"),
            (
                "<T, T: fn(u8)->u8>",
                "duplicate block callable parameter 'T'",
            ),
            ("<F: fn(u8), F: type>", "duplicate block type parameter 'F'"),
            (
                "<F: fn(u8), F: fn()>",
                "duplicate block callable parameter 'F'",
            ),
            ("<T, T: u32>", "duplicate block value parameter 'T'"),
            ("<SPLIT: bool = false>", "expected '{'"),
            ("<T = u32>", "expected ','"),
            ("<T,,U>", "expected identifier"),
            ("<bool>", "expected identifier"),
            ("<T U>", "expected ','"),
        ] {
            let source = format!("block b{params}(clk) -> bool {{ false }}");
            assert!(
                parse_module(&source).unwrap_err().contains(error),
                "{source}"
            );
        }
        assert!(parse_module("extern block b<T>(clk, x: T) -> T;").is_err());
    }

    #[test]
    fn integer_literal_annotations_use_the_enclosing_block_type_parameters() -> Result<(), String> {
        let module = parse_module(
            r#"
            struct Header { T: u8 }
            block is_zero<T>(clk, x: T) -> bool {
                let n = T:0;
                let y = match Header { T: 0 }.T { 0 => true, _ => false };
                match x { T:0 => y, _ => false }
            }
            "#,
        )?;
        let block = &module.blocks[0];
        let zero = Expr::Literal {
            ty: Some(Type::Named("T".into())),
            text: "0".into(),
        };
        assert!(matches!(&block.statements[0], Stmt::Let { value, .. } if value == &zero));
        let Expr::Match { arms, .. } = &block.output else {
            panic!("expected match");
        };
        assert_eq!(arms[0].patterns, [MatchPattern::Literal(zero)]);
        let subsequent = "block b<T>(clk, x: T) -> T { T:0 } block plain(clk) -> u8 { T:0 }";
        assert!(parse_module(subsequent).is_err());
        Ok(())
    }

    #[test]
    fn keeps_aggregate_types_and_child_call_arguments() {
        let module = parse_module(
            r#"
            struct Result { value: s8, spare: (), }
            extern fn invert(value: s8) -> s8 = "__logic__invert";
            block wrapper(clk, value: s8) -> (Result,) {
                let lane = child(invert(value));
                (Result { value: lane.value, spare: () },)
            }
        "#,
        )
        .unwrap();
        assert_eq!(module.externs[0].symbol.as_deref(), Some("__logic__invert"));
        let block = &module.blocks[0];
        assert_eq!(
            block.result,
            Type::Tuple(vec![Type::Named("Result".to_owned())])
        );
        let [
            Stmt::Let {
                name: binding,
                value: Expr::Call {
                    name: callee, args, ..
                },
                ..
            },
        ] = &block.statements[..]
        else {
            panic!("expected a child call binding");
        };
        assert_eq!(binding.name, "lane");
        assert_eq!(callee, "child");
        assert!(matches!(&args[..], [Expr::Call { name, .. }] if name == "invert"));
    }

    #[test]
    fn removed_instance_forms_direct_callers_to_child_calls_and_deferred_lets() {
        for (stmt, diagnostic) in [
            (
                "inst lane: child;",
                "use `let name = child(args);` to instantiate a block, found 'inst'",
            ),
            (
                "lane.input := x;",
                "pass child inputs as call arguments; use a deferred let for feedback, found 'lane'",
            ),
        ] {
            let source = format!("block wrapper(clk, x: u8) -> u8 {{\n    {stmt}\n    x\n}}");
            assert_eq!(
                parse_module(&source).unwrap_err(),
                format!("2:5: {diagnostic}")
            );
        }
    }

    #[test]
    fn qualified_extern_declarations_and_calls_share_one_canonical_name() {
        let source = r#"
extern fn arithmetic :: mul_wide(x: u8, y: u8) -> u16;
extern fn local(x: u16) -> u16 = "local_impl";
block product(clk, x: u8, y: u8) -> u16 { local(arithmetic::mul_wide(x, y)) }
"#;
        let module = parse_module(source).unwrap();
        assert_eq!(module.externs[0].name, "arithmetic::mul_wide");
        assert_eq!(module.externs[1].name, "local");
        let Expr::Call { name, args, .. } = &module.blocks[0].output else {
            panic!("expected local call");
        };
        assert_eq!(name, "local");
        assert!(
            matches!(&args[..], [Expr::Call { name, args, .. }] if name == "arithmetic::mul_wide" && args.len() == 2)
        );
    }

    #[test]
    fn extern_blocks_share_the_port_grammar_with_defined_blocks() {
        let source = r#"
extern block lane(clk, rst, x: u8) -> (u8, bool);
extern block pulse(clk) -> bool;
extern block nonzero(x: u8,) -> bool;
block wrap(clk, rst, x: u8) -> (u8, bool) {
    let stage = lane(x);
    stage
}
block is_zero(x: u8) -> bool { x == u8:0 }
block always() -> bool { true }
"#;
        let module = parse_module(source).unwrap();
        let lane = &module.extern_blocks[0];
        let wrap = &module.blocks[0];
        assert_eq!(lane.name, "lane");
        assert_eq!(lane.clock.as_deref(), Some("clk"));
        assert_eq!(lane.clock, wrap.clock);
        assert_eq!(lane.reset, wrap.reset);
        assert_eq!(lane.params, wrap.params);
        assert_eq!(lane.result, wrap.result);
        assert_eq!(module.extern_blocks[1].reset, None);
        let nonzero = &module.extern_blocks[2];
        let is_zero = &module.blocks[1];
        assert_eq!(nonzero.clock, None);
        assert_eq!(nonzero.reset, None);
        assert_eq!(is_zero.clock, None);
        assert_eq!(is_zero.reset, None);
        assert_eq!(nonzero.params, is_zero.params);
        assert_eq!(nonzero.result, is_zero.result);
        assert!(module.blocks[2].params.is_empty());
        assert!(
            matches!(&wrap.statements[..], [Stmt::Let { value: Expr::Call { name, .. }, .. }] if name == "lane")
        );
        for bad in [
            "extern block module::lane(clk) -> bool;",
            "extern block lane(clk) -> bool = \"impl\";",
            "extern block lane(clk) -> bool { true }",
            "extern block lane(clk: bool) -> bool;",
            "extern block lane(rst) -> bool;",
            "extern block lane(x: u8, clk) -> bool;",
            "extern block lane(x: u8, clk: bool) -> bool;",
            "extern block lane(x: u8, rst: bool) -> bool;",
            "extern block lane(clk, rst: bool) -> bool;",
            "extern block lane(clk, x: u8 @1) -> bool;",
            "extern block lane(clk) -> bool",
        ] {
            assert!(parse_module(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn invariant_block_requires_a_clock() {
        let err = parse_module("#[invariant] block prop(x: bool) -> bool { x }").unwrap_err();
        assert_eq!(err, "1:20: BX invariant blocks require a leading `clk`");
    }

    #[test]
    fn rejects_malformed_paths_and_qualified_declarations() {
        for name in [
            "::mul_wide",
            "arithmetic::",
            "arithmetic::sub::mul_wide",
            "arithmetic::1",
            "arithmetic:::mul_wide",
        ] {
            let declaration = format!("extern fn {name}() -> u8;");
            let call = format!("block b(clk) -> u8 {{ {name}() }}");
            assert!(parse_module(&declaration).is_err(), "{declaration}");
            assert!(parse_module(&call).is_err(), "{call}");
        }
        assert!(parse_module("struct arithmetic::Payload { x: u8 }").is_err());
    }

    #[test]
    fn qualified_names_can_refer_to_bx_blocks_and_constants() -> Result<(), String> {
        let module = parse_module(
            r#"use library;
block top(clk, x: u8) -> u8 {
    let child = library::pipe(library::OFFSET);
    match x { library::OFFSET | library::LIMIT => child, _ => u8:0 }
}"#,
        )?;
        let block = &module.blocks[0];
        let Stmt::Let {
            value: Expr::Call { name, args, .. },
            ..
        } = &block.statements[0]
        else {
            panic!("expected a child call");
        };
        assert_eq!(name, "library::pipe");
        assert_eq!(args, &[Expr::Name("library::OFFSET".into())]);
        let Expr::Match { arms, .. } = &block.output else {
            panic!("expected a match on the input");
        };
        assert_eq!(
            arms[0].patterns,
            [
                MatchPattern::Literal(Expr::Name("library::OFFSET".into())),
                MatchPattern::Literal(Expr::Name("library::LIMIT".into())),
            ]
        );
        Ok(())
    }

    #[test]
    fn keeps_array_dimensions_in_dslx_order_and_indexes_nested_arrays() {
        let module = parse_module(
            r#"
            pub struct Grid { rows: bits[80][2][3] }
            extern fn make(x: u8[2]) -> (bool, u8)[3];
            block read(clk, g: Grid, i: u2) -> uN[80][1] { [g.rows[i][u1:0]] }
        "#,
        )
        .unwrap();
        assert!(module.structs[0].public);
        assert_eq!(
            module.structs[0].fields[0].ty,
            Type::Array {
                size: 3,
                element: Box::new(Type::Array {
                    size: 2,
                    element: Box::new(Type::Bits {
                        signed: false,
                        width: 80
                    }),
                })
            }
        );
        let Expr::Array(values) = &module.blocks[0].output else {
            panic!("expected array literal")
        };
        assert!(
            matches!(&values[..], [Expr::Index { value, .. }] if matches!(value.as_ref(), Expr::Index { .. }))
        );
    }

    #[test]
    fn typed_array_literals_retain_the_annotation_and_explicit_members() -> Result<(), String> {
        let module = parse_module(
            r#"
            fn grid<T, N: u32>(x: T) -> T[N][2] { T[N][2]:[[x, ...], ...] }
            fn repeated(x: u8) -> u8[4] { u8[4]:(u8[3]:[1, x, ...,]) }
            block pair(clk, p: (bool, u8)) -> (bool, u8)[2] {
                (bool, u8)[2]:[p, p,]
            }
            "#,
        )?;
        let grid = &module.functions[0];
        assert_eq!(
            grid.body,
            Expr::ArrayLiteral {
                annotation: Some(grid.result.clone()),
                members: vec![Expr::ArrayLiteral {
                    annotation: None,
                    members: names(["x"]).into(),
                    has_ellipsis: true,
                }],
                has_ellipsis: true,
            }
        );
        let repeated = &module.functions[1];
        assert_eq!(
            repeated.body,
            Expr::ArrayLiteral {
                annotation: Some(repeated.result.clone()),
                members: vec![
                    Expr::Literal {
                        ty: None,
                        text: "1".into()
                    },
                    Expr::Name("x".into())
                ],
                has_ellipsis: true,
            }
        );
        let pair = &module.blocks[0];
        assert_eq!(
            pair.output,
            Expr::ArrayLiteral {
                annotation: Some(pair.result.clone()),
                members: names(["p", "p"]).into(),
                has_ellipsis: false,
            }
        );
        Ok(())
    }

    #[test]
    fn typed_array_map_operands_handle_tuple_and_struct_type_delimiters() -> Result<(), String> {
        for ty in [
            "(u8, bool)",
            "Pair<u8, bool>",
            "Pair::<u8, bool>",
            "lib::Packet<1,2>",
        ] {
            let source = format!(
                r#"
                struct Pair<A,B> {{ first: A, second: B }}
                block b(clk, x: {ty}) -> {ty}[2] {{ map({ty}[2]:[x, ...], |e| e) }}
            "#
            );
            let module = parse_module(&source)?;
            let block = &module.blocks[0];
            let Expr::Map(map) = &block.output else {
                panic!("expected map over {ty}")
            };
            assert_eq!(
                map.iterable,
                ForIterable::Array(Expr::ArrayLiteral {
                    annotation: Some(block.result.clone()),
                    members: names(["x"]).into(),
                    has_ellipsis: true,
                })
            );
        }
        Ok(())
    }

    #[test]
    fn array_ellipses_require_a_preceding_member_and_terminate_the_literal() {
        for expr in [
            "[...]",
            "u8[0]:[...,]",
            "[x ...]",
            "[x, .. .]",
            "[x, ..., x]",
            "[x, ..., ...]",
            "u8[4]:[x, ...][0]",
            "library::",
            "library::Packet::<",
            "library::Packet<1>[",
        ] {
            let source = format!("fn f(x:u8) -> u8 {{ {expr} }}");
            assert!(parse_module(&source).is_err(), "{expr}");
        }
        assert!(parse_module("fn f(x:u8)->u8 { (u8[4]:[x,...])[0] }").is_ok());
        assert!(parse_module("fn f() -> u8 { library::").is_err());
    }

    #[test]
    fn array_annotation_lookahead_keeps_sibling_comparisons_separate() -> Result<(), String> {
        let comparisons = "x < y,".repeat(4096);
        let source = format!("fn f(x:u8,y:u8)->() {{ let _ = ({comparisons}); () }}");
        let module = parse_module(&source)?;
        let Expr::Scope { statements, .. } = &module.functions[0].body else {
            panic!("expected a tuple binding")
        };
        let ScopeStatement::Let(binding) = &statements[0] else {
            panic!("expected local let");
        };
        assert!(matches!(&binding.value, Expr::Tuple(fields) if fields.len() == 4096));
        Ok(())
    }

    #[test]
    fn map_lambdas_parse_scopes_annotations_and_ranges() -> Result<(), String> {
        let module = parse_module(
            r#"
block wrapper(clk, xs: (u8, u8)[2]) -> u8[2] {
    map({ let ys = xs; ys }, ((|p: (u8, u8),| -> u8 {
        let (a, b) = p;
        a | b
    })),)
}
fn visit() -> u8[3] {
    map(((u8:1..=u8:3)), |_| u8:4)
}
"#,
        )?;
        let Expr::Map(mapped) = &module.blocks[0].output else {
            panic!("expected an inline map")
        };
        assert!(matches!(
            mapped.iterable,
            ForIterable::Array(Expr::Scope { .. })
        ));
        assert_eq!(mapped.parameter, "p");
        assert!(matches!(&mapped.parameter_type, Some(Type::Tuple(items)) if items.len() == 2));
        assert_eq!(
            mapped.result_type,
            Some(Type::Bits {
                signed: false,
                width: 8
            })
        );
        assert!(matches!(mapped.body, Expr::Scope { .. }));
        let Expr::Map(mapped) = &module.functions[0].body else {
            panic!("expected a map over a range")
        };
        assert!(matches!(
            mapped.iterable,
            ForIterable::Range {
                inclusive: true,
                ..
            }
        ));
        assert_eq!(mapped.parameter, "_");
        assert_eq!(mapped.parameter_type, None);
        assert_eq!(mapped.result_type, None);
        assert!(matches!(mapped.body, Expr::Literal { .. }));
        Ok(())
    }

    #[test]
    fn block_map_callbacks_use_function_tokens_only_inside_the_callback() -> Result<(), String> {
        parse_module(
            r#"
block b(clk, xs: u8[2], x: u8) -> u8[2] {
    let mapped = map(if x!=u8:0 { /* BX */ xs } else { xs }, ((|x| {
        let a!=x;
        map([a!], |y| { let b!=y; b! })[u32:0]
    })),);
    if x!=u8:0 { /* BX */ mapped } else { xs }
}
"#,
        )?;
        assert!(
            parse_module("block b(clk, xs:u8[2]) -> bool[2] { map(xs, |x| x!=u8:0) }").is_err()
        );
        let commented = "block b(clk, xs:u8[2]) -> u8[2] {\n    map(xs, |x| {\n        /* comment */ x\n    })\n}";
        assert_eq!(
            parse_module(commented).unwrap_err(),
            "3:9: use a // comment in a function"
        );
        Ok(())
    }

    #[test]
    fn fold_callbacks_preserve_block_and_function_grammars() -> Result<(), String> {
        let module = parse_module(
            r#"
block wrapper(clk, xs: u8[2], x: u16) -> u16 {
    rfold(xs, if x!=u16:0 { /* BX */ x } else { u16:0 }, ((|a:u16, e,| -> u16 {
        let v!=e;
        a | (v! as u16)
    })),)
}
"#,
        )?;
        let Expr::For(fold) = &module.blocks[0].output else {
            panic!("expected a counted loop");
        };
        assert_eq!(fold.accumulator, BindingPattern::Name("a".into()));
        assert_eq!(fold.element, BindingPattern::Name("e".into()));
        let carry = Type::Bits {
            signed: false,
            width: 16,
        };
        assert_eq!(
            fold.syntax,
            ForSyntax::Callback(FoldCallback {
                reverse: true,
                accumulator_type: Some(carry.clone()),
                element_type: None,
                result_type: Some(carry),
            })
        );
        assert!(matches!(fold.seed, Expr::If { .. }));
        assert!(matches!(fold.body, Expr::Scope { .. }));
        Ok(())
    }

    #[test]
    fn function_and_forward_block_declarations_can_shadow_fold() -> Result<(), String> {
        let module = parse_module(
            r#"
fn before(xs:u8[2]) -> u8 { fold(xs, u8:0, |a, x| a + x) }
block wrapper(clk, a:u8, b:u8) -> u8 { fold(a, b, (a | b)) }
fn fold(a:u8, b:u8, c:u8) -> u8 { a + b + c }
fn after(a:u8, b:u8) -> u8 { fold(a, b, (a | b)) }
"#,
        )?;
        assert!(matches!(&module.functions[0].body, Expr::For(fold) if fold.callback().is_some()));
        for call in [&module.blocks[0].output, &module.functions[2].body] {
            assert!(
                matches!(call, Expr::Call { name, args, .. } if name == "fold"
                && matches!(args.as_slice(), [Expr::Name(_), Expr::Name(_), Expr::Binary { .. }]))
            );
        }
        Ok(())
    }

    #[test]
    fn fold_lambda_parameters_shadow_names_after_their_own_annotations() -> Result<(), String> {
        let module = parse_module(
            r#"
fn step(a: u32, x: u32) -> u32 { a + x }
fn sum(xs: u8[1]) -> u8 {
    fold(xs, u8:0,
        |fold: uN[fold([u32:8], u32:0, step)],
         rfold: uN[rfold([u32:8], u32:0, step)]| fold + rfold)
}
const_assert!(sum([u8:7]) == u8:7);
"#,
        )?;
        crate::check_module(&module)?;
        Ok(())
    }

    #[test]
    fn ordinary_calls_named_map_and_bitwise_or_remain_unambiguous() -> Result<(), String> {
        let module = parse_module(
            r#"
fn map(x: u8, y: u8) -> u8 { x + y }
block wrapper(clk, x: u8, y: u8) -> u8 { map(x, (x | y)) }
"#,
        )?;
        let Expr::Call { name, args, .. } = &module.blocks[0].output else {
            panic!("expected an ordinary call")
        };
        assert_eq!(name, "map");
        assert!(matches!(&args[..], [Expr::Name(_), Expr::Binary { .. }]));
        Ok(())
    }

    #[test]
    fn shadowed_map_calls_keep_ordinary_block_operand_grammar() -> Result<(), String> {
        for operand in [
            "unroll_for! (i, a) in u8:0..u8:1 { let v = a + i; v }(x) + u8:1",
            "{ let y = x; { y } }",
            "if true { if true { () }; x } else { x }",
            "map([x], |v| (if true { () }, v).1)[u32:0]",
            "u8:1..=u8:2",
        ] {
            let source = format!(
                "block m(clk, x: u8) -> u8 {{ map({operand}, x) }}\n\
                 block n(clk, x: u8) -> u8 {{ other({operand}, x) }}\n\
                 fn map(a: u8, b: u8) -> u8 {{ a + b }}"
            );
            let module = parse_module(&source)?;
            let (Expr::Call { args: map, .. }, Expr::Call { args: other, .. }) =
                (&module.blocks[0].output, &module.blocks[1].output)
            else {
                panic!("expected ordinary calls with {operand}")
            };
            assert_eq!(map, other, "{operand}");
        }
        Ok(())
    }

    #[test]
    fn block_map_grammar_distinguishes_loop_and_lambda_annotations() -> Result<(), String> {
        let source = r#"
fn id(x: u32) -> u32 { x }
block sample(clk, x: u8) -> u8 {
    unroll_for! (map, a): (uN[map({[u32:8]}, id)[u32:0]], u8) in u8:0..u8:1 { a }(x)
}
"#;
        parse_module(source)?;
        // An existing local still requires ordinary (unbraced) arguments.
        assert!(parse_module(&source.replace("unroll_for!", "let map = x; unroll_for!")).is_err());

        // In contrast, a map lambda parameter shadows the builtin immediately.
        let module = parse_module(
            r#"
fn id(x: u32) -> u32 { x }
block sample(clk, x: u8) -> u8[1] {
    map([x], |map: uN[map(u32:8..u32:9, id)[u32:0]]| map)
}
"#,
        )?;
        let Expr::Map(mapped) = &module.blocks[0].output else {
            panic!("expected an inline map");
        };
        let Some(Type::ParametricBits { width, .. }) = &mapped.parameter_type else {
            panic!("expected a computed parameter width");
        };
        assert!(matches!(width.as_ref(), Expr::Index { value, .. }
            if matches!(value.as_ref(), Expr::Call { name, .. } if name == "map")));
        Ok(())
    }

    #[test]
    fn block_map_grammar_follows_imports_externs_and_callback_formals() -> Result<(), String> {
        for (formals, declaration) in [
            ("", "extern fn map(a:u8, b:u8) -> u8;"),
            ("", "block map(clk, a:u8, b:u8) -> u8 { a }"),
            ("<map: fn(u8, u8) -> u8>", ""),
        ] {
            let source = format!(
                "block apply{formals}(clk, x:u8) -> u8 {{ map({{ u8:0 }}, x) }}\n{declaration}"
            );
            assert!(parse_module(&source).is_err(), "{source}");
            parse_module(&source.replace("{ u8:0 }", "u8:0"))?;
        }
        // Both ordinary-call probes fail at the braced operand. The first
        // probe must restore the map binding before the second call.
        let later_use = r#"
block apply(clk, x: u8) -> u8[1] {
    let a = map({[x]}, step);
    map({a}, step)
}
use ops::{other, map};
"#;
        let parsed = parse_module(later_use)?;
        assert!(matches!(
            &parsed.blocks[0].statements[0],
            Stmt::Let {
                value: Expr::NamedMap { .. },
                ..
            }
        ));
        assert!(matches!(parsed.blocks[0].output, Expr::NamedMap { .. }));
        parse_module(
            "extern fn map::step(x:u8) -> u8; block apply(clk,x:u8) -> u8[1] { map({[x]}, map::step) }",
        )?;
        Ok(())
    }

    #[test]
    fn named_maps_preserve_call_syntax_for_arrays_and_grouped_ranges() -> Result<(), String> {
        let module = parse_module(
            r#"
fn by_range() -> u8[3] { map(((u8:1..=u8:3)), (helpers::twice),) }
fn by_array(xs: u8[3]) -> u8[3] { map(map(xs, twice), helpers::twice) }
"#,
        )?;
        let Expr::NamedMap {
            target,
            iterable,
            callback,
            parametrics,
            ..
        } = &module.functions[0].body
        else {
            panic!("expected a map over a range")
        };
        assert_eq!(target, "map");
        assert_eq!(callback, "helpers::twice");
        assert!(parametrics.is_empty());
        assert!(matches!(
            iterable.as_ref(),
            ForIterable::Range {
                inclusive: true,
                ..
            }
        ));
        let Expr::Call { name, args, .. } = &module.functions[1].body else {
            panic!("expected an ordinary call")
        };
        assert_eq!(name, "map");
        assert!(
            matches!(&args[..], [Expr::Call { name, args, .. }, Expr::Name(callback)]
            if name == "map" && callback == "helpers::twice"
            && matches!(&args[..], [Expr::Name(xs), Expr::Name(f)] if xs == "xs" && f == "twice"))
        );
        Ok(())
    }

    #[test]
    fn range_values_have_lower_precedence_than_binary_and_postfix_operators() -> Result<(), String>
    {
        let module = parse_module(
            r#"
fn bounds(a: bool, b: bool) -> bool[1] { a || b ..= a && b }
fn nested(xs: u8[3]) -> u8 { f((u8:0..xs[u32:0])[u32:1], [u8:2..u8:3]) }
fn endpoint() -> u8[2] { (u8:1..u8:2)[u32:0]..u8:3 }
fn map(xs: u8[2], x: u8) -> u8 { x }
fn shadowed() -> u8 { map(u8:1..u8:3, u8:4 + u8:5) }
fn unary() -> s8[2] { -if true { s8:-1 } else { s8:0 } .. s8:3 }
"#,
        )?;
        assert!(
            matches!(&module.functions[0].body, Expr::Range { start, limit, inclusive: true }
            if matches!(start.as_ref(), Expr::Binary { op: BinaryOp::LogicalOr, .. })
            && matches!(limit.as_ref(), Expr::Binary { op: BinaryOp::LogicalAnd, .. }))
        );
        let Expr::Call { args, .. } = &module.functions[1].body else {
            panic!("expected a call with an indexed range and an array of ranges");
        };
        assert!(
            matches!(&args[..], [Expr::Index { value, .. }, Expr::Array(items)]
            if matches!(value.as_ref(), Expr::Range { limit, inclusive: false, .. }
                if matches!(limit.as_ref(), Expr::Index { .. }))
            && matches!(&items[..], [Expr::Range { inclusive: false, .. }]))
        );
        assert!(
            matches!(&module.functions[2].body, Expr::Range { start, .. }
            if matches!(start.as_ref(), Expr::Index { value, .. } if matches!(value.as_ref(), Expr::Range { .. })))
        );
        assert!(matches!(&module.functions[4].body, Expr::Call { args, .. }
            if matches!(&args[..], [Expr::Range { .. }, Expr::Binary { op: BinaryOp::Add, .. }])));
        assert!(
            matches!(&module.functions[5].body, Expr::Unary { value, .. }
            if matches!(value.as_ref(), Expr::Range { start, .. } if matches!(start.as_ref(), Expr::If { .. })))
        );
        for malformed in ["0..1..2", "0..=1..2", "0..1..=2", "0..", "..1", "0...1"] {
            assert!(
                parse_module(&format!("fn f() -> () {{ {malformed} }}")).is_err(),
                "{malformed}"
            );
        }
        Ok(())
    }

    #[test]
    fn derived_to_bits_preserves_field_access_and_function_names() -> Result<(), String> {
        let module = parse_module(
            r#"
#[allow(useless_struct_splat)]
#[derive(ToBits, ToBits)]
pub struct Sample { to_bits: u8 }
struct Plain { x: u8 }
fn to_bits(x: Sample) -> u8 { x.to_bits }
fn pack(x: Sample) -> (u8, u8) { (x.to_bits(), to_bits(x)) }
"#,
        )?;
        assert!(module.structs[0].public && module.structs[0].derives_to_bits);
        assert!(!module.structs[1].derives_to_bits);
        assert!(
            matches!(&module.functions[0].body, Expr::Field { name: field, .. } if field.name == "to_bits")
        );
        let Expr::Tuple(values) = &module.functions[1].body else {
            panic!("expected a pair");
        };
        assert!(matches!(&values[0], Expr::TypeBuiltin { name, types, args }
            if name == "to_bits" && types.is_empty() && args == &[Expr::Name("x".into())]));
        assert!(matches!(&values[1], Expr::Call { name, .. } if name == "to_bits"));
        for source in [
            "#[derive(ToBits)] fn f() {}",
            "#[derive(ToBits)]",
            "#[derive(ToBits,)] struct S {}",
            "#[derive(ToBits)] #[derive(ToBits)] struct S {}",
            "#[derive(Other)] struct S {}",
            "fn f(x: Sample) -> u8 { x.to_bits(x) }",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
        Ok(())
    }

    #[test]
    fn derived_from_bits_preserves_fields_and_ordinary_calls() -> Result<(), String> {
        let module = parse_module(
            r#"
#[derive(FromBits, ToBits)]
struct S { from_bits: u8 }
#[derive(FromBits)] struct Decode { v: u8 }
fn from_bits(x: u8) -> u8 { x }
fn unpack(x: u8) -> (u8, u8, u8) {
    (S::from_bits(x).from_bits, from_bits(x), helpers::from_bits(x))
}
fn generic<T: type>(x: u8) -> T { T::from_bits(x) }
extern fn S::from_bits(x: u8) -> u8;
block ordinary(clk, x: u8) -> u8 { S::from_bits(x) }
"#,
        )?;
        assert!(module.structs[0].derives_to_bits && module.structs[0].derives_from_bits);
        assert!(!module.structs[1].derives_to_bits && module.structs[1].derives_from_bits);
        let Expr::Tuple(values) = &module.functions[1].body else {
            panic!("expected three calls");
        };
        let Expr::Field { value, name: field } = &values[0] else {
            panic!("expected a field projection");
        };
        assert_eq!(field.name, "from_bits");
        for (call, target) in [(value.as_ref(), "S"), (&module.functions[2].body, "T")] {
            assert!(matches!(call, Expr::TypeBuiltin { name, types, args }
                if name == "from_bits" && types == &[Type::Named(target.into())]
                && args == &names(["x"])));
        }
        assert!(matches!(&values[1], Expr::Call { name, .. } if name == "from_bits"));
        assert!(matches!(&values[2], Expr::Call { name, .. } if name == "helpers::from_bits"));
        assert!(
            matches!(&module.blocks[0].output, Expr::Call { name, .. } if name == "S::from_bits")
        );
        for source in [
            "#[derive(FromBits)] type Alias = u8;",
            "#[derive(FromBits,)] struct S {}",
            "#[derive(FromBits)] #[derive(ToBits)] struct S {}",
            "#[derive(ToBits, Other)] struct S {}",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
        Ok(())
    }

    #[test]
    fn associated_from_bits_call_and_map_keep_the_same_specialization() -> Result<(), String> {
        let module = parse_module(
            r#"
use lib;
fn decode(x: u8) -> lib::Pair<3, 5> { lib::Pair<3, 5>::from_bits(x) }
fn many(xs: u8[2]) -> lib::Pair<3, 5>[2] { map(xs, ((lib::Pair::<3, 5>::from_bits))) }
"#,
        )?;
        let Expr::Map(map) = &module.functions[1].body else {
            panic!("expected associated function");
        };
        assert!(map.parameter_type.is_none());
        for (call, argument) in [
            (&module.functions[0].body, "x"),
            (&map.body, map.parameter.as_str()),
        ] {
            let Expr::TypeBuiltin { name, types, args } = call else {
                panic!("expected a typed decoder");
            };
            assert_eq!(name, "from_bits");
            assert_eq!(
                types,
                &[Type::Applied {
                    name: "lib::Pair".into(),
                    args: vec![3, 5]
                }]
            );
            assert_eq!(args, &names([argument]));
        }
        Ok(())
    }

    #[test]
    fn associated_to_bits_map_callbacks_keep_the_receiver_type() -> Result<(), String> {
        let module = parse_module(
            r#"
struct Sample<N: u32> { v: uN[N] }
fn map_width<N:u32>(xs: Sample<N>[2]) -> uN[N][2] { map(xs, ((Sample<N>::to_bits)),) }
extern fn helpers::to_bits(x: u8) -> u8;
block use_function(clk, xs: u8[2]) -> u8[2] { map(xs, helpers::to_bits) }
"#,
        )?;
        let Expr::Map(map) = &module.functions[0].body else {
            panic!("expected associated method");
        };
        assert!(
            matches!(&map.parameter_type, Some(Type::ParametricStruct { name, args })
            if name == "Sample" && args == &[Expr::Name("N".into())])
        );
        assert!(matches!(&map.body, Expr::TypeBuiltin { name, args, .. }
            if name == "to_bits" && args == &[Expr::Name(map.parameter.clone())]));
        assert!(
            matches!(&module.blocks[0].output, Expr::Call { name, args, .. }
            if name == "map" && matches!(&args[1], Expr::Name(name) if name == "helpers::to_bits"))
        );
        Ok(())
    }

    #[test]
    fn named_map_callbacks_accept_explicit_parametric_arguments() -> Result<(), String> {
        let module = parse_module(
            r#"
use lib;
fn f<N:u32>(x:uN[N])->uN[N] { x }
fn by_array<K:u32>(xs:u8[2])->u8[2] { map(xs, f<{K + u32:1}>) }
fn by_range()->u8[2] { map(u8:0..u8:2, ((lib::f<8,>)),) }
block before(clk, xs:u8[2])->u8[2] { map(xs, f<8>) }
"#,
        )?;
        let Expr::NamedMap {
            iterable,
            callback,
            parametrics,
            ..
        } = &module.functions[1].body
        else {
            panic!("expected an explicit specialization on the map callback");
        };
        assert!(matches!(iterable.as_ref(), ForIterable::Array(Expr::Name(name)) if name == "xs"));
        assert_eq!(callback, "f");
        assert!(matches!(
            &parametrics[..],
            [Expr::Binary {
                op: BinaryOp::Add,
                ..
            }]
        ));
        assert!(
            matches!(&module.functions[2].body, Expr::NamedMap { callback, parametrics, .. }
            if callback == "lib::f" && matches!(&parametrics[..], [Expr::Literal { ty: None, text }] if text == "8"))
        );
        assert!(
            matches!(&module.blocks[0].output, Expr::NamedMap { callback, .. } if callback == "f")
        );
        assert!(parse_module("fn g()->u8 { f<8> }").is_err());
        let shadowed =
            parse_module("fn map(x:u8, b:bool)->u8{x} block b(clk,x:u8,y:u8)->u8{map(x, x < y)}")?;
        assert!(matches!(&shadowed.blocks[0].output, Expr::Call { args, .. }
            if matches!(&args[1], Expr::Binary { op: BinaryOp::Lt, .. })));
        Ok(())
    }

    #[test]
    fn map_lambda_grammar_rejects_invalid_binders_and_hardware_statements() {
        for value in [
            "map(xs, || u8:0)",
            "map(xs, |a, b| a)",
            "map(xs, |(a, b)| a)",
            "map(xs, |self| self)",
            "map(xs, |out| out)",
            "map(xs, |_| _)",
            "map(xs, |x| -> u8 x)",
            "map(xs, |x| { reg state: u8; x })",
            "map(xs, |x| { state := x; x })",
            "map(xs, |x| x, xs)",
            "other(xs, |x| x)",
            "lib::map(xs, |x| x)",
            "|x| x",
        ] {
            assert!(
                parse_module(&format!("block b(clk, xs: u8[2]) -> u8[2] {{ {value} }}")).is_err(),
                "{value}"
            );
        }
        assert!(parse_module("fn f(xs: u8[2]) -> u8[2] { map(xs, |c| c.out) }").is_err());
        assert!(parse_module(
            "struct Sample { out: u8 } block b(clk, xs: Sample[2]) -> u8[2] { map(xs, |c| c.out) }"
        ).is_ok());
    }

    #[test]
    fn counted_loops_parse_array_values_and_nested_tuple_binders() -> Result<(), String> {
        let module = parse_module(
            r#"
fn fold(xs: (u8, u16, u8)[2]) -> (u8, u8) {
    for ((x, .., y), (a, b)): ((u8, u16, u8), (u8, u8)) in ((), xs).1 {
        let next = (a + x, b + y);
        next
    }((u8:0, u8:0))
}
block wrapper(clk, xs: u8[2]) -> u8 {
    for (i, acc) in xs { let step = { let j = i; j }; acc + step }(u8:0)
}
"#,
        )?;
        let Expr::For(fold) = &module.functions[0].body else {
            panic!("expected a counted loop")
        };
        assert_eq!(
            fold.element,
            BindingPattern::Tuple(vec![
                BindingPattern::Name("x".into()),
                BindingPattern::Rest,
                BindingPattern::Name("y".into())
            ])
        );
        assert!(matches!(&fold.accumulator, BindingPattern::Tuple(fields) if fields.len() == 2));
        assert!(
            matches!(&fold.syntax, ForSyntax::Counted(Some((Type::Tuple(items), Type::Tuple(carry)))) if items.len() == 3 && carry.len() == 2)
        );
        assert!(
            matches!(&fold.iterable, ForIterable::Array(Expr::Field { name: field, .. }) if field.name == "1")
        );
        assert!(matches!(fold.body, Expr::Scope { .. }));
        let Expr::For(fold) = &module.blocks[0].output else {
            panic!("expected a counted loop")
        };
        assert!(matches!(&fold.iterable, ForIterable::Array(Expr::Name(name)) if name == "xs"));
        assert!(matches!(fold.body, Expr::Scope { .. }));
        Ok(())
    }

    #[test]
    fn counted_ranges_preserve_endpoints_and_inclusivity_through_parentheses() -> Result<(), String>
    {
        for (range, inclusive) in [
            ("u8:1..u8:3", false),
            ("(u8:1)..=(u8:3)", true),
            ("((u8:1..u8:3))", false),
            ("((u8:1)..=u8:3)", true),
        ] {
            let module = parse_module(&format!(
                "fn f() -> () {{ for (_, ()) in {range} {{ }}(()) }}"
            ))?;
            let Expr::For(fold) = &module.functions[0].body else {
                panic!("expected a counted loop")
            };
            assert!(matches!(&fold.iterable, ForIterable::Range {
                start: Expr::Literal { text: start, .. },
                limit: Expr::Literal { text: end, .. }, inclusive: flag
            } if start == "1" && end == "3" && *flag == inclusive));
        }
        Ok(())
    }

    #[test]
    fn counted_loop_binders_and_precedence_follow_dslx_functions() -> Result<(), String> {
        for expr in [
            "for pair in xs { pair.0 }(u8:0)",
            "for (i, ..) in xs { i }(u8:0)",
            "for ((i, _), i) in xs { i }(u8:0)",
            "for (i, acc): (u8, u8) in xs { acc }",
            "for (i, acc) in xs { acc := i; acc }(u8:0)",
            "for (i, acc) in xs { acc }(u8:0) + u8:1",
        ] {
            assert!(
                parse_module(&format!("fn f(xs:u8[2]) -> u8 {{ {expr} }}")).is_err(),
                "{expr}"
            );
        }
        for expr in [
            "(for (i, acc) in xs { acc }(u8:0)) + u8:1",
            "u8:1 + for (i, acc) in xs { acc }(u8:0)",
        ] {
            assert!(
                parse_module(&format!("fn f(xs:u8[2]) -> u8 {{ {expr} }}")).is_ok(),
                "{expr}"
            );
        }
        // Without a seed, (i, acc) destructures the element. It cannot
        // destructure a scalar or return a non-unit accumulator.
        let missing_seed = parse_module("fn f(xs:u8[2]) -> u8 { for (i, acc) in xs { acc } }")?;
        assert!(crate::check_module(&missing_seed).is_err());
        let grouped =
            parse_module("fn f(xs:u8[2]) -> u8 { { for (i, acc) in xs { acc + i }(u8:0) } }")?;
        assert!(matches!(&grouped.functions[0].body, Expr::For(_)));
        // Existing BX block names and calls spelled 'for' remain unambiguous.
        assert!(parse_module("block b(clk, for:u8) -> u8 { for }").is_ok());
        assert!(parse_module("block b(clk, x:u8) -> u8 { let y = for(x); y }").is_ok());
        Ok(())
    }

    #[test]
    fn parses_annotated_and_nested_unrolls_with_aggregate_seeds() {
        let module = parse_module(
            r#"
            block fold(clk, bounds: (u8, u8)) -> u8[2] {
                unroll_for! (_, acc): (u8, u8[2]) in bounds.0..bounds.1 {
                    let value: u8 = unroll_for! (i, sum) in 0..2 { sum + i }(u8:0);
                    update(acc, u32:0, value)
                }(zero!<u8[2]>())
            }
            "#,
        )
        .unwrap();
        let Expr::UnrollFor(fold) = &module.blocks[0].output else {
            panic!("expected outer fold");
        };
        let byte = Type::Bits {
            signed: false,
            width: 8,
        };
        let array = &module.blocks[0].result;
        assert_eq!(fold.element, BindingPattern::Name("_".into()));
        assert_eq!(fold.accumulator, BindingPattern::Name("acc".into()));
        assert_eq!(fold.annotation, Some((byte.clone(), array.clone())));
        assert!(matches!(&fold.iterable, ForIterable::Range {
            start: Expr::Field { name: start, .. }, limit: Expr::Field { name: limit, .. }, inclusive: false
        } if start.name == "0" && limit.name == "1"));
        let [
            Stmt::Let {
                name: binding,
                ty,
                value: Expr::UnrollFor(inner),
                ..
            },
        ] = &fold.body[..]
        else {
            panic!("expected a let initialized with the inner fold");
        };
        assert_eq!(binding.name, "value");
        assert_eq!(ty, &Some(byte));
        assert_eq!(inner.element, BindingPattern::Name("i".into()));
        assert_eq!(inner.accumulator, BindingPattern::Name("sum".into()));
        assert_eq!(inner.annotation, None);
        assert!(
            matches!(&fold.result, Expr::Call { name, args, .. } if name == "update" && args.len() == 3)
        );
        assert_eq!(
            fold.seed,
            Expr::Zero {
                site: Default::default(),
                ty: array.clone()
            }
        );
    }

    #[test]
    fn duplicate_unroll_binders_are_invalid_even_in_a_zero_trip_body() {
        let source = r#"block b(clk) -> u8 {
  unroll_for! (_, _) in u32:0..u32:0 {
    unroll_for! (i, i) in u32:0..u32:1 { u8:1 }(u8:0)
  }(u8:0)
}"#;
        assert_eq!(
            parse_module(source).unwrap_err(),
            "3:21: duplicate loop binding 'i'"
        );
        assert!(parse_module(&source.replace("(i, i)", "(_, _)")).is_ok());
    }

    #[test]
    fn unrolled_ranges_keep_projections_and_fold_operators_in_the_start_operand()
    -> Result<(), String> {
        for start in [
            "Bounds { first: u8:1 }.first",
            "({ let p = (u8:1, u8:2); p }).0",
            "unroll_for! (_, a) in u8:0..u8:1 { a }(u8:0) + u8:1",
        ] {
            let source = format!(
                "struct Bounds {{ first: u8 }} fn f() -> u8 {{ unroll_for! (i, a) in {start}..=u8:3 {{ i + a }}(u8:0) }}"
            );
            let module = parse_module(&source)?;
            let Expr::UnrollFor(fold) = &module.functions[0].body else {
                panic!("expected an unrolled range");
            };
            assert!(matches!(
                &fold.iterable,
                ForIterable::Range {
                    start: Expr::Field { .. } | Expr::Binary { .. },
                    inclusive: true,
                    ..
                }
            ));
        }
        Ok(())
    }

    #[test]
    fn rejects_malformed_folds_and_zeros() {
        let truncated = "block b(clk) -> u32 { unroll_for! ((i,";
        assert_eq!(
            parse_module(truncated).unwrap_err(),
            format!(
                "1:{}: expected identifier, found 'end of input'",
                truncated.len() + 1
            ),
        );
        for expr in [
            "unroll_for! (i) in 0..2 { i }(0)",
            "unroll_for! (i', a) in 0..2 { i' + a }(0)",
            "unroll_for! (i, a!) in 0..2 { i + a! }(0)",
            "unroll_for! (i, a): (u32,) in 0..2 { a }(0)",
            "unroll_for! ((i, .., ..), a) in xs { a }(0)",
            "unroll_for! ((i, j), (j, acc)) in xs { acc }(0)",
            "unroll_for! (i, a) in { let p = (u8:1, u8:2); p }.0..u8:3 { i + a }(u8:0)",
            "unroll_for! (i, a) in 0 . . 2 { a }(0)",
            "unroll_for! (i, a) in 0..2 { a := 0; a }(0)",
            "unroll_for! (i, a) in 0..2 { reg r: u32; r }(0)",
            "unroll_for! (i, a) in 0..2 { let x = a; }(0)",
            "unroll_for! (i, a) in 0..2 { a }",
            "zero!<,>()",
            "zero!<u32>",
            "zero!<u32>(1)",
        ] {
            let source = format!("block b(clk) -> u32 {{ {expr} }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn unroll_height_includes_let_initializers_and_wire_drivers() {
        for binding in ["let x", "let x: u32; x"] {
            let source = format!(
                "block b(clk) -> u32 {{ unroll_for! (i, a) in 0..1 {{ {binding} = {}i; a }}(0) }}",
                "i + ".repeat(MAX_SYNTAX_DEPTH - 1),
            );
            assert!(
                parse_module(&source)
                    .unwrap_err()
                    .contains("expression tree exceeds")
            );
        }
    }

    #[test]
    fn unroll_wire_spans_do_not_change_expression_identity() -> Result<(), String> {
        let expr = "unroll_map! x in xs { let w: u8; w = x; w }";
        let source = format!(
            r#"
block a(clk, xs: u8[2]) -> u8[2] {{ {expr} }}
block b(clk, xs: u8[2]) -> u8[2] {{ {expr} }}
"#
        );
        let module = parse_module(&source)?;
        for block in &module.blocks {
            let Expr::UnrollMap(map) = &block.output else {
                panic!("expected a map");
            };
            let spans = map.body_spans.as_deref().unwrap();
            let driver = spans.statements[1];
            assert_eq!(&source[driver.start..driver.end], "w = x;");
            assert_eq!(&source[spans.output.start..spans.output.end], "w");
        }
        assert_eq!(module.blocks[0].output, module.blocks[1].output);
        Ok(())
    }

    #[test]
    fn test_loop_wire_does_not_retain_source_for_the_next_block() -> Result<(), String> {
        let module = parse_module(
            r#"
#[test] block example() {
    let xs = unroll_map! x in u8:0..u8:1 { let w: u8; w = x; w };
    assert_eq(xs, [u8:0]);
}
block delay(clk, x: u8) -> u8 { reg q: u8; q := x; q }
"#,
        )?;
        assert!(module.blocks[0].source.is_none());
        Ok(())
    }

    #[test]
    fn pure_unroll_bodies_reject_wire_declarations_and_drivers() {
        for body in ["let w: u8; w = x; w", "x = x; x"] {
            let source = format!("fn f(xs: u8[2]) -> u8[2] {{ unroll_map! x in xs {{ {body} }} }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn packed_slices_follow_array_indexing_and_take_an_offset_expression() {
        let module = parse_module(
            "block b(clk, words: u16[2], i: u1, offset: u4) -> u8 { words[i][offset + u4:1+:uN[8]] }",
        )
        .unwrap();
        let Expr::WidthSlice {
            value,
            start,
            width,
        } = &module.blocks[0].output
        else {
            panic!("expected width slice");
        };
        assert!(matches!(value.as_ref(), Expr::Index { .. }));
        assert!(matches!(
            start.as_ref(),
            Expr::Binary {
                op: BinaryOp::Add,
                ..
            }
        ));
        assert_eq!(
            *width,
            WidthSliceType::Bits {
                signed: Box::new(Expr::Bool(false)),
                bit_count: Box::new(Expr::Literal {
                    ty: None,
                    text: "8".into()
                })
            }
        );
    }

    #[test]
    fn negative_number_tokens_are_distinct_from_unary_negation() {
        let module = parse_module(
            "block b(clk, x: u8) -> (u1, u1, u1) { (x[-0+:u1], x[- 0+:u1], x[-(0)+:u1]) }",
        )
        .unwrap();
        let Expr::Tuple(items) = &module.blocks[0].output else {
            panic!("expected tuple of slices");
        };
        let starts: Vec<_> = items
            .iter()
            .map(|expr| {
                let Expr::WidthSlice { start, .. } = expr else {
                    panic!("expected slice");
                };
                start.as_ref()
            })
            .collect();
        assert!(matches!(starts[0], Expr::Literal { ty: None, text } if text == "-0"));
        for expr in &starts[1..] {
            assert!(matches!(
                expr,
                Expr::Unary {
                    op: UnaryOp::Neg,
                    ..
                }
            ));
        }
    }

    #[test]
    fn parses_parametric_slice_types_and_parenthesized_sources() {
        let module = parse_module(
            r#"block b(clk, en: bool, x: xN[false][0x10]) -> (u4, s4) {
                ((if en { x } else { u16:0 })[0+:bits[0b100]],
                 (u8:0xff)[1+:xN[!false][2 + 2]])
            }"#,
        )
        .unwrap();
        let Expr::Tuple(items) = &module.blocks[0].output else {
            panic!("expected tuple");
        };
        assert!(
            matches!(&items[0], Expr::WidthSlice { value, .. } if matches!(value.as_ref(), Expr::If { .. }))
        );
        let Expr::WidthSlice {
            width: WidthSliceType::Bits { signed, bit_count },
            ..
        } = &items[1]
        else {
            panic!("expected parametric slice type");
        };
        assert!(matches!(
            signed.as_ref(),
            Expr::Unary {
                op: UnaryOp::Not,
                ..
            }
        ));
        assert!(matches!(
            bit_count.as_ref(),
            Expr::Binary {
                op: BinaryOp::Add,
                ..
            }
        ));
    }

    #[test]
    fn annotations_take_parenthesized_literal_terms() {
        for (offset, text) in [
            ("u8:((2))", "2"),
            ("u8:('a')", "0x61"),
            ("u8:(false)", "0b0"),
            ("u8:(u3:65)", "65"),
        ] {
            let source = format!("block b(clk, x: u8) -> u1 {{ x[{offset}+:u1] }}");
            let module = parse_module(&source).unwrap();
            let Expr::WidthSlice { start, .. } = &module.blocks[0].output else {
                panic!("expected width slice");
            };
            assert_eq!(
                start.as_ref(),
                &Expr::Literal {
                    ty: Some(Type::Bits {
                        signed: false,
                        width: 8,
                    }),
                    text: text.into(),
                }
            );
        }
        for expr in [
            "x[u8:(x)+:u1]",
            "x[u8:(1 + 1)+:u1]",
            "x[u8:(- 1)+:u1]",
            "x[u8:(2,)+:u1]",
            "u8:(2)[0+:u1]",
        ] {
            let source = format!("block b(clk, x: u8) -> u1 {{ {expr} }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
        assert!(parse_module("block b(clk) -> u1 { (u8:(2))[0+:u1] }").is_ok());
    }

    #[test]
    fn tuple_projections_use_unsigned_u32_literal_indices() {
        for spelling in ["1", "0x_01_", "0b_0__1_"] {
            let source = format!("block b(clk, pair: (u8, u8)) -> u8 {{ pair.{spelling} }}");
            let module = parse_module(&source).unwrap();
            assert!(
                matches!(&module.blocks[0].output, Expr::Field { name: field, .. } if field.name == "1"),
                "{spelling}"
            );
        }
        for spelling in ["-0", "-1", "01", "0b2", "0x__", "0x1_0000_0000", "'a'"] {
            let source = format!("block b(clk, pair: (u8, u8)) -> u8 {{ pair.{spelling} }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn groups_casts_and_operators_like_dslx() {
        let module =
            parse_module("block b(clk, x: s8, y: u16, z: u16) -> u16 { -x as u16 + y * z }")
                .unwrap();
        let Expr::Binary { op, left, right } = &module.blocks[0].output else {
            panic!("expected addition");
        };
        assert_eq!(*op, BinaryOp::Add);
        assert!(
            matches!(left.as_ref(), Expr::Cast { value, .. } if matches!(value.as_ref(), Expr::Unary { op: UnaryOp::Neg, .. }))
        );
        assert!(matches!(
            right.as_ref(),
            Expr::Binary {
                op: BinaryOp::Mul,
                ..
            }
        ));
    }

    #[test]
    fn slice_numbers_follow_dslx_radix_and_separator_rules() {
        for literal in ["0", "19", "0x_f__f_", "0b_10__1_"] {
            let source = format!("block b(clk, x: uN[{literal}]) -> u1 {{ x[{literal}+:u1] }}");
            assert!(parse_module(&source).is_ok(), "{source}");
        }
        // The keyword after a decimal or binary literal starts a new token.
        for offset in ["1as u8", "0b1as u8"] {
            let source = format!("block b(clk, x: u8) -> u1 {{ x[{offset}+:u1] }}");
            assert!(parse_module(&source).is_ok(), "{source}");
        }
        for literal in [
            "00", "08", "1_0", "0_1", "0x__", "0b_", "0o10", "0B1", "0X8",
        ] {
            for source in [
                format!("block b(clk, x: u8) -> u1 {{ x[{literal}+:u1] }}"),
                format!("block b(clk, x: uN[{literal}]) -> u1 {{ x[0+:u1] }}"),
            ] {
                assert!(parse_module(&source).is_err(), "{source}");
            }
        }
        assert!(fixed_width("u08").is_none());
    }

    #[test]
    fn byte_characters_preserve_dslx_escapes_and_intrinsic_width() {
        for (spelling, byte) in [
            ("'A'", 65),
            ("'''", 39),
            (r"'\0'", 0),
            (r"'\t'", 9),
            (r"'\n'", 10),
            (r"'\r'", 13),
            (r"'\\'", 92),
            (r"'\''", 39),
            (r#"'\"'"#, 34),
            (r"'\xff'", 255),
        ] {
            let source = format!("block b(clk, x: u8) -> u1 {{ x[{spelling}+:u1] }}");
            let module = parse_module(&source).unwrap();
            let Expr::WidthSlice { start, .. } = &module.blocks[0].output else {
                panic!("expected slice");
            };
            assert_eq!(
                start.as_ref(),
                &Expr::Literal {
                    ty: Some(Type::Bits {
                        signed: false,
                        width: 8
                    }),
                    text: format!("0x{byte:02x}"),
                }
            );
        }
        assert!(parse_module("block b(clk) -> u1 { 'A'[0+:u1] }").is_ok());
        assert!(parse_module("block b(clk, x: u8) -> u4 { x[0+:uN[u32:'\\x04']] }").is_ok());
        for invalid in [
            "''",
            "'ab'",
            "'é'",
            "'\n'",
            r"'\a'",
            r"'\u{41}'",
            r"'\xF'",
            r"'\x123'",
            r"u7:'\0'",
            "u8:'A'[0+:u1]",
        ] {
            let source = format!("block b(clk) -> u8 {{ {invalid} }}");
            assert!(parse_module(&source).is_err(), "{source}");
        }
    }

    #[test]
    fn comparison_chains_in_offsets_require_parentheses() {
        for (offset, accepted) in [
            ("1 == 1 == 1", false),
            ("1 == (1) == 1", false),
            ("(1 == 1) == 1", true),
            ("1 == (1 == 1)", true),
        ] {
            let source = format!("block b(clk, x: u8) -> u1 {{ x[{offset}+:u1] }}");
            assert_eq!(parse_module(&source).is_ok(), accepted, "{source}");
        }
    }

    #[test]
    fn malformed_source_has_a_location() {
        assert_eq!(
            parse_module("block b(clk) -> u8 {\n  u8:0x\n}").unwrap_err(),
            "2:6: expected an integer literal, found '0x'"
        );
        for source in [
            "block b(clock, data: u8) -> u8 { data }",
            "block b(clk, reset, data: u8) -> u8 { data }",
            "block b(clk, rst: bool) -> bool { rst }",
            "block b(clk, data: u8, rst: bool) -> u8 { data }",
            "block b(clk) -> () { if true { () } }",
            "block b(clk) -> u8 { /* missing close",
            "extern fn f() -> u8 = \"missing close",
            r#"extern fn f() -> u8 = "";"#,
            "extern fn f() -> u8 = unquoted;",
            "pub extern fn f() -> u8;",
            "block b(clk, x: u8[2]) -> u8 { x[] }",
            "block b(clk, x: u8) -> u4 { x[+:u4] }",
            "block b(clk, x: u8) -> u4 { x[0+:] }",
            "block b(clk, x: u8) -> u4 { x[0+:4] }",
            "block b(clk, x: u8, offset: u8) -> u4 { x[offset-1+:u4] }",
            "block b(clk) -> u4 { u8:0xd9[6+:u4] }",
            "block b(clk, x: u8) -> u4 { if true { x } else { x }[0+:u4] }",
            "block b(clk, x: u8[8_]) -> u8 { x[u1:0] }",
            "block b(clk) -> u8 { u8:_42 }",
            "block b(clk) -> u8 {",
        ] {
            assert!(parse_module(source).is_err(), "{source}");
        }
    }

    #[test]
    fn rejects_deep_nesting_before_exhausting_the_thread_stack() {
        let source = format!("block b(clk) -> bool {{ {}true }}", "!".repeat(10_000));
        assert!(
            parse_module(&source)
                .unwrap_err()
                .contains("syntax nesting exceeds")
        );
        let open = "(".repeat(MAX_SYNTAX_DEPTH + 1);
        let close = ")".repeat(MAX_SYNTAX_DEPTH + 1);
        let fold = format!("fn f(xs:u8[1]) -> u8 {{ fold(xs, u8:0, {open}|a, x| a + x{close}) }}");
        assert!(
            parse_module(&fold)
                .unwrap_err()
                .contains("syntax nesting exceeds")
        );
    }
}
