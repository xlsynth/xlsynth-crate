// SPDX-License-Identifier: Apache-2.0

//! Source-level representation of a BX module, before name and type checking.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    hash::{Hash, Hasher},
    num::NonZeroUsize,
    path::PathBuf,
    sync::Arc,
};

use crate::BxWarningKind;

mod locations;
pub use locations::{
    BindingScope, DeclarationSpans, ExpressionSpans, InitializerSpans, LeadingComment, Located,
    LocationError, NameSpans, NodeLocation, NodeSpans, SourceMap,
};
mod runtime;
pub(crate) use runtime::{RuntimeEvent, runtime_postorder, test_runtime_roots};
mod source_nodes;
pub(crate) use source_nodes::{ReceiverTypes, ScopedSourceNodes, SourceNode};

// Generate both directions of the spelling map from the same operator list.
macro_rules! operator_enum {
    ($(#[$attribute:meta])* $name:ident { $($variant:ident => $spelling:literal),+ $(,)? }) => {
        $(#[$attribute])*
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub enum $name { $($variant),+ }

        impl $name {
            pub(crate) fn from_spelling(text: &str) -> Option<Self> {
                match text {
                    $($spelling => Some(Self::$variant),)+
                    _ => None,
                }
            }

            pub fn spelling(self) -> &'static str {
                match self { $(Self::$variant => $spelling),+ }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.spelling())
            }
        }
    }
}

operator_enum! {
    /// Unary operations on BX bit values.
    UnaryOp { Not => "!", Neg => "-" }
}

operator_enum! {
    /// Binary operations in a BX value expression.
    BinaryOp {
        LogicalOr => "||", LogicalAnd => "&&",
        Eq => "==", Ne => "!=", Lt => "<", Le => "<=", Gt => ">", Ge => ">=",
        Or => "|", Xor => "^", And => "&", Shl => "<<", Shr => ">>",
        Add => "+", Sub => "-", Concat => "++", Mul => "*", Div => "/", Mod => "%",
    }
}

impl BinaryOp {
    pub(crate) fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge
        )
    }

    /// DSLX operator precedence, with larger numbers binding more tightly.
    pub(crate) fn precedence(self) -> u8 {
        match self {
            Self::LogicalOr => 1,
            Self::LogicalAnd => 2,
            Self::Eq | Self::Ne | Self::Lt | Self::Le | Self::Gt | Self::Ge => 3,
            Self::Or => 4,
            Self::Xor => 5,
            Self::And => 6,
            Self::Shl | Self::Shr => 7,
            Self::Add | Self::Sub | Self::Concat => 8,
            Self::Mul | Self::Div | Self::Mod => 9,
        }
    }
}

/// DSLX constants provided by a signed or unsigned bit type.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum BitTypeAttribute {
    Min,
    Max,
    Zero,
}

impl BitTypeAttribute {
    /// Split a qualified attribute without losing the module part of its type
    /// name.
    pub(crate) fn qualified(name: &str) -> Option<(&str, Self)> {
        let (subject, member) = name.rsplit_once("::")?;
        Some((subject, Self::parse(member)?))
    }

    pub(crate) fn parse(member: &str) -> Option<Self> {
        match member {
            "MIN" => Some(Self::Min),
            "MAX" => Some(Self::Max),
            "ZERO" => Some(Self::Zero),
            _ => None,
        }
    }
}

/// Value types shared by block ports, registers, and function calls.
/// A named type can refer to a declaration or an enclosing function or block
/// type parameter.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Type {
    Bits {
        signed: bool,
        width: usize,
    },
    /// Signedness and width evaluated from constants and any bound function
    /// value parametrics.
    ParametricBits {
        signed: Box<Expr>,
        width: Box<Expr>,
    },
    Bool,
    Tuple(Vec<Type>),
    Array {
        element: Box<Type>,
        size: usize,
    },
    /// Array dimension evaluated from constants and any bound function value
    /// parametrics.
    ParametricArray {
        element: Box<Type>,
        size: Box<Expr>,
    },
    Named(String),
    /// A resolved numeric enum with its nominal identity and IR representation.
    Enum {
        name: String,
        signed: bool,
        width: usize,
    },
    /// A struct application with concrete arguments, before nominal resolution.
    Applied {
        name: String,
        args: Vec<u32>,
    },
    /// A struct application with arguments evaluated at compile time.
    ParametricStruct {
        name: String,
        args: Vec<Expr>,
    },
    /// A native struct application with type arguments.
    TypeApplied {
        name: String,
        args: Vec<Type>,
    },
    /// A native struct application whose declaration interleaves types and
    /// values.
    MixedApplied {
        name: String,
        args: Vec<StructArgument>,
    },
}

/// An explicit argument to a struct with both type and value parameters.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum StructArgument {
    Type(Type),
    Value(Expr),
}

impl StructArgument {
    pub(crate) fn as_type(&self) -> Option<&Type> {
        match self {
            Self::Type(ty) => Some(ty),
            Self::Value(_) => None,
        }
    }
}

impl Type {
    /// The source name that could supply fields for a struct constructor.
    pub(crate) fn constructor_head(&self) -> Option<&str> {
        match self {
            Self::Named(name) => Some(name),
            _ => self.struct_application().map(|(name, _)| name),
        }
    }

    /// Borrow the argument list from any spelling of a struct application.
    pub(crate) fn struct_application(&self) -> Option<(&str, StructLiteralArgs<'_>)> {
        match self {
            Self::Applied { name, args } => Some((name, StructLiteralArgs::Integers(args))),
            Self::ParametricStruct { name, args } => {
                Some((name, StructLiteralArgs::Expressions(args)))
            }
            Self::TypeApplied { name, args } => Some((name, StructLiteralArgs::Types(args))),
            Self::MixedApplied { name, args } => Some((name, StructLiteralArgs::Mixed(args))),
            _ => None,
        }
    }

    /// Construct an unsigned bit-vector type of the given width.
    pub(crate) fn unsigned(width: usize) -> Self {
        Self::Bits {
            signed: false,
            width,
        }
    }

    /// Construct an array type from its element type and length.
    pub(crate) fn array(element: Type, size: usize) -> Self {
        Self::Array {
            element: Box::new(element),
            size,
        }
    }
}

/// A typed name in a parameter list or struct declaration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Param {
    pub location: NodeLocation,
    pub name: String,
    pub ty: Type,
}

/// A named aggregate, with fields in declaration order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StructDef {
    pub location: NodeLocation,
    pub name: String,
    pub public: bool,
    /// The declaration requests a derived DSLX `to_bits` method. Its concrete
    /// receiver and nested field types are validated on use.
    pub derives_to_bits: bool,
    /// The declaration requests an associated decoder for every bit pattern.
    pub derives_from_bits: bool,
    /// Type parameters in declaration order.
    pub type_params: Vec<String>,
    /// Compile-time values in declaration order.
    pub value_parametrics: Vec<ParametricBinding>,
    pub fields: Vec<Param>,
}

impl StructDef {
    pub fn is_parametric(&self) -> bool {
        !self.type_params.is_empty() || !self.value_parametrics.is_empty()
    }

    /// Visit type and value parameters in their original declaration order.
    pub fn parametric_bindings(&self) -> impl Iterator<Item = StructParametricRef<'_>> {
        let mut types = self.type_params.iter();
        let mut values = self.value_parametrics.iter().peekable();
        (0..self.type_params.len() + self.value_parametrics.len()).filter_map(move |index| {
            if let Some(value) = values.next_if(|p| p.index == index) {
                Some(StructParametricRef::Value(value))
            } else {
                types.next().map(|name| StructParametricRef::Type(name))
            }
        })
    }
}

/// A struct formal in declaration order.
#[derive(Clone, Copy, Debug)]
pub enum StructParametricRef<'a> {
    Type(&'a str),
    Value(&'a ParametricBinding),
}

/// The grammar expected for an argument in a struct parameter list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StructParametricKind {
    Type,
    Value,
}

impl StructParametricRef<'_> {
    pub fn kind(self) -> StructParametricKind {
        match self {
            Self::Type(_) => StructParametricKind::Type,
            Self::Value(_) => StructParametricKind::Value,
        }
    }
}

/// One named value in a numeric enum, before constant evaluation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnumMember {
    pub location: NodeLocation,
    pub name: String,
    pub value: Expr,
}

/// A name for a value type in its declaring scope.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct TypeAlias {
    pub location: NodeLocation,
    pub name: String,
    pub public: bool,
    pub ty: Type,
}

/// A nominal bits-backed type with ordered member initializers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EnumDef {
    pub location: NodeLocation,
    pub name: String,
    pub public: bool,
    pub underlying: Option<Type>,
    pub members: Vec<EnumMember>,
}

/// A named value evaluated at compile time in its declaring scope.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ConstDef {
    pub location: NodeLocation,
    pub name: String,
    pub public: bool,
    pub ty: Option<Type>,
    pub value: Expr,
}

/// The source signature and optional package symbol for an external function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternFn {
    pub location: NodeLocation,
    /// Source name, spelled either `function` or `module::function`.
    pub name: String,
    pub params: Vec<Param>,
    pub result: Type,
    pub symbol: Option<String>,
}

/// A let initializer and its pattern, evaluated before introducing the bound
/// names.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct LetBinding {
    /// Explicit name for a child block instantiation.
    pub instance_name: Option<String>,
    pub pattern: BindingPattern,
    pub ty: Option<Type>,
    pub value: Expr,
}

/// A declaration requiring a Boolean expression to evaluate to true at compile
/// time.
#[derive(Clone, Debug, Eq)]
pub struct ConstAssert {
    pub predicate: Expr,
    pub position: SourcePosition,
}

// Diagnostic locations do not affect equality of expressions in type
// dimensions.
impl PartialEq for ConstAssert {
    fn eq(&self, other: &Self) -> bool {
        self.predicate == other.predicate
    }
}

impl Hash for ConstAssert {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.predicate.hash(state);
    }
}

/// An ordered declaration in a pure value scope.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ScopeStatement {
    Let(LetBinding),
    Const(ConstDef),
    TypeAlias(TypeAlias),
    ConstAssert(ConstAssert),
    /// A runtime check in a function's value scope. An expected operand denotes
    /// `assert_eq`; otherwise the actual operand is a Boolean predicate.
    Assert {
        position: SourcePosition,
        actual: Expr,
        expected: Option<Expr>,
        label: Option<String>,
    },
    /// A value expression followed by a semicolon. DSLX requires its value
    /// when evaluating the enclosing scope as a constant expression.
    Expression(Expr),
}

/// A local name in a let or loop pattern. Each name in a destructuring let
/// has its own source token, even though the declaration extent is shared.
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct BindingName {
    /// Present for named `let` bindings in a located tree, not wildcards or
    /// loop parameters.
    pub location: NodeLocation,
    pub name: String,
}

// Symbolic dimensions use Debug for complex expressions. Keep the original
// spelling without including source offsets or comments in type diagnostics.
impl fmt::Debug for BindingName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.name, f)
    }
}

impl BindingName {
    /// A wildcard consumes a value without declaring a local.
    pub fn is_wildcard(&self) -> bool {
        self.name == "_"
    }
}

impl From<String> for BindingName {
    fn from(name: String) -> Self {
        Self {
            location: NodeLocation::default(),
            name,
        }
    }
}

impl From<&str> for BindingName {
    fn from(name: &str) -> Self {
        name.to_owned().into()
    }
}

/// An irrefutable binding. Struct fields are selected by name, not position.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum BindingPattern {
    Name(BindingName),
    Tuple(Vec<BindingPattern>),
    /// Struct patterns may only appear at the top level of a let.
    Struct {
        ty: Type,
        /// Source field and local name (`_` discards the value).
        fields: Vec<(String, BindingName)>,
        /// A final `..` opts out of accounting for every field.
        rest: bool,
    },
    /// Skip zero or more members of the immediately enclosing tuple.
    Rest,
}

impl BindingPattern {
    /// Whether the initializer is projected into zero or more subpatterns.
    pub(crate) fn is_destructuring(&self) -> bool {
        matches!(self, Self::Tuple(_) | Self::Struct { .. })
    }

    /// Visit the names introduced in source order and return the number of
    /// pattern nodes traversed, including wildcards and rest markers.
    pub(crate) fn visit_names<'a>(&'a self, visit: &mut impl FnMut(&'a str)) -> usize {
        let mut nodes = 0;
        let mut pending = Vec::new();
        let mut next = Some(self);
        while let Some(pattern) = next {
            nodes += 1;
            match pattern {
                Self::Name(binding) if !binding.is_wildcard() => visit(&binding.name),
                Self::Tuple(fields) => pending.extend(fields.iter().rev()),
                Self::Struct { fields, rest, .. } => {
                    nodes += fields.len() + usize::from(*rest);
                    for (_, binding) in fields {
                        if !binding.is_wildcard() {
                            visit(&binding.name);
                        }
                    }
                }
                Self::Name(_) | Self::Rest => { /* Wildcards and rest markers bind no value. */ }
            }
            next = pending.pop();
        }
        nodes
    }
}

/// Alternatives in one match arm share a result expression.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MatchArm {
    pub patterns: Vec<MatchPattern>,
    pub value: Expr,
}

impl MatchArm {
    /// Names introduced by this arm, in source order.
    pub(crate) fn binding_names(&self) -> impl Iterator<Item = &str> {
        self.patterns
            .iter()
            .flat_map(MatchPattern::nodes)
            .filter_map(|(_, pattern)| match pattern {
                MatchPattern::Binding(name) => Some(name.as_str()),
                _ => None,
            })
    }

    pub(crate) fn has_bindings(&self) -> bool {
        self.binding_names().next().is_some()
    }
}

/// A DSLX match pattern. Each alternative introduces its own lexical scope.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum MatchPattern {
    Wildcard,
    /// Introduce the matched value as a lexical value in this arm.
    Binding(String),
    /// Skip zero or more fields of the immediately enclosing tuple.
    Rest,
    Literal(Expr),
    Range {
        start: Expr,
        end: Expr,
        inclusive: bool,
    },
    Tuple(Vec<MatchPattern>),
}

impl MatchPattern {
    /// Visit each pattern node in source order, starting at depth one.
    pub(crate) fn nodes(&self) -> impl Iterator<Item = (usize, &Self)> {
        let mut pending: Vec<std::slice::Iter<'_, Self>> = Vec::new();
        let mut next = Some(self);
        std::iter::from_fn(move || {
            loop {
                if let Some(pattern) = next.take() {
                    let depth = pending.len() + 1;
                    if let Self::Tuple(fields) = pattern {
                        pending.push(fields.iter());
                    }
                    return Some((depth, pattern));
                }
                next = pending.last_mut()?.next();
                if next.is_none() {
                    pending.pop();
                }
            }
        })
    }

    /// Visit literal expressions in the order they occur in the pattern.
    pub(crate) fn literals(&self) -> impl Iterator<Item = &Expr> {
        self.nodes()
            .flat_map(|(_, pattern)| match pattern {
                Self::Wildcard | Self::Binding(_) | Self::Rest | Self::Tuple(_) => [None, None],
                Self::Literal(value) => [Some(value), None],
                Self::Range { start, end, .. } => [Some(start), Some(end)],
            })
            .flatten()
    }

    /// Visit the same expressions when capturing their type annotations.
    pub(crate) fn literals_mut(&mut self) -> impl Iterator<Item = &mut Expr> {
        let mut pending: Vec<std::slice::IterMut<'_, Self>> = Vec::new();
        let mut next = Some(self);
        std::iter::from_fn(move || {
            loop {
                if let Some(pattern) = next.take() {
                    match pattern {
                        Self::Wildcard
                        | Self::Binding(_)
                        | Self::Rest => { /* No literal expressions to visit. */ }
                        Self::Literal(value) => return Some([Some(value), None]),
                        Self::Range { start, end, .. } => return Some([Some(start), Some(end)]),
                        Self::Tuple(fields) => pending.push(fields.iter_mut()),
                    }
                }
                next = pending.last_mut()?.next();
                if next.is_none() {
                    pending.pop();
                }
            }
        })
        .flatten()
        .flatten()
    }
}

/// A combinational function defined in this source module.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Function {
    pub location: NodeLocation,
    /// Source snapshot and body ranges for source mapping or runtime
    /// assertions.
    pub source: Option<(SourceFile, BodySpans)>,
    pub name: String,
    pub public: bool,
    /// Type parameter names in declaration order.
    pub type_params: Vec<String>,
    /// Positions among all formals in the same order as `type_params`.
    pub type_parametric_declarations: Vec<TypeParametricDeclaration>,
    /// Named, compile-time function parameters in declaration order.
    pub callback_params: Vec<CallbackParam>,
    /// Compile-time values in declaration order.
    pub value_parametrics: Vec<ParametricBinding>,
    pub params: Vec<Param>,
    pub result: Type,
    pub body: Expr,
}

/// A value parametric, optionally derived from earlier compile-time
/// bindings.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParametricBinding {
    pub name: String,
    pub ty: Type,
    pub default: Option<Expr>,
    /// Position among explicit parameters. A struct counts types and values,
    /// while functions and blocks count values and callbacks.
    pub index: usize,
}

/// Position and optional default of a type parameter. Its index counts every
/// type, value and callback in the declaration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypeParametricDeclaration {
    pub index: usize,
    pub default: Option<Type>,
}

/// A block or function formal in source declaration order.
#[derive(Clone, Copy)]
pub(crate) enum CallParametricRef<'a> {
    Type(&'a str, &'a TypeParametricDeclaration),
    Value(&'a ParametricBinding),
    Callback(&'a CallbackParam),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CallParametricKind {
    Type,
    Value,
    Callback,
}

impl CallParametricRef<'_> {
    pub(crate) fn kind(self) -> CallParametricKind {
        match self {
            Self::Type(..) => CallParametricKind::Type,
            Self::Value(_) => CallParametricKind::Value,
            Self::Callback(_) => CallParametricKind::Callback,
        }
    }
}

/// Consume positional arguments, skipping inferable type slots when the next
/// argument is a value or a callback.
pub(crate) fn align_call_parametrics<'a>(
    kinds: impl Iterator<Item = CallParametricKind> + 'a,
    type_actuals: &'a [bool],
) -> impl Iterator<Item = (CallParametricKind, Option<usize>)> + 'a {
    let mut next = 0;
    kinds.map(move |kind| {
        let actual = type_actuals
            .get(next)
            .and_then(|is_type| (kind != CallParametricKind::Type || *is_type).then_some(next));
        next += usize::from(actual.is_some());
        (kind, actual)
    })
}

/// A value or callback formal that accepts an explicit call argument.
#[derive(Clone, Copy, Debug)]
pub enum FunctionParametricRef<'a> {
    Value(&'a ParametricBinding),
    Callback(&'a CallbackParam),
}

impl Function {
    /// A dot cannot occur in a source identifier. Qualifying this symbol
    /// during import also qualifies its receiver, e.g. `$bx$lib$Pos.next`.
    pub(crate) fn method_name(record: &str, method: &str) -> String {
        format!("{record}.{method}")
    }

    /// Only a method can declare a leading `self` parameter.
    pub fn receiver_type(&self) -> Option<&str> {
        self.params
            .first()
            .filter(|p| p.name == "self")?
            .ty
            .constructor_head()
    }

    /// Whether a call must bind type or value parameters to specialize this
    /// function.
    pub fn has_inferred_parametrics(&self) -> bool {
        !self.type_params.is_empty() || !self.value_parametrics.is_empty()
    }

    /// Visit interleaved value and callback formals in call-site argument
    /// order.
    pub fn parametric_bindings(&self) -> impl Iterator<Item = FunctionParametricRef<'_>> {
        explicit_parametric_bindings(&self.value_parametrics, &self.callback_params)
    }

    /// Interleave type, value and callback formals in declaration order.
    pub(crate) fn all_parametric_bindings(&self) -> impl Iterator<Item = CallParametricRef<'_>> {
        all_parametric_bindings(
            &self.type_params,
            &self.type_parametric_declarations,
            &self.value_parametrics,
            &self.callback_params,
        )
    }
}

/// Visit type formals by absolute position, merging values and callbacks by
/// their relative positions between them.
pub(crate) fn all_parametric_bindings<'a>(
    type_params: &'a [String],
    type_declarations: &'a [TypeParametricDeclaration],
    values: &'a [ParametricBinding],
    callbacks: &'a [CallbackParam],
) -> impl Iterator<Item = CallParametricRef<'a>> {
    let mut types = type_params.iter().zip(type_declarations).peekable();
    let mut others = explicit_parametric_bindings(values, callbacks);
    let count = type_params.len() + values.len() + callbacks.len();
    (0..count).filter_map(move |index| {
        if let Some((name, decl)) = types.next_if(|(_, decl)| decl.index == index) {
            Some(CallParametricRef::Type(name, decl))
        } else {
            others.next().map(|formal| match formal {
                FunctionParametricRef::Value(v) => CallParametricRef::Value(v),
                FunctionParametricRef::Callback(f) => CallParametricRef::Callback(f),
            })
        }
    })
}

/// Merge the value and callback formals in explicit call argument order.
pub(crate) fn explicit_parametric_bindings<'a>(
    values: &'a [ParametricBinding],
    callbacks: &'a [CallbackParam],
) -> impl Iterator<Item = FunctionParametricRef<'a>> {
    let count = values.len() + callbacks.len();
    let mut values = values.iter().peekable();
    let mut callbacks = callbacks.iter();
    (0..count).filter_map(move |index| {
        if let Some(value) = values.next_if(|p| p.index == index) {
            Some(FunctionParametricRef::Value(value))
        } else {
            callbacks.next().map(FunctionParametricRef::Callback)
        }
    })
}

/// A callable that a function or block template binds to a named pure
/// function. Its signature can refer to the template's type parameters.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CallbackParam {
    pub name: String,
    pub params: Vec<Type>,
    pub result: Type,
}

/// The BX signature of a block supplied by the linked IR package.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternBlock {
    pub location: NodeLocation,
    /// Exact block name in the linked package.
    pub name: String,
    pub clock: Option<String>,
    pub reset: Option<String>,
    pub params: Vec<Param>,
    pub result: Type,
}

/// The base expression in a struct update and the source location of its `..`.
#[derive(Clone, Debug, Eq)]
pub struct StructSplat {
    pub value: Expr,
    pub position: Option<SourcePosition>,
}

// Source locations are diagnostic metadata. Expressions in type dimensions
// must compare the same when written in different places.
impl PartialEq for StructSplat {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl Hash for StructSplat {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.value.hash(state);
    }
}

/// Identifies a written call across inference, specialization and import
/// rewriting. Like other source locations, it does not affect type identity.
#[derive(Clone, Copy, Debug, Default, Eq)]
pub struct CallSite(pub Option<SourcePosition>);

impl PartialEq for CallSite {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Hash for CallSite {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

/// A value computed from this cycle's ports and register contents.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Expr {
    /// A lexical value scope, evaluated in source order.
    Scope {
        statements: Vec<ScopeStatement>,
        result: Box<Expr>,
    },
    Name(String),
    /// A type supplied in a call's angle-bracket argument list.
    TypeArgument(Type),
    Bool(bool),
    /// A DSLX string literal, with its UTF-8 and escaped bytes decoded.
    ByteString(Vec<u8>),
    Literal {
        ty: Option<Type>,
        /// Numeric text, or the character or boolean spelling when a generic
        /// annotation defers checking that literal's required width.
        text: String,
    },
    /// An all-zero value unless a visible function overrides `zero!`.
    Zero {
        site: CallSite,
        ty: Type,
    },
    /// A DSLX builtin invocation or a derived `to_bits` or `from_bits` call.
    TypeBuiltin {
        name: String,
        types: Vec<Type>,
        args: Vec<Expr>,
    },
    Tuple(Vec<Expr>),
    Array(Vec<Expr>),
    /// The ascending array of integers between two compile-time endpoints.
    Range {
        start: Box<Expr>,
        limit: Box<Expr>,
        inclusive: bool,
    },
    /// An array with an explicit type or a trailing ellipsis that repeats
    /// its final member up to the declared size.
    ArrayLiteral {
        annotation: Option<Type>,
        members: Vec<Expr>,
        has_ellipsis: bool,
    },
    Struct {
        name: String,
        fields: Vec<(String, Expr)>,
        /// A final `..base` expression supplying omitted fields.
        base: Option<Box<StructSplat>>,
    },
    /// A struct literal with explicit concrete DSLX value arguments.
    AppliedStruct {
        name: String,
        args: Vec<u32>,
        fields: Vec<(String, Expr)>,
        base: Option<Box<StructSplat>>,
    },
    /// A struct literal with arguments evaluated at compile time.
    ParametricStruct {
        name: String,
        args: Vec<Expr>,
        fields: Vec<(String, Expr)>,
        base: Option<Box<StructSplat>>,
    },
    /// A native struct literal with explicit type arguments.
    TypeAppliedStruct {
        name: String,
        args: Vec<Type>,
        fields: Vec<(String, Expr)>,
        base: Option<Box<StructSplat>>,
    },
    /// A struct literal explicitly applying a mixed type and value declaration.
    MixedAppliedStruct {
        name: String,
        args: Vec<StructArgument>,
        fields: Vec<(String, Expr)>,
        base: Option<Box<StructSplat>>,
    },
    Field {
        value: Box<Expr>,
        name: String,
    },
    /// A call awaiting the nominal type of its first argument (`self`).
    MethodCall {
        site: CallSite,
        name: String,
        args: Vec<Expr>,
    },
    Index {
        value: Box<Expr>,
        index: Box<Expr>,
    },
    /// A packed slice with optional, compile-time bounds in
    /// `value[start:limit]`.
    StaticSlice {
        value: Box<Expr>,
        start: Option<Box<Expr>>,
        limit: Option<Box<Expr>>,
    },
    /// A packed slice with a bit offset and a statically declared result type.
    WidthSlice {
        value: Box<Expr>,
        start: Box<Expr>,
        width: WidthSliceType,
    },
    Call {
        site: CallSite,
        /// A function name (including qualified imported or extern functions),
        /// or a block name when the call initializes a let binding.
        name: String,
        args: Vec<Expr>,
    },
    /// A call before a later `map` import. The imported callable takes ordinary
    /// block arguments. A later enum leaves the builtin visible, with its own
    /// operand grammar. Absent builtin arguments mean that grammar rejected
    /// the source.
    MapBeforeUse {
        site: CallSite,
        name: String,
        args: Vec<Expr>,
        builtin_args: Option<Vec<Expr>>,
    },
    /// Explicit compile-time arguments to a function or child block. A callback
    /// argument is represented by the name of its function.
    ParametricCall {
        site: CallSite,
        name: String,
        parametrics: Vec<Expr>,
        args: Vec<Expr>,
    },
    Map(Box<MapExpr>),
    /// A named callback with an iterable or binding that requires the builtin.
    /// Ordinary array arguments can also be represented as a call.
    NamedMap {
        site: CallSite,
        target: String,
        iterable: Box<ForIterable>,
        callback: String,
        /// Explicit compile-time arguments on the callback reference.
        parametrics: Vec<Expr>,
    },
    Unary {
        op: UnaryOp,
        value: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Cast {
        value: Box<Expr>,
        ty: Type,
    },
    If {
        condition: Box<Expr>,
        then_value: Box<Expr>,
        else_value: Box<Expr>,
    },
    /// A DSLX conditional whose predicate selects a branch during elaboration.
    ConstIf {
        condition: Box<Expr>,
        then_value: Box<Expr>,
        else_value: Box<Expr>,
    },
    /// A prepared operand whose compile-time branch supplies a default type
    /// when neither an enclosing annotation nor an earlier argument binds it.
    #[doc(hidden)]
    SelectedOperand(Box<Expr>),
    /// The selected value of a prepared const match in a BX block. Its
    /// operands retain DSLX value semantics when the enclosing expression
    /// supplies their concrete type.
    #[doc(hidden)]
    SelectedMatchArm(Box<Expr>),
    Match {
        subject: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    /// A match whose subject selects an arm during elaboration.
    ConstMatch {
        subject: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    UnrollFor(Box<UnrollFor>),
    UnrollMap(Box<UnrollMap>),
    For(Box<ForLoop>),
}

/// The argument syntax written on a struct constructor or type application.
#[derive(Clone, Copy)]
pub(crate) enum StructLiteralArgs<'a> {
    Omitted,
    Integers(&'a [u32]),
    Expressions(&'a [Expr]),
    Types(&'a [Type]),
    Mixed(&'a [StructArgument]),
}

/// One argument borrowed from a homogeneous or mixed struct application.
pub(crate) enum StructArgumentRef<'a> {
    Integer(u32),
    Value(&'a Expr),
    Type(&'a Type),
}

impl<'a> StructLiteralArgs<'a> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Omitted => 0,
            Self::Integers(args) => args.len(),
            Self::Expressions(args) => args.len(),
            Self::Types(args) => args.len(),
            Self::Mixed(args) => args.len(),
        }
    }

    /// Visit the arguments in source order without copying types or
    /// expressions.
    pub(crate) fn iter(self) -> impl Iterator<Item = StructArgumentRef<'a>> {
        (0..self.len()).map(move |i| match self {
            Self::Omitted => unreachable!("an omitted argument list is empty"),
            Self::Integers(args) => StructArgumentRef::Integer(args[i]),
            Self::Expressions(args) => StructArgumentRef::Value(&args[i]),
            Self::Types(args) => StructArgumentRef::Type(&args[i]),
            Self::Mixed(args) => match &args[i] {
                StructArgument::Value(expr) => StructArgumentRef::Value(expr),
                StructArgument::Type(ty) => StructArgumentRef::Type(ty),
            },
        })
    }
}

/// A borrowed view of a struct constructor's arguments, fields, and splat.
pub(crate) struct StructLiteral<'a> {
    pub(crate) name: &'a str,
    pub(crate) args: StructLiteralArgs<'a>,
    pub(crate) fields: &'a [(String, Expr)],
    pub(crate) base: Option<&'a StructSplat>,
}

impl Expr {
    /// The callee token of a possible BX call, absent on synthesized calls.
    pub(crate) fn call_site(&self) -> Option<SourcePosition> {
        match self {
            Self::Call { site, .. }
            | Self::MethodCall { site, .. }
            | Self::ParametricCall { site, .. }
            | Self::MapBeforeUse { site, .. }
            | Self::NamedMap { site, .. }
            | Self::Zero { site, .. } => site.0,
            _ => None,
        }
    }

    /// Keep a braced value name distinguishable from a bare type actual.
    pub(crate) fn in_parametric_braces(self) -> Self {
        Self::Scope {
            statements: Vec::new(),
            result: Box::new(self),
        }
    }

    /// Recover the operand of a braced name after selecting its value or
    /// callback formal. Type classification must see the enclosing scope.
    pub(crate) fn parametric_operand(&self) -> &Self {
        match self {
            Self::Scope { statements, result }
                if statements.is_empty() && matches!(result.as_ref(), Self::Name(_)) =>
            {
                result
            }
            _ => self,
        }
    }

    /// Select compile-time branches and prepare scopes whose expressions or
    /// pattern bindings have yet to be replaced with lexical aliases.
    pub(crate) fn needs_scope_preparation(&self) -> bool {
        match self {
            Self::ConstIf { .. } | Self::ConstMatch { .. } => true,
            Self::Match { arms, .. } => arms.iter().any(MatchArm::has_bindings),
            Self::Scope { statements, .. } => {
                statements.is_empty() || !statements.iter().all(|s| {
                    matches!(s, ScopeStatement::Expression(Expr::Name(name)) if name.starts_with("$scope_"))
                })
            }
            _ => false,
        }
    }

    /// Once a scope's locals have been renamed to unique aliases, its
    /// remaining statements only sequence evaluation. No names can shadow
    /// the result's width evidence.
    pub(crate) fn width_operand(&self) -> &Self {
        let mut expr = self;
        while let Self::Scope { result, .. } = expr
            && !expr.needs_scope_preparation()
        {
            expr = result;
        }
        expr
    }

    /// Borrow the common parts of a struct literal, preserving its argument
    /// syntax.
    pub(crate) fn struct_literal(&self) -> Option<StructLiteral<'_>> {
        let (name, args, fields, base) = match self {
            Self::Struct { name, fields, base } => (name, StructLiteralArgs::Omitted, fields, base),
            Self::AppliedStruct {
                name,
                args,
                fields,
                base,
            } => (name, StructLiteralArgs::Integers(args), fields, base),
            Self::ParametricStruct {
                name,
                args,
                fields,
                base,
            } => (name, StructLiteralArgs::Expressions(args), fields, base),
            Self::TypeAppliedStruct {
                name,
                args,
                fields,
                base,
            } => (name, StructLiteralArgs::Types(args), fields, base),
            Self::MixedAppliedStruct {
                name,
                args,
                fields,
                base,
            } => (name, StructLiteralArgs::Mixed(args), fields, base),
            _ => return None,
        };
        Some(StructLiteral {
            name,
            args,
            fields,
            base: base.as_deref(),
        })
    }

    /// A loop without an accumulator annotation takes its carry type from its
    /// seed.
    pub(crate) fn unannotated_loop_seed(&self) -> Option<&Expr> {
        match self {
            Self::For(fold) if fold.takes_type_from_seed() => Some(&fold.seed),
            Self::UnrollFor(fold) if fold.annotation.is_none() => Some(&fold.seed),
            _ => None,
        }
    }

    /// The written elements and fill flag of an array without an explicit type.
    pub(crate) fn unannotated_array(&self) -> Option<(&[Expr], bool)> {
        match self {
            Self::Array(members) => Some((members, false)),
            Self::ArrayLiteral {
                annotation: None,
                members,
                has_ellipsis,
            } => Some((members, *has_ellipsis)),
            _ => None,
        }
    }
}

/// An array mapped by an inline unary lambda. The checker verifies that the
/// body is closed over its parameter and visible module declarations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MapExpr {
    /// The callee name, retained so lexical scope preparation preserves
    /// shadowing.
    pub target: String,
    pub iterable: ForIterable,
    pub parameter: String,
    pub parameter_type: Option<Type>,
    pub result_type: Option<Type>,
    pub body: Expr,
}

/// A counted fold, with an iteration element and a loop-carried accumulator.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ForLoop {
    pub element: BindingPattern,
    pub accumulator: BindingPattern,
    pub syntax: ForSyntax,
    pub iterable: ForIterable,
    pub body: Expr,
    pub seed: Expr,
}

impl ForLoop {
    /// Whether carry inference may substitute the seed for the loop result.
    /// Callback folds can additionally obtain a concrete type from their step.
    pub(crate) fn takes_type_from_seed(&self) -> bool {
        matches!(self.syntax, ForSyntax::Counted(None))
    }

    pub(crate) fn callback(&self) -> Option<&FoldCallback> {
        match &self.syntax {
            ForSyntax::Counted(_) => None,
            ForSyntax::Callback(callback) => Some(callback),
        }
    }
}

/// An explicit `for` declares both binder types together. A fold callback
/// may annotate each parameter and its result independently.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ForSyntax {
    Counted(Option<(Type, Type)>),
    Callback(FoldCallback),
}

impl ForSyntax {
    /// The declared element and accumulator types, in loop order.
    pub(crate) fn parameter_types(&self) -> (Option<&Type>, Option<&Type>) {
        match self {
            Self::Counted(None) => (None, None),
            Self::Counted(Some((element, carry))) => (Some(element), Some(carry)),
            Self::Callback(callback) => (
                callback.element_type.as_ref(),
                callback.accumulator_type.as_ref(),
            ),
        }
    }
}

/// Direction and optional callback annotations from a `fold` or `rfold` call.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct FoldCallback {
    pub reverse: bool,
    pub accumulator_type: Option<Type>,
    pub element_type: Option<Type>,
    pub result_type: Option<Type>,
}

/// Hygienic arguments in the generated loop body for a named fold callback.
pub(crate) const FOLD_ACCUMULATOR_NAME: &str = "$fold_carry";
pub(crate) const FOLD_ELEMENT_NAME: &str = "$fold_element";

/// A generated map argument must not shadow names in the decoder's type.
pub(crate) const MAP_BITS_ELEMENT_NAME: &str = "$map_bits_element";

/// An integer range or array value visited by a loop or map.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ForIterable {
    Range {
        start: Expr,
        limit: Expr,
        inclusive: bool,
    },
    Array(Expr),
}

/// Diagnostic ranges for an unrolled body. They do not affect expression
/// identity when a loop appears in a type dimension or other constexpr.
#[derive(Clone, Debug, Default, Eq)]
pub struct UnrollSpans(pub(crate) Option<Box<BodySpans>>);

impl UnrollSpans {
    pub(crate) fn as_deref(&self) -> Option<&BodySpans> {
        self.0.as_deref()
    }
}

impl PartialEq for UnrollSpans {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Hash for UnrollSpans {
    fn hash<H: Hasher>(&self, _: &mut H) {}
}

/// A fold expanded once per element. Its statements and result expression
/// can use the element and accumulator bindings.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct UnrollFor {
    pub element: BindingPattern,
    pub accumulator: BindingPattern,
    pub annotation: Option<(Type, Type)>,
    pub iterable: ForIterable,
    pub body: Vec<Stmt>,
    pub body_spans: UnrollSpans,
    pub result: Expr,
    pub seed: Expr,
}

/// An array built from the result of a separate body expansion for each
/// element.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct UnrollMap {
    pub element: BindingPattern,
    pub iterable: ForIterable,
    pub body: Vec<Stmt>,
    pub body_spans: UnrollSpans,
    pub result: Expr,
}

/// The result type in `value[start+:type]`, before resolving its constant
/// parameters.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum WidthSliceType {
    Concrete(Type),
    Bits {
        signed: Box<Expr>,
        bit_count: Box<Expr>,
    },
}

/// Structural declarations, value bindings, and register or child port drivers.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Stmt {
    /// Check a Boolean constexpr when elaborating this block.
    ConstAssert(ConstAssert),
    /// Check a Boolean hardware signal when the enclosing guard is active.
    Assert {
        predicate: Expr,
        label: String,
        position: SourcePosition,
    },
    Reg {
        name: String,
        ty: Type,
        reset: Option<Expr>,
    },
    Let {
        instance_name: Option<String>,
        name: BindingName,
        ty: Option<Type>,
        value: Expr,
    },
    /// Declare a typed combinational value before its driver is available.
    Wire {
        name: BindingName,
        ty: Type,
    },
    /// Supply the single driver for a previously declared wire.
    DriveWire {
        name: String,
        value: Expr,
    },
    /// Destructure a tuple or discard an initializer using the DSLX let
    /// grammar.
    LetPattern(LetBinding),
    Write {
        name: String,
        value: Expr,
    },
    If {
        condition: Expr,
        body: Vec<Stmt>,
    },
}

/// A one-based source line and character column within a BX file.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SourcePosition {
    pub line: usize,
    pub column: usize,
}

impl SourcePosition {
    /// Include the source basename when available, keeping lowered diagnostics
    /// portable.
    pub(crate) fn location(self, source: Option<&SourceFile>) -> String {
        let file = source
            .and_then(|file| file.path.as_ref())
            .and_then(|path| path.file_name());
        match file {
            Some(name) => format!("{}:{}:{}", name.to_string_lossy(), self.line, self.column),
            None => format!("{}:{}", self.line, self.column),
        }
    }
}

/// Function tests evaluate pure expressions. Block tests can drive and clock
/// hardware.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TestKind {
    Function,
    Block,
}

impl fmt::Display for TestKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Function => "function",
            Self::Block => "block",
        })
    }
}

/// How a property selects concrete cases. Proofs always cover every legal
/// input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuickCheckCases {
    Default,
    Counted(NonZeroUsize),
    Exhaustive,
}

/// A property's inputs, source-level predicate result type and trial policy.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuickCheckSignature {
    pub params: Vec<Param>,
    pub result: Type,
    pub cases: QuickCheckCases,
}

impl QuickCheckSignature {
    /// Reflect the property's function signature without resolving it in a
    /// second lexical scope.
    pub(crate) fn for_function(function: &Function, cases: QuickCheckCases) -> Self {
        Self {
            params: function.params.clone(),
            result: function.result.clone(),
            cases,
        }
    }
}

/// A source test, kept separate from the callable declarations in a design.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TestDecl {
    pub location: NodeLocation,
    pub name: String,
    pub kind: TestKind,
    pub position: SourcePosition,
    pub quickcheck: Option<QuickCheckSignature>,
    /// Function tests and properties have ordinary function bodies, but
    /// aren't callable declarations in the design's namespace.
    pub function: Option<Box<Function>>,
    /// Only clocked tests and properties have a procedural stimulus schedule.
    pub statements: Vec<TestStmt>,
    /// Module names referenced in annotations replaced by an outer annotation.
    pub overwritten_literal_types: BTreeSet<String>,
}

/// A named Boolean fact checked on each observation of an invariant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InvariantLemma {
    pub name: String,
    pub position: SourcePosition,
}

impl InvariantLemma {
    /// Capture the marked binding before later lets can shadow its spelling.
    /// A dot cannot occur in a source BX binding identifier.
    pub(crate) fn observation_name(index: usize) -> String {
        format!("bx.lemma.{index}")
    }
}

/// A private clocked property with named lemmas sampled in the same cycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InvariantDecl {
    pub block: Block,
    pub position: SourcePosition,
    pub lemmas: Vec<InvariantLemma>,
    pub overwritten_literal_types: BTreeSet<String>,
}

/// One test action and the location used to report its outcome.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TestStmt {
    pub position: SourcePosition,
    pub kind: TestStmtKind,
}

/// Procedural operations available inside clocked tests and properties.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TestStmtKind {
    /// A helper call evaluated for its checks when the procedure reaches it.
    Call(Expr),
    /// The trailing boolean expression of a QuickCheck block.
    Property(Expr),
    Reg {
        name: String,
        ty: Type,
        /// An omitted initializer drives the type's all-zero value.
        init: Option<Expr>,
    },
    Let(LetBinding),
    Assign {
        name: String,
        value: Expr,
    },
    Tick {
        reset: Option<Expr>,
    },
    Assert {
        predicate: Expr,
        label: String,
    },
    AssertEq {
        actual: Expr,
        expected: Expr,
    },
    For {
        pattern: BindingPattern,
        iterable: ForIterable,
        body: Vec<TestStmt>,
    },
    If {
        condition: Expr,
        then_body: Vec<TestStmt>,
        else_body: Vec<TestStmt>,
    },
}

/// The byte range of a construct within a BX source file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceSpan {
    pub start: usize,
    pub end: usize,
}

/// Ranges of the top-level statements and trailing expression in a source body.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BodySpans {
    pub(crate) statements: Vec<SourceSpan>,
    pub(crate) output: SourceSpan,
}

/// The source snapshot used to render BX diagnostics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceFile {
    pub text: Arc<str>,
    pub path: Option<PathBuf>,
}

/// Source locations parallel to the parameter, statement and result lists.
/// Checking expands statements; lowering converts byte spans to XLS positions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BodyOrigins {
    pub(crate) params: Vec<SourceSpan>,
    pub(crate) statements: Vec<StatementOrigin>,
    pub(crate) output: SourceSpan,
}

/// A statement's initializer, update, or condition. For a guard, each
/// statement inside its braces has its own location.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StatementOrigin {
    pub(crate) location: SourceSpan,
    pub(crate) body: Vec<StatementOrigin>,
}

impl StatementOrigin {
    pub(crate) fn leaf(location: SourceSpan) -> Self {
        Self {
            location,
            body: Vec::new(),
        }
    }
}

/// Diagnostic source ranges for the statements in a BX block body.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BlockSource {
    pub(crate) origins: Option<BodyOrigins>,
    pub file: SourceFile,
    pub(crate) statements: Vec<SourceSpan>,
    pub(crate) output: SourceSpan,
}

/// A stage as written in BX, before a module constant has been looked up.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StageAnnotation {
    Literal(u64),
    Constant(String),
}

impl From<u64> for StageAnnotation {
    fn from(stage: u64) -> Self {
        Self::Literal(stage)
    }
}

/// Output stages declared in this block's local stage numbering. Checked
/// blocks carry numbers, while parsed blocks can still refer to constants.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OutputCycles<T = u64> {
    /// `-> Ports @1` places every output port at stage 1.
    Uniform(T),
    /// `-> Ports @(live: 0, saved: 1)` gives each physical port its own stage.
    ByPort(BTreeMap<String, T>),
    /// `@stage(op)` chooses an expected output stage for each input case.
    CaseCall {
        /// A concrete pure BX function returning an unsigned stage number.
        function: String,
        /// Block input ports supplied to the function in parameter order.
        inputs: Vec<String>,
    },
}

/// The stage declarations on a single block signature.
#[derive(Clone)]
pub(crate) struct BlockStages<T> {
    pub inputs: BTreeMap<String, T>,
    pub output: Option<OutputCycles<T>>,
}

/// A port or register with optional field projections.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidityPath {
    pub root: String,
    pub fields: Vec<String>,
    pub span: SourceSpan,
}

impl fmt::Display for ValidityPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.root)?;
        for field in &self.fields {
            write!(f, ".{field}")?;
        }
        Ok(())
    }
}

/// A port contract or an explicit `state` lemma before type checking.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidityRule {
    pub kind: xlsynth_pir::validity::SignalKind,
    pub position: SourcePosition,
    pub data: ValidityPath,
    pub guard: ValidityPath,
}

/// A block definition, including its ports, hardware declarations, and output.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Block {
    pub location: NodeLocation,
    pub name: String,
    /// Location of the declared name, when parsed from a source file.
    pub name_position: Option<SourcePosition>,
    /// Source text and ranges for clockless blocks, deferred bindings and
    /// runtime assertions.
    pub source: Option<BlockSource>,
    /// Warning kinds suppressed for this definition by `#[allow(...)]`.
    pub allowed_warnings: BTreeSet<BxWarningKind>,
    pub public: bool,
    /// Type parameter names in declaration order.
    pub type_params: Vec<String>,
    /// Declaration positions and defaults in the same order as `type_params`.
    pub type_parametric_declarations: Vec<TypeParametricDeclaration>,
    /// Named callable parameters, in the order supplied at a block call site.
    pub callback_params: Vec<CallbackParam>,
    /// Compile-time values and optional defaults in declaration order.
    pub value_parametrics: Vec<ParametricBinding>,
    /// A leading `clk` declares a clocked block. A clockless block is
    /// combinational.
    pub clock: Option<String>,
    pub reset: Option<String>,
    pub params: Vec<Param>,
    /// Explicit cycle offsets by data input name.
    pub input_cycles: BTreeMap<String, StageAnnotation>,
    pub result: Type,
    /// Declared output timing, if the block opts into checking it.
    pub output_cycles: Option<OutputCycles<StageAnnotation>>,
    /// Rules from this block's module-level `prove_validity!` declaration.
    pub validity: Vec<ValidityRule>,
    pub statements: Vec<Stmt>,
    pub output: Expr,
}

impl Block {
    /// Visit annotations in signature scope. An input enters scope at its
    /// declaration and can shadow a module constant for subsequent stages.
    pub(crate) fn map_stages<T: From<u64>>(
        &self,
        constant: impl Fn(&str) -> Result<T, String>,
        function: impl Fn(&str) -> Result<String, String>,
    ) -> Result<BlockStages<T>, String> {
        let mut stages = BlockStages {
            inputs: BTreeMap::new(),
            output: None,
        };
        if self.input_cycles.is_empty() && self.output_cycles.is_none() {
            return Ok(stages);
        }
        let mut locals: BTreeSet<&str> = self
            .clock
            .as_deref()
            .into_iter()
            .chain(self.reset.as_deref())
            .chain(self.type_params.iter().map(String::as_str))
            .chain(self.value_parametrics.iter().map(|p| p.name.as_str()))
            .chain(self.callback_params.iter().map(|p| p.name.as_str()))
            .collect();
        let stage = |annotation: &StageAnnotation, locals: &BTreeSet<&str>| match annotation {
            StageAnnotation::Literal(value) => Ok(T::from(*value)),
            StageAnnotation::Constant(name) => {
                let head = name
                    .split_once("::")
                    .map_or(name.as_str(), |(head, _)| head);
                if locals.contains(head) {
                    return Err(format!(
                        "stage '{name}' refers to a block parameter, expected a module constant"
                    ));
                }
                constant(name)
            }
        };
        for param in &self.params {
            locals.insert(&param.name);
            if let Some(annotation) = self.input_cycles.get(&param.name) {
                stages
                    .inputs
                    .insert(param.name.clone(), stage(annotation, &locals)?);
            }
        }
        // Parsed annotations are attached to declared inputs. Check that
        // invariant for callers that construct a Block directly as well.
        if let Some(unknown) = self
            .input_cycles
            .keys()
            .find(|p| !stages.inputs.contains_key(*p))
        {
            return Err(format!(
                "unknown input port '{unknown}' in stage annotation"
            ));
        }
        stages.output = match &self.output_cycles {
            None => None,
            Some(OutputCycles::Uniform(value)) => {
                Some(OutputCycles::Uniform(stage(value, &locals)?))
            }
            Some(OutputCycles::ByPort(ports)) => Some(OutputCycles::ByPort(
                ports
                    .iter()
                    .map(|(port, value)| Ok((port.clone(), stage(value, &locals)?)))
                    .collect::<Result<_, String>>()?,
            )),
            Some(OutputCycles::CaseCall {
                function: name,
                inputs,
            }) => {
                let head = name.split("::").next().unwrap_or(name);
                if locals.contains(head) {
                    return Err(format!(
                        "stage helper '{name}' is shadowed by a block parameter"
                    ));
                }
                Some(OutputCycles::CaseCall {
                    function: function(name)?,
                    inputs: inputs.clone(),
                })
            }
        };
        Ok(stages)
    }

    /// Whether this declaration needs a call to produce a concrete block.
    pub fn is_parametric(&self) -> bool {
        !self.type_params.is_empty()
            || !self.callback_params.is_empty()
            || !self.value_parametrics.is_empty()
    }

    /// Interleave type, value and callback formals in declaration order.
    pub(crate) fn all_parametric_bindings(&self) -> impl Iterator<Item = CallParametricRef<'_>> {
        all_parametric_bindings(
            &self.type_params,
            &self.type_parametric_declarations,
            &self.value_parametrics,
            &self.callback_params,
        )
    }

    /// Visit value and callback formals in their relative declaration order.
    pub fn parametric_bindings(&self) -> impl Iterator<Item = FunctionParametricRef<'_>> {
        explicit_parametric_bindings(&self.value_parametrics, &self.callback_params)
    }
}

/// One leaf of a BX or DSLX import, with its lookup path separate from its
/// local binding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UsePath {
    pub location: NodeLocation,
    /// All path components in order, including the prefixes of enclosing
    /// groups.
    pub components: Vec<String>,
    /// The local name in a BX module import written with `as`.
    pub alias: Option<String>,
}

impl UsePath {
    pub fn binding(&self) -> Option<&str> {
        self.alias
            .as_ref()
            .or(self.components.last())
            .map(String::as_str)
    }
}

/// All declarations in one source file, retaining order within each kind.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Module {
    /// `#![allow(block_reset_signal)]` permits ordinary blocks in this file
    /// to declare an explicit reset signal.
    pub allow_block_reset_signal: bool,
    /// `#![require_block_timing]` requires output timing on this file's block
    /// definitions.
    pub require_block_timing: bool,
    /// `#![require_define_before_use]` requires this file's declarations to
    /// precede their uses.
    pub require_define_before_use: bool,
    /// Declaration labels in source order, including each leaf of a use tree
    /// and the source location label of each module assertion.
    /// AST callers opting into `require_define_before_use` must list every
    /// module declaration and use binding exactly once.
    pub declaration_order: Vec<String>,
    /// Explicit warning allowances on declarations other than block
    /// definitions.
    pub declaration_allowances: BTreeMap<String, BTreeSet<BxWarningKind>>,
    /// Module references in literal annotations replaced by an outer
    /// annotation, grouped by the declaration that used them. A bare name must
    /// denote a type. A qualified name requires only its head to be in scope.
    pub overwritten_literal_types: BTreeMap<String, BTreeSet<String>>,
    pub uses: Vec<UsePath>,
    pub structs: Vec<StructDef>,
    pub type_aliases: Vec<TypeAlias>,
    pub enums: Vec<EnumDef>,
    pub constants: Vec<ConstDef>,
    /// Compile-time assertions keyed by source location label. These labels
    /// identify declarations for diagnostics and ordering without binding
    /// names.
    pub const_asserts: BTreeMap<String, ConstAssert>,
    pub externs: Vec<ExternFn>,
    pub functions: Vec<Function>,
    pub extern_blocks: Vec<ExternBlock>,
    pub blocks: Vec<Block>,
    /// Tests declared in this source file, in execution order.
    pub tests: Vec<TestDecl>,
    /// Private property circuits compiled by the verification commands.
    pub invariants: Vec<InvariantDecl>,
}
