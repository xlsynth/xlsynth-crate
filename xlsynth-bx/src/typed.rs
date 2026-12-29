// SPDX-License-Identifier: Apache-2.0

//! Checked BX declarations and expressions shared by the checker, constexpr
//! evaluator, and PIR lowering.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use xlsynth_pir::{IrBits, IrValue, ir::Type as IrType, validity::ValidityRule};

use crate::ast::{
    BinaryOp, ExternBlock, ExternFn, OutputCycles, Param, SourceFile, SourcePosition, SourceSpan,
    StructDef, Type, UnaryOp,
};
use crate::builtin::BuiltinOp;
use crate::bx_import::library_item;
use crate::dslx_import::{ImportedCall, ResolvedImports};
use crate::warnings::BxWarning;
use TypedExprKind as K;

/// Internal bindings for tuple fields evaluated only to observe pure-test
/// contracts.
pub(crate) const TEST_DISCARD_PREFIX: &str = "$test_discard_";

/// Internal bindings shared only by DSLX constexpr evaluation.
pub(crate) const CONSTEXPR_PREFIX: &str = "$constexpr_";

/// A shared match-arm let supplies an IR value on its selected path. The
/// enclosing sequence separately retains its free names for DSLX bytecode.
pub(super) const MATCH_LET_PREFIX: &str = "$match_let_";

/// An abstract callback has a checked signature and no executable target.
pub(super) const UNBOUND_CALLBACK: &str = "$unbound_callback";

/// An abstract template only instantiates this concrete call if a required
/// constant reaches it through a preceding binding.
pub(super) const PENDING_FUNCTION_PREFIX: &str = "$pending_function_";

/// Internal operand for a local constant whose type is known before its
/// callback is specialized. It never appears in a concrete function.
pub(super) const DEFERRED_CALLBACK_VALUE: &str = "$deferred_callback_value";

pub(crate) fn is_constexpr_only_name(name: &str) -> bool {
    name.starts_with(CONSTEXPR_PREFIX)
}

/// A module with concrete signatures, single drivers, and an acyclic instance
/// hierarchy.
#[derive(Clone, Debug)]
pub struct CheckedModule {
    pub(crate) warnings: Vec<BxWarning>,
    /// Pure-test callees and harnesses containing discarded field observations.
    pub(crate) functions_with_test_discards: BTreeSet<String>,
    pub(crate) structs: Vec<StructDef>,
    pub(crate) enums: BTreeMap<String, CheckedEnum>,
    pub(crate) constants: Vec<CheckedConstant>,
    pub(crate) externs: Vec<ExternFn>,
    /// Qualified call targets of imported extern functions, by declaration
    /// index.
    pub(crate) library_extern_functions: BTreeMap<usize, String>,
    pub(crate) functions: Vec<CheckedFunction>,
    /// Generated function definitions that can be renamed when linked into
    /// an existing package.
    pub(crate) specialized_functions: BTreeSet<String>,
    pub(crate) extern_blocks: Vec<ExternBlock>,
    /// Qualified instance targets of imported extern blocks, by declaration
    /// index.
    pub(crate) library_extern_blocks: BTreeMap<usize, String>,
    pub(crate) imports: ResolvedImports,
    pub(crate) blocks: Vec<CheckedBlock>,
    /// Generated block definitions referenced by inferred call sites.
    pub(crate) specialized_blocks: BTreeSet<String>,
}

impl CheckedModule {
    /// Numeric BX and imported DSLX enum definitions, keyed by their nominal
    /// names.
    pub fn enums(&self) -> &BTreeMap<String, CheckedEnum> {
        &self.enums
    }
    /// Restore source spellings after filtering unreachable externs. Calls and
    /// instances keep their qualified keys to distinguish library declarations.
    pub(crate) fn restore_extern_names(&mut self) {
        self.library_extern_functions =
            take_qualified_names(self.externs.iter_mut().map(|f| &mut f.name));
        self.library_extern_blocks =
            take_qualified_names(self.extern_blocks.iter_mut().map(|b| &mut b.name));
    }

    /// Warnings from the root and its BX libraries in dependency and source
    /// order.
    pub fn warnings(&self) -> &[BxWarning] {
        &self.warnings
    }

    pub fn structs(&self) -> &[StructDef] {
        &self.structs
    }
    /// BX constants and their compile-time values, in dependency and source
    /// order across modules.
    pub fn constants(&self) -> &[CheckedConstant] {
        &self.constants
    }
    /// Extern function declarations with their original names and optional link
    /// symbols.
    pub fn externs(&self) -> &[ExternFn] {
        &self.externs
    }
    /// BX functions from the source and its libraries in dependency order,
    /// with callees preceding callers.
    pub fn functions(&self) -> &[CheckedFunction] {
        &self.functions
    }
    /// Clocked block interfaces that must be supplied by the linked IR package.
    pub fn extern_blocks(&self) -> &[ExternBlock] {
        &self.extern_blocks
    }
    /// Lower named data ports with the same struct layouts used when linking
    /// extern blocks. This also works before an implementation is available.
    pub fn port_types(&self, ports: &[Param]) -> Result<Vec<(String, IrType)>, String> {
        let mut layouts = crate::layout::Layouts::new(&self.structs);
        ports
            .iter()
            .map(|port| {
                let ty = layouts.lower(&port.ty).map_err(|error| error.to_string())?;
                Ok((port.name.clone(), ty))
            })
            .collect()
    }
    /// Concrete DSLX specializations, indexed by
    /// [`TypedExprKind::ImportedCall`].
    pub fn imported_calls(&self) -> &[ImportedCall] {
        &self.imports.calls
    }
    /// BX blocks from the source and its libraries in dependency order, with
    /// child definitions preceding their parents.
    pub fn blocks(&self) -> &[CheckedBlock] {
        &self.blocks
    }
}

/// Keep the checked key for each library declaration and expose its source
/// name.
fn take_qualified_names<'a>(
    names: impl Iterator<Item = &'a mut String>,
) -> BTreeMap<usize, String> {
    names
        .enumerate()
        .filter_map(|(i, name)| {
            let source = library_item(name)?.1.to_owned();
            Some((i, std::mem::replace(name, source)))
        })
        .collect()
}

/// A nominal hardware enum and the bit patterns of its named members.
#[derive(Clone, Debug)]
pub struct CheckedEnum {
    pub name: String,
    pub public: bool,
    pub signed: bool,
    pub width: usize,
    pub members: BTreeMap<String, IrBits>,
    values: HashSet<IrBits>,
}

impl CheckedEnum {
    /// Bound storage before materializing the discriminants and their lookup
    /// index.
    pub(crate) fn validate_size(width: usize, count: usize) -> Result<(), String> {
        crate::check::validate_bit_width(width)?;
        let limit = crate::check::MAX_TYPE_SIZE;
        if width.div_ceil(64).max(1).saturating_mul(count) > limit {
            return Err(format!(
                "enum representation exceeds the size limit of {limit}"
            ));
        }
        Ok(())
    }

    pub(crate) fn new(
        name: String,
        public: bool,
        signed: bool,
        width: usize,
        members: BTreeMap<String, IrBits>,
    ) -> Self {
        let values = members.values().cloned().collect();
        Self {
            name,
            public,
            signed,
            width,
            members,
            values,
        }
    }

    pub(crate) fn ty(&self) -> Type {
        Type::Enum {
            name: self.name.clone(),
            signed: self.signed,
            width: self.width,
        }
    }

    pub(crate) fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Compare the distinct encodings with 2^width without shifting by a
    /// potentially larger width than the host word.
    pub(crate) fn covers_all_patterns(&self) -> bool {
        let count = self.values.len();
        count.is_power_of_two() && count.trailing_zeros() as usize == self.width
    }

    pub(crate) fn contains(&self, value: &IrBits) -> bool {
        self.values.contains(value)
    }
}

/// A value parametric after its source type and constexpr value
/// have been resolved in BX or DSLX.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct BoundParametricValue {
    pub ty: Type,
    pub value: IrValue,
}

/// A concrete type or constexpr value bound to a function or struct parameter.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum BoundParametricArgument {
    Type(Type),
    Value(BoundParametricValue),
}

impl BoundParametricArgument {
    /// The supplied type, or the source type of a supplied constexpr value.
    pub fn ty(&self) -> &Type {
        match self {
            Self::Type(ty) => ty,
            Self::Value(binding) => &binding.ty,
        }
    }

    pub(crate) fn type_and_value(&self) -> (&Type, Option<&IrValue>) {
        match self {
            Self::Type(ty) => (ty, None),
            Self::Value(binding) => (&binding.ty, Some(&binding.value)),
        }
    }

    /// Work retained by one copy of this checked argument.
    pub(crate) fn storage_work(&self) -> usize {
        let (ty, value) = self.type_and_value();
        crate::check::source_type_nodes(ty).saturating_add(value.map_or(0, constant_work))
    }
}

/// A typed module constant, evaluated before checking its consumers.
#[derive(Clone, Debug)]
pub struct CheckedConstant {
    pub name: String,
    pub public: bool,
    pub ty: Type,
    pub value: IrValue,
}

/// A function whose bindings and return value have concrete BX types.
#[derive(Clone, Debug)]
pub struct CheckedFunction {
    /// Direct checks or calls to asserting helpers, including loop bodies.
    pub(crate) has_assertions: bool,
    pub source: Option<SourceFile>,
    pub output_origin: Option<SourceSpan>,
    pub name: String,
    pub public: bool,
    pub params: Vec<Param>,
    pub result: Type,
    pub bindings: Vec<CheckedBinding>,
    pub output: TypedExpr,
}

impl CheckedFunction {
    /// Whether invoking this concrete function can report a runtime assertion.
    pub fn has_assertions(&self) -> bool {
        self.has_assertions
    }
}

/// A checked function binding in evaluation order, including unrolled lets.
#[derive(Clone, Debug)]
pub struct CheckedBinding {
    pub origin: Option<SourceSpan>,
    pub name: String,
    pub value: TypedExpr,
}

impl CheckedBinding {
    /// Identify which evaluation modes consume this binding's initializer.
    pub(super) fn usage(&self) -> CaptureUse {
        if is_constexpr_only_name(&self.name) {
            CaptureUse::CONSTEXPR
        } else if self.name.starts_with(TEST_DISCARD_PREFIX) {
            CaptureUse::TEST_DISCARD
        } else {
            CaptureUse::VALUE
        }
    }
}

/// The source binding of a validity path, before physical port projection.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum ValidityRoot {
    Input(String),
    Register(String),
    Output,
}

/// A path resolved against a concrete block. Struct fields and tuple elements
/// use zero-based indices in declaration order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckedValidityPath {
    pub root: ValidityRoot,
    pub indices: Vec<usize>,
    pub ty: Type,
}

/// One set of control values and the output stage promised for that case.
#[derive(Clone, Debug)]
pub(crate) struct StageCase {
    pub inputs: BTreeMap<String, IrValue>,
    pub stage: u64,
    pub label: String,
}

/// Ports, static hardware declarations, and connections of a type-checked
/// block.
#[derive(Clone, Debug)]
pub struct CheckedBlock {
    /// Original data-port locations, in signature order.
    pub param_origins: Vec<SourceSpan>,
    pub output_origin: Option<SourceSpan>,
    pub name: String,
    /// Declared BX name before specialization and IR symbol assignment.
    pub source_name: String,
    /// Original file for statement diagnostic ranges, when available.
    pub source: Option<SourceFile>,
    pub public: bool,
    pub clock: Option<String>,
    /// Physical reset port, including one inferred from elaborated hardware.
    pub reset: Option<String>,
    pub params: Vec<Param>,
    /// Explicit cycle offsets by data input name.
    pub input_cycles: BTreeMap<String, u64>,
    pub result: Type,
    /// Checked physical outputs in projection order.
    pub output_ports: Vec<Param>,
    /// Declared output timing, if the block opts into checking it.
    pub output_cycles: Option<OutputCycles>,
    /// Type-checked observability declarations, in source order. These do not
    /// establish that invalid data is unobservable.
    pub validity: Vec<ValidityRule<CheckedValidityPath>>,
    /// Evaluated control encodings for an opcode-dependent stage annotation.
    pub(crate) stage_cases: Vec<StageCase>,
    /// Only the first physical output of an invariant is its predicate.
    pub(crate) is_invariant: bool,
    /// Clocked testbench bindings whose assertions are observed at a
    /// procedural step, indexed by binding name to Boolean output ordinal.
    pub(crate) sampled_checks: BTreeMap<String, usize>,
    pub statements: Vec<CheckedStmt>,
    pub output: TypedExpr,
}

/// An elaborated statement and the BX expression that produced it.
#[derive(Clone, Debug)]
pub struct CheckedStmt {
    pub origin: Option<SourceSpan>,
    pub kind: CheckedStmtKind,
}

/// The operation performed by a checked block statement.
#[derive(Clone, Debug)]
pub enum CheckedStmtKind {
    /// A runtime assertion, enabled by the enclosing block statement guards.
    Assert {
        predicate: TypedExpr,
        position: SourcePosition,
        label: String,
    },
    Reg {
        name: String,
        /// Alternate IR name if an output port also uses `name`.
        ir_name: Option<String>,
        ty: Type,
        reset: Option<IrValue>,
    },
    Inst {
        name: String,
        /// Explicit BX instance name before unrolling, when supplied.
        source_name: Option<String>,
        /// Outermost-first unroll ordinals for an explicitly named
        /// instantiation.
        source_replica_index: Option<Vec<usize>>,
        block: String,
    },
    Let {
        name: String,
        value: TypedExpr,
    },
    /// Declare a typed wire whose driver is supplied in a later statement.
    Wire {
        name: String,
        ty: Type,
    },
    /// Drive a deferred wire.
    DriveWire {
        name: String,
        source_name: String,
        value: TypedExpr,
        span: Option<SourceSpan>,
    },
    Write {
        name: String,
        value: TypedExpr,
    },
    If {
        condition: TypedExpr,
        body: Vec<CheckedStmt>,
    },
    Connect {
        instance: String,
        port: String,
        value: TypedExpr,
        span: Option<SourceSpan>,
    },
}

/// An expression whose type retains source-level signedness and aggregate
/// names.
#[derive(Clone, Debug)]
pub struct TypedExpr {
    pub ty: Type,
    pub kind: TypedExprKind,
}

/// A checked match pattern with scalar comparisons at the leaves of tuple
/// patterns.
#[derive(Clone, Debug)]
pub enum TypedMatchPattern {
    Wildcard,
    Literal(IrBits),
    Range {
        start: IrBits,
        end: IrBits,
        inclusive: bool,
    },
    Tuple(Vec<TypedMatchPattern>),
}

impl TypedMatchPattern {
    /// Whether matching requires only tuple structure and no comparisons.
    pub fn is_irrefutable(&self) -> bool {
        match self {
            Self::Wildcard => true,
            Self::Tuple(members) => members.iter().all(Self::is_irrefutable),
            Self::Literal(_) | Self::Range { .. } => false,
        }
    }
}

/// Alternatives sharing one checked result in a source-ordered match.
#[derive(Clone, Debug)]
pub struct TypedMatchArm {
    /// An empty list means every source alternative was an empty range.
    pub patterns: Vec<TypedMatchPattern>,
    pub value: TypedExpr,
}

/// The values visited by a counted fold. A range advances by one in the
/// element's bit type. An array is evaluated once at loop entry.
#[derive(Clone, Debug)]
pub enum TypedIterable {
    Range { start: IrBits },
    Array(TypedExpr),
}

/// A counted fold with one checked body shared by all iterations.
#[derive(Clone, Debug)]
pub struct TypedFor {
    pub element: Param,
    pub accumulator: Param,
    pub iterable: TypedIterable,
    pub trip_count: usize,
    /// Sequence runtime test checks with an IR token, never operand data.
    pub(super) has_assertions: bool,
    /// Visit elements from the end of the iterable for an `rfold`.
    pub reverse: bool,
    pub seed: TypedExpr,
    pub bindings: Vec<CheckedBinding>,
    pub output: TypedExpr,
    /// Deterministic free names computed once for the immutable body.
    pub(super) captures: BTreeMap<String, CaptureUse>,
    uses_element: bool,
}

/// An array transformation and the values its checked lambda reads at map
/// entry.
#[derive(Clone, Debug)]
pub struct TypedMap {
    pub array: TypedExpr,
    pub element: Param,
    pub(super) has_assertions: bool,
    pub bindings: Vec<CheckedBinding>,
    pub output: TypedExpr,
    pub(super) captures: BTreeMap<String, CaptureUse>,
}

/// The evaluation modes in which a captured lexical value is required.
/// Nested expressions intersect their modes, and independent uses combine them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct CaptureUse(u8);

impl CaptureUse {
    const CONSTEXPR: Self = Self(1);
    pub(super) const TEST_DISCARD: Self = Self(2);
    const SYNTHESIS: Self = Self(4);
    const VALUE: Self = Self(Self::CONSTEXPR.0 | Self::TEST_DISCARD.0 | Self::SYNTHESIS.0);

    pub(super) fn constexpr(self) -> bool {
        self.0 & Self::CONSTEXPR.0 != 0
    }

    pub(super) fn runtime(self, evaluate_test_discards: bool) -> bool {
        self.0 & Self::SYNTHESIS.0 != 0
            || evaluate_test_discards && self.0 & Self::TEST_DISCARD.0 != 0
    }
}

/// A helper invocation that must execute in source order even when its value
/// is unused. The guard is captured just like any other argument.
#[derive(Clone, Debug)]
pub struct AssertCall {
    pub name: String,
    pub args: Vec<TypedExpr>,
    pub active: Option<TypedExpr>,
    pub(super) position: SourcePosition,
    pub(super) iterations: Vec<usize>,
}

/// A check in a lexical function body. Its branch predicate is an ordinary
/// operand so nested loops capture it alongside the compared values.
#[derive(Clone, Debug)]
pub struct RuntimeAssertion {
    /// Distinguish identical line/column pairs from different source modules.
    pub(super) owner: usize,
    /// Ordinals of enclosing structural unrolls, outermost first.
    pub(super) iterations: Vec<usize>,
    pub position: SourcePosition,
    /// The source label for `assert!`; `assert_eq` reports its operands
    /// instead.
    pub label: Option<String>,
    pub active: Option<TypedExpr>,
    pub actual: TypedExpr,
    pub expected: Option<TypedExpr>,
}

impl RuntimeAssertion {
    /// Qualify the source label by declaration so two helpers can reuse it.
    /// Equality sites start with a line number, which cannot start a label.
    pub(super) fn ir_label(&self) -> String {
        match &self.label {
            Some(label) => format!("bx_check_{}_{label}", self.owner),
            None => format!(
                "bx_check_{}_{}_{}",
                self.owner, self.position.line, self.position.column
            ),
        }
    }

    pub(super) fn inputs(&self) -> impl Iterator<Item = &TypedExpr> {
        std::iter::once(&self.actual)
            .chain(&self.expected)
            .chain(&self.active)
    }
}

/// Resolved operations, including field projections in declaration order.
#[derive(Clone, Debug)]
pub enum TypedExprKind {
    /// DSLX constexpr evaluation requires every operand. Runtime lowering
    /// uses the result after the scope's ordinary bindings have been emitted.
    Sequence {
        operands: Vec<TypedExpr>,
        result: Box<TypedExpr>,
        /// DSLX bytecode executes let initializers on the selected path of
        /// a concrete call or loop. An unreferenced let in a predicate's
        /// immediate scope need not itself be constexpr.
        bytecode_only: bool,
    },
    For(Box<TypedFor>),
    Map(Box<TypedMap>),
    Name(String),
    Literal(IrValue),
    Tuple(Vec<TypedExpr>),
    /// Explicit elements. Trailing fill reuses the last value up to the
    /// array length in the enclosing expression's type.
    Array(Vec<TypedExpr>),
    Index {
        value: Box<TypedExpr>,
        index: Box<TypedExpr>,
        /// All index inputs are constexpr. A helper may supply the value
        /// after the checker first attempted to verify its bounds.
        constant_index: bool,
    },
    ArrayUpdate {
        array: Box<TypedExpr>,
        index: Box<TypedExpr>,
        replacement: Box<TypedExpr>,
    },
    Builtin {
        op: BuiltinOp,
        args: Vec<TypedExpr>,
    },
    /// A constant bit offset; the result type supplies the resolved width.
    StaticSlice {
        value: Box<TypedExpr>,
        start: usize,
    },
    WidthSlice {
        value: Box<TypedExpr>,
        start: Box<TypedExpr>,
    },
    TupleIndex {
        value: Box<TypedExpr>,
        index: usize,
    },
    /// Project one field of a shared tuple without copying the complete tuple
    /// type and expression into every projection of a destructuring pattern.
    BindingTupleIndex {
        name: String,
        index: usize,
    },
    Call {
        name: String,
        args: Vec<TypedExpr>,
    },
    /// A concrete imported DSLX function specialization.
    ImportedCall {
        /// Index of the specialization in [`CheckedModule::imported_calls`].
        id: usize,
        args: Vec<TypedExpr>,
    },
    Unary {
        op: UnaryOp,
        value: Box<TypedExpr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<TypedExpr>,
        right: Box<TypedExpr>,
    },
    Cast {
        value: Box<TypedExpr>,
    },
    Assert(Box<RuntimeAssertion>),
    AssertCall(Box<AssertCall>),
    If {
        condition: Box<TypedExpr>,
        then_value: Box<TypedExpr>,
        else_value: Box<TypedExpr>,
    },
    Match {
        subject: Box<TypedExpr>,
        arms: Vec<TypedMatchArm>,
    },
    InstanceOutput {
        instance: String,
        port: String,
    },
}

pub(super) fn bits(ty: &Type) -> Option<(bool, usize)> {
    match ty {
        Type::Bool => Some((false, 1)),
        Type::Bits { signed, width } => Some((*signed, *width)),
        Type::Enum { .. }
        | Type::Tuple(_)
        | Type::Named(_)
        | Type::Applied { .. }
        | Type::ParametricStruct { .. }
        | Type::TypeApplied { .. }
        | Type::MixedApplied { .. }
        | Type::ParametricBits { .. }
        | Type::ParametricArray { .. }
        | Type::Array { .. } => None,
    }
}

/// Scalar IR representation, including nominal enum types.
pub(crate) fn repr_bits(ty: &Type) -> Option<(bool, usize)> {
    match ty {
        Type::Enum { signed, width, .. } => Some((*signed, *width)),
        _ => bits(ty),
    }
}

impl TypedExprKind {
    /// Assertions and calls containing them are always lexical bindings.
    /// A nested body has already summarized its own effects.
    pub(super) fn has_assertions(&self) -> bool {
        match self {
            K::Assert(_) | K::AssertCall(_) => true,
            K::For(fold) => fold.has_assertions,
            K::Map(map) => map.has_assertions,
            _ => false,
        }
    }
}

/// Collect free value names in source order so a let can read an enclosing
/// binding before introducing its own. Nested bodies supply their captures.
fn body_inputs(bindings: &[CheckedBinding], output: &TypedExpr) -> BTreeMap<String, CaptureUse> {
    let mut bound = BTreeSet::new();
    let mut inputs = BTreeMap::new();
    let mut record = |expr: &TypedExpr, bound: &BTreeSet<&str>, binding_use: CaptureUse| {
        expr.all_inputs(true, &mut |name, usage| {
            if !bound.contains(name) {
                let modes = binding_use.0 & usage.0;
                if modes != 0 {
                    inputs
                        .entry(name.to_owned())
                        .or_insert_with(CaptureUse::default)
                        .0 |= modes;
                }
            }
            true
        });
    };
    for binding in bindings {
        record(&binding.value, &bound, binding.usage());
        bound.insert(binding.name.as_str());
    }
    record(output, &bound, CaptureUse::VALUE);
    inputs
}

impl TypedFor {
    /// Resolve body dependencies once, removing local binders and retaining
    /// whether constant evaluation needs the induction element.
    pub(super) fn new(
        element: Param,
        accumulator: Param,
        iterable: TypedIterable,
        trip_count: usize,
        reverse: bool,
        seed: TypedExpr,
        body: (Vec<CheckedBinding>, TypedExpr),
    ) -> Self {
        let (bindings, output) = body;
        let mut captures = body_inputs(&bindings, &output);
        let uses_element = captures
            .remove(&element.name)
            .is_some_and(CaptureUse::constexpr);
        captures.remove(&accumulator.name);
        Self {
            element,
            accumulator,
            iterable,
            trip_count,
            has_assertions: trip_count != 0
                && bindings.iter().any(|b| b.value.kind.has_assertions()),
            reverse,
            seed,
            bindings,
            output,
            captures,
            uses_element,
        }
    }

    /// Whether constexpr evaluation needs the induction element's value.
    pub(super) fn uses_element(&self) -> bool {
        self.uses_element
    }
}

impl TypedMap {
    /// Record the checked body's free names after binding the map element.
    pub fn new(
        array: TypedExpr,
        element: Param,
        bindings: Vec<CheckedBinding>,
        output: TypedExpr,
    ) -> Self {
        let mut captures = body_inputs(&bindings, &output);
        captures.remove(&element.name);
        Self {
            array,
            element,
            has_assertions: bindings.iter().any(|b| b.value.kind.has_assertions()),
            bindings,
            output,
            captures,
        }
    }
}

/// Scalar storage includes at least one word, even for zero-width bits.
pub(crate) fn scalar_value_work(width: usize) -> usize {
    width.div_ceil(64).max(1)
}

/// Value storage accumulated while visiting tuple fields in either BX or IR.
#[derive(Clone, Copy)]
pub(crate) struct TupleWork(pub(crate) usize);

impl TupleWork {
    pub(crate) const EMPTY: Self = Self(1);

    pub(crate) fn with_field(self, field_work: usize) -> Self {
        Self(self.0.saturating_add(field_work))
    }
}

/// An empty array owns the compact element descriptor. A nonempty array
/// stores one value per element. Compute only the cost needed for this length.
pub(crate) fn array_storage_work(
    length: usize,
    element_value_work: impl FnOnce() -> usize,
    element_type_nodes: impl FnOnce() -> usize,
) -> usize {
    let contents = if length == 0 {
        element_type_nodes()
    } else {
        element_value_work().saturating_mul(length)
    };
    contents.saturating_add(1)
}

/// Estimate aggregate storage from the compact IR layout before allocating
/// elements.
pub(crate) fn value_layout_work(ty: &IrType) -> usize {
    match ty {
        IrType::Token => 1,
        IrType::Bits(width) => scalar_value_work(*width),
        IrType::Tuple(fields) => {
            fields
                .iter()
                .fold(TupleWork::EMPTY, |work, field| {
                    work.with_field(value_layout_work(field))
                })
                .0
        }
        IrType::Array(array) => array_value_work(&array.element_type, array.element_count),
    }
}

/// An empty IR array retains a compact element type even when no elements
/// are allocated. Each nested empty array has its own descriptor.
pub(super) fn array_value_work(element: &IrType, length: usize) -> usize {
    array_storage_work(
        length,
        || value_layout_work(element),
        || ir_type_nodes(element),
    )
}

/// Count owned IR type nodes. An array stores its element descriptor once.
pub(crate) fn ir_type_nodes(ty: &IrType) -> usize {
    match ty {
        IrType::Token | IrType::Bits(_) => 1,
        IrType::Tuple(fields) => fields.iter().fold(1usize, |nodes, field| {
            nodes.saturating_add(ir_type_nodes(field))
        }),
        IrType::Array(array) => ir_type_nodes(&array.element_type).saturating_add(1),
    }
}

/// Bound concrete value construction at the operation that expands the layout.
pub(crate) fn check_value_materialization(ty: &IrType) -> Result<(), String> {
    check_materialization_work(ty, value_layout_work(ty))
}

/// Apply the same storage limit to a checked BX shape or a lowered IR layout.
pub(crate) fn check_materialization_work(
    ty: &impl std::fmt::Display,
    work: usize,
) -> Result<(), String> {
    let limit = crate::check::MAX_TYPE_SIZE;
    if work > limit {
        return Err(format!(
            "value of type {ty} exceeds the materialization limit of {limit}"
        ));
    }
    Ok(())
}

/// Storage and arithmetic work of a concrete value produced inside a loop.
/// Charge array elements through their cached type, including nominal
/// payloads whose lowered representation is a tuple.
pub(crate) fn constant_work(value: &IrValue) -> usize {
    match value {
        IrValue::Token => 1,
        IrValue::Bits(bits) => scalar_value_work(bits.get_bit_count()),
        IrValue::Tuple(fields) => {
            fields
                .iter()
                .map(constant_work)
                .fold(TupleWork::EMPTY, TupleWork::with_field)
                .0
        }
        IrValue::Array(array) => array_value_work(array.element_type(), array.elements().len()),
    }
}

impl TypedExpr {
    /// The runtime value after skipping compile-time operand checks.
    pub(super) fn runtime_result(&self) -> &Self {
        let mut result = self;
        while let K::Sequence { result: inner, .. } = &result.kind {
            result = inner;
        }
        result
    }

    /// Visit the value dependencies of an expression, with lexical binders
    /// removed from nested loop and map bodies.
    pub(super) fn all_inputs(
        &self,
        branches: bool,
        accept: &mut dyn FnMut(&str, CaptureUse) -> bool,
    ) -> bool {
        match &self.kind {
            K::Sequence {
                operands, result, ..
            } => {
                (!branches
                    || operands.iter().all(|operand| {
                        operand.all_inputs(true, &mut |name, usage| {
                            !usage.constexpr() || accept(name, CaptureUse::CONSTEXPR)
                        })
                    }))
                    && result.all_inputs(branches, accept)
            }
            K::Name(name) | K::BindingTupleIndex { name, .. } => {
                let usage = if name.starts_with(MATCH_LET_PREFIX) {
                    CaptureUse(CaptureUse::SYNTHESIS.0 | CaptureUse::TEST_DISCARD.0)
                } else {
                    CaptureUse::VALUE
                };
                accept(name, usage)
            }
            K::Literal(_) => true,
            K::InstanceOutput { instance, port } => {
                accept(&format!("{instance}.{port}"), CaptureUse::VALUE)
            }
            K::For(fold) if !branches && fold.trip_count == 0 => {
                fold.seed.all_inputs(branches, accept)
            }
            K::Map(map) => {
                map.array.all_inputs(branches, accept)
                    && (!branches
                        || map
                            .captures
                            .iter()
                            .all(|(name, usage)| accept(name, *usage)))
            }
            K::Call { .. } | K::ImportedCall { .. } if !branches => true,
            K::For(fold) => {
                fold.seed.all_inputs(branches, accept)
                    && match &fold.iterable {
                        TypedIterable::Array(array) => array.all_inputs(branches, accept),
                        TypedIterable::Range { .. } => true,
                    }
                    && (!branches
                        || fold
                            .captures
                            .iter()
                            .all(|(name, usage)| accept(name, *usage)))
            }
            K::Tuple(items)
            | K::Array(items)
            | K::Builtin { args: items, .. }
            | K::Call { args: items, .. }
            | K::ImportedCall { args: items, .. } => {
                items.iter().all(|item| item.all_inputs(branches, accept))
            }
            K::AssertCall(call) => call
                .args
                .iter()
                .chain(&call.active)
                .all(|e| e.all_inputs(branches, accept)),
            K::Assert(check) => check.inputs().all(|e| e.all_inputs(branches, accept)),
            K::TupleIndex { value, .. }
            | K::StaticSlice { value, .. }
            | K::Cast { value }
            | K::Unary { value, .. } => value.all_inputs(branches, accept),
            K::Index {
                value: left,
                index: right,
                ..
            }
            | K::WidthSlice {
                value: left,
                start: right,
            }
            | K::Binary { left, right, .. } => {
                left.all_inputs(branches, accept) && right.all_inputs(branches, accept)
            }
            K::If {
                condition,
                then_value,
                else_value,
            } => {
                condition.all_inputs(branches, accept)
                    && (!branches
                        || (then_value.all_inputs(branches, accept)
                            && else_value.all_inputs(branches, accept)))
            }
            K::ArrayUpdate {
                array,
                index,
                replacement,
            } => {
                array.all_inputs(branches, accept)
                    && index.all_inputs(branches, accept)
                    && replacement.all_inputs(branches, accept)
            }
            K::Match { subject, arms } => {
                subject.all_inputs(branches, accept)
                    && (!branches
                        || arms
                            .iter()
                            .all(|arm| arm.value.all_inputs(branches, accept)))
            }
        }
    }

    /// A let lifted from a match arm must still expose its free names to the
    /// match's constexpr capture check, including names in untaken branches.
    pub(super) fn match_capture_operands(&self) -> Vec<TypedExpr> {
        let mut names = BTreeSet::new();
        self.all_inputs(true, &mut |name, usage| {
            if usage.constexpr() {
                names.insert(name.to_owned());
            }
            true
        });
        names
            .into_iter()
            .map(|name| TypedExpr {
                // Only availability is observed. No hardware value is emitted.
                ty: Type::Tuple(Vec::new()),
                kind: K::Name(name),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use xlsynth_pir::IrValue;

    use super::{
        CONSTEXPR_PREFIX, CheckedBinding, TEST_DISCARD_PREFIX, Type, TypedExpr, TypedExprKind,
        body_inputs,
    };

    #[test]
    fn a_constexpr_capture_can_also_be_needed_by_pure_test_execution() {
        let reference = TypedExpr {
            ty: Type::Bool,
            kind: TypedExprKind::Name("x".into()),
        };
        let output = TypedExpr {
            ty: Type::Bool,
            kind: TypedExprKind::Literal(IrValue::bool(true)),
        };
        for order in [
            [CONSTEXPR_PREFIX, TEST_DISCARD_PREFIX],
            [TEST_DISCARD_PREFIX, CONSTEXPR_PREFIX],
        ] {
            let bindings = order.map(|prefix| CheckedBinding {
                origin: None,
                name: format!("{prefix}0"),
                value: reference.clone(),
            });
            let usage = body_inputs(&bindings, &output)["x"];
            assert!(usage.constexpr());
            assert!(usage.runtime(true));
            assert!(!usage.runtime(false));
        }
    }
}
