// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use xlsynth_pir::{
    IrBits, IrValue,
    ir::Type as IrType,
    ir_value_utils::{ir_bits_to_usize, ir_bits_to_usize_in_range},
    validity::ValidityRule,
};

use crate::ast::{
    BinaryOp, ExternBlock, ExternFn, OutputCycles, Param, SourceFile, SourcePosition, SourceSpan,
    StructDef, Type, UnaryOp,
};
use crate::builtin::BuiltinOp;
use crate::bx_import::library_item;
use crate::dslx_import::{ImportResolver, ImportedCall, ResolvedImports};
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
    /// Timing error to report after verifying a block with deferred wires.
    pub timing_error: Option<String>,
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

    /// Compare a constant with this pattern using each member type's
    /// signedness.
    pub(crate) fn matches_value(&self, value: &IrValue, ty: &Type) -> Result<bool, String> {
        self.matches_counted(value, ty, &mut |_| Some(()))
            .ok_or_else(|| "constant match subject does not conform to its checked type".into())
    }

    /// Visit members until one fails, charging for each comparison before doing
    /// it.
    fn matches_counted(
        &self,
        value: &IrValue,
        ty: &Type,
        charge: &mut impl FnMut(usize) -> Option<()>,
    ) -> Option<bool> {
        Some(match self {
            Self::Wildcard => {
                charge(1)?;
                true
            }
            Self::Literal(literal) => {
                let value = value.as_bits().ok()?;
                charge(value.get_bit_count().div_ceil(64).max(1))?;
                value == literal
            }
            Self::Range {
                start,
                end,
                inclusive,
            } => {
                let value = value.as_bits().ok()?;
                let words = value.get_bit_count().div_ceil(64).max(1);
                charge(words * (2 + usize::from(*inclusive)))?;
                let (signed, _) = repr_bits(ty)?;
                let at_or_above = if signed {
                    value.sge(start)
                } else {
                    value.uge(start)
                };
                let below = if signed {
                    value.slt(end)
                } else {
                    value.ult(end)
                };
                at_or_above && (below || *inclusive && value == end)
            }
            Self::Tuple(patterns) => {
                charge(1)?;
                let (Type::Tuple(types), IrValue::Tuple(values)) = (ty, value) else {
                    return None;
                };
                if patterns.len() != types.len() || patterns.len() != values.len() {
                    return None;
                }
                for ((pattern, ty), value) in patterns.iter().zip(types).zip(values.iter()) {
                    if !pattern.matches_counted(value, ty, charge)? {
                        return Some(false);
                    }
                }
                true
            }
        })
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

    fn constexpr(self) -> bool {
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
    /// The source label for `assert!` or `fail!`; `assert_eq` reports its
    /// operands instead.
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

/// A constant's consumer determines which lexical inputs it must evaluate.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum ConstantUse {
    Bx,
    RegisterReset,
    Dslx,
    /// A lexical const, type alias or const_assert! requires its declaration's
    /// constexpr operands, including prerequisites of projected bindings.
    Declaration,
    /// Evaluate the entire subject with the captures required by DSLX match
    /// bytecode. Referenced outer lets still replay as ordinary declarations.
    MatchSubject,
}

impl ConstantUse {
    /// Use declaration rules for references to lets enclosing a match subject.
    pub(super) fn binding_use(self) -> Self {
        match self {
            Self::MatchSubject => Self::Declaration,
            usage => usage,
        }
    }

    pub(super) fn is_bx(self) -> bool {
        matches!(self, Self::Bx | Self::RegisterReset)
    }

    fn requires_capture(self, capture: CaptureUse) -> bool {
        match self {
            Self::Declaration | Self::MatchSubject => capture.constexpr(),
            Self::Dslx => capture.runtime(false),
            Self::Bx | Self::RegisterReset => false,
        }
    }
}

/// A known lexical constant, or the checked let to replay if a required
/// constant later needs a value that speculative folding deferred.
pub(super) enum ConstantBinding {
    Known(IrValue),
    /// An abstract callback's result can be used after specialization.
    CallbackDependent,
    /// BX folded a selected path. DSLX may need to inspect other inputs
    /// when this let is used as a value parametric.
    Selected {
        value: IrValue,
        definition: usize,
        /// A value-parametric replay may still have skipped assertion operands.
        parametric_ready: bool,
    },
    Deferred(usize),
    /// A pure call can be replayed for a reset or assertion. Ordinary
    /// constexpr consumers can replay it in modules that retain parametric
    /// inputs.
    DeferredCall {
        definition: usize,
        parametric_inputs: bool,
    },
}

/// A checked expression could not finish evaluating in the current context.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ConstantFailure {
    InvalidEnumCast(String),
    ImportedCall(String),
    /// A concrete native call is executed only during required evaluation.
    NeedsImport,
    WorkLimit,
    Deferred(BTreeSet<usize>),
    /// A checked call needs the callback implementation to produce a value.
    UnboundCallback,
    /// An operation needs a constant already deferred by the abstract body.
    DeferredCallbackValue,
    /// An ordinary speculative fold reached a call. A value-parametric use
    /// can replay the let with the module's concrete functions available.
    NeedsFunctions,
    PendingFunction(usize),
}

/// Helper implementations available for the current fold. Speculative folds
/// defer native execution until the enclosing expression demands its value.
#[derive(Default)]
pub(super) struct ConstantCallees<'a> {
    pub(super) local: Option<&'a mut ConstantFunctions>,
    pub(super) imports: Option<&'a mut ImportResolver>,
}

/// Memoize concrete local function calls while evaluating an initializer or
/// a value-parametric binding in its lexical scope.
pub(super) struct ConstantFunctions {
    available: AvailableFunctions,
    pub(super) pending_symbols: HashMap<usize, String>,
    values: HashMap<ConstantCall, FoldedConstant>,
    /// Counts evaluations that reached a helper, including cache hits.
    pub(super) calls: usize,
}

/// An evaluated value and whether a BX fold omitted DSLX constexpr work.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct FoldedConstant {
    pub(super) value: IrValue,
    pub(super) needs_dslx_replay: bool,
}

/// Concrete checked functions available to constexpr evaluation, including
/// specializations first requested within the initializer itself.
pub(super) type AvailableFunctions = Rc<RefCell<BTreeMap<String, Rc<CheckedFunction>>>>;

/// The cache key for a pure local helper applied to concrete arguments.
#[derive(Eq, PartialEq, Hash)]
struct ConstantCall {
    name: String,
    arguments: Vec<IrValue>,
    usage: ConstantUse,
}

impl ConstantFunctions {
    pub(super) fn new(available: AvailableFunctions) -> Self {
        Self {
            available,
            pending_symbols: HashMap::new(),
            values: HashMap::new(),
            calls: 0,
        }
    }
}

impl ConstantBinding {
    /// Preserve the defining let when a BX fold selected only constant paths.
    /// A later DSLX assertion or value parametric can replay it under DSLX
    /// rules.
    pub(super) fn folded(
        value: IrValue,
        definition: usize,
        parametric_ready: bool,
        assertion_ready: bool,
    ) -> Self {
        if assertion_ready {
            Self::Known(value)
        } else {
            Self::Selected {
                value,
                definition,
                parametric_ready,
            }
        }
    }

    pub(super) fn deferred_definition(
        &self,
        usage: ConstantUse,
        has_functions: bool,
    ) -> Option<usize> {
        match self {
            Self::Deferred(index) => Some(*index),
            Self::DeferredCall {
                definition,
                parametric_inputs,
            } if has_functions
                && (*parametric_inputs
                    || matches!(usage, ConstantUse::RegisterReset | ConstantUse::Declaration)) =>
            {
                Some(*definition)
            }
            Self::Selected {
                definition,
                parametric_ready,
                ..
            } if usage == ConstantUse::Declaration
                || usage == ConstantUse::Dslx && !parametric_ready =>
            {
                Some(*definition)
            }
            _ => None,
        }
    }

    fn read(&self, work: &mut CountedWork<'_>) -> Option<&IrValue> {
        if let Some(index) = self.deferred_definition(work.usage, work.functions.is_some()) {
            work.failure = Some(ConstantFailure::Deferred(BTreeSet::from([index])));
            return None;
        }
        match self {
            Self::Known(value) => Some(value),
            Self::CallbackDependent => {
                work.failure = Some(ConstantFailure::DeferredCallbackValue);
                None
            }
            Self::Selected { value, .. } => {
                work.needs_dslx_replay = true;
                Some(value)
            }
            Self::DeferredCall { .. } => {
                // Propagate the requirement through enclosing let definitions.
                if work.usage.is_bx() {
                    work.failure = Some(ConstantFailure::NeedsFunctions);
                }
                None
            }
            Self::Deferred(_) => unreachable!("deferred definition handled above"),
        }
    }
}

/// Read outer constants and iteration locals only along the selected
/// evaluation path. An uncomputed local identifies its defining statement
/// in the active iteration so the evaluator can resume after computing it.
enum ConstantScope<'a> {
    Outer(&'a BTreeMap<String, ConstantBinding>),
    Iteration {
        parent: &'a Self,
        locals: &'a BTreeMap<&'a str, IrValue>,
        definitions: &'a BTreeMap<&'a str, usize>,
        before: usize,
        depth: usize,
    },
}

impl ConstantScope<'_> {
    fn depth(&self) -> usize {
        match self {
            Self::Outer(_) => 0,
            Self::Iteration { depth, .. } => *depth,
        }
    }

    fn read(&self, name: &str, work: &mut CountedWork<'_>) -> Option<&IrValue> {
        let mut scope = self;
        loop {
            match scope {
                Self::Outer(bindings) => return bindings.get(name)?.read(work),
                Self::Iteration {
                    parent,
                    locals,
                    definitions,
                    before,
                    depth,
                } => {
                    match definitions.get(name) {
                        Some(&index) if index < *before => {
                            if let Some(value) = locals.get(name) {
                                return Some(value);
                            }
                            work.missing_local = Some((*depth, BTreeSet::from([index])));
                            return None;
                        }
                        None if let Some(value) = locals.get(name) => return Some(value),
                        _ => { /* This scope has no preceding binding of the name. */ }
                    }
                    scope = parent;
                }
            }
        }
    }
}

/// One constant evaluation charges loop and map iterations to its caller's
/// budget.
struct CountedWork<'a> {
    enums: &'a BTreeMap<String, CheckedEnum>,
    remaining: &'a mut usize,
    inside_loop: bool,
    /// A DSLX constexpr match evaluates its subject and selected arm as
    /// bytecode.
    inside_match: bool,
    needs_dslx_replay: bool,
    usage: ConstantUse,
    failure: Option<ConstantFailure>,
    missing_local: Option<(usize, BTreeSet<usize>)>,
    functions: Option<&'a mut ConstantFunctions>,
    imports: Option<&'a mut ImportResolver>,
}

/// Reserve room for one syntax-depth-limited expression tree at initializer
/// and helper entry. In debug builds its 64 recursive frames can consume
/// several hundred KiB. A stack segment preserves the caller's partially
/// evaluated maps, loops, and arguments while a nested helper runs.
fn on_constant_stack<T>(evaluate: impl FnOnce() -> T) -> T {
    const RED_ZONE: usize = 1024 * 1024;
    stacker::maybe_grow(RED_ZONE, 2 * RED_ZONE, evaluate)
}

impl CountedWork<'_> {
    /// Keep other failures intact when an operand can wait for specialization.
    fn take_callback_failure(&mut self) -> Option<ConstantFailure> {
        match self.failure {
            Some(ConstantFailure::UnboundCallback | ConstantFailure::DeferredCallbackValue) => {
                self.failure.take()
            }
            _ => None,
        }
    }

    /// When an abstract callback prevents evaluation, check the remaining
    /// eager operands for a definite error before deferring the result.
    fn eager_operand<'e>(
        &mut self,
        expr: &TypedExpr,
        following: impl IntoIterator<Item = &'e TypedExpr>,
        names: &ConstantScope<'_>,
    ) -> Option<IrValue> {
        let value = expr.constant_with_budget(names, self);
        if value.is_some() || self.usage != ConstantUse::Declaration {
            return value;
        }
        let deferred = self.take_callback_failure()?;
        for next in following {
            if next.constant_with_budget(names, self).is_none() {
                self.take_callback_failure()?;
            }
        }
        self.failure = Some(deferred);
        None
    }

    fn eager_values(
        &mut self,
        items: &[TypedExpr],
        names: &ConstantScope<'_>,
    ) -> Option<Vec<IrValue>> {
        items
            .iter()
            .enumerate()
            .map(|(i, expr)| self.eager_operand(expr, &items[i + 1..], names))
            .collect()
    }

    /// Queue the remaining unconditional lets of a selected assertion scope
    /// together. Retrying the scope once per let would rescan its whole prefix.
    fn queue_sequence_inputs(&mut self, names: &ConstantScope<'_>, operands: &[TypedExpr]) {
        let bytecode = names.depth() != 0 || self.inside_match;
        match (names, &mut self.missing_local, &mut self.failure) {
            (
                ConstantScope::Iteration {
                    locals,
                    definitions,
                    before,
                    depth,
                    ..
                },
                Some((owner, pending)),
                _,
            ) if owner == depth => {
                for operand in operands {
                    operand.unconditional_sequence_inputs(bytecode, &mut |name, _| {
                        if let Some(&index) = definitions.get(name)
                            && index < *before
                            && !locals.contains_key(name)
                        {
                            pending.insert(index);
                        }
                        true
                    });
                }
            }
            (ConstantScope::Outer(bindings), _, Some(ConstantFailure::Deferred(pending))) => {
                for operand in operands {
                    operand.unconditional_sequence_inputs(bytecode, &mut |name, _| {
                        if let Some(index) = bindings.get(name).and_then(|b| {
                            b.deferred_definition(self.usage, self.functions.is_some())
                        }) {
                            pending.insert(index);
                        }
                        true
                    });
                }
            }
            _ => {
                // Another lexical scope owns this replay, or evaluation
                // failed without a deferred binding.
            }
        }
    }

    fn charge(&mut self, work: usize) -> Option<()> {
        if let Some(rest) = self.remaining.checked_sub(work) {
            *self.remaining = rest;
            Some(())
        } else {
            *self.remaining = 0;
            self.failure = Some(ConstantFailure::WorkLimit);
            None
        }
    }

    /// Bound a straight-line aggregate even when its components share storage.
    /// A subsequent equality or literal emission visits every logical member.
    fn check_aggregate_work(&mut self, work: usize) -> Option<()> {
        if work > crate::check::MAX_TYPE_SIZE {
            self.failure = Some(ConstantFailure::WorkLimit);
            return None;
        }
        Some(())
    }

    /// Convert a checked constant, charging the array elements before
    /// allocating or scanning their payload.
    fn cast(&mut self, value: &IrValue, from: &Type, to: &Type) -> Option<IrValue> {
        if let Type::Array { element, size } = to {
            let source = value.as_bits().ok()?;
            let width = bits(element)?.1;
            self.charge(size.saturating_mul(width.div_ceil(64).max(1)).max(1))?;
            let elements = (0..*size)
                .rev()
                .map(|i| IrValue::Bits(source.width_slice((i * width) as i64, width as i64)))
                .collect::<Vec<_>>();
            return IrValue::make_array_typed(IrType::Bits(width), &elements).ok();
        }
        let (_, width) = repr_bits(to)?;
        if let Type::Array { element, size } = from {
            if width == 0 {
                return Some(IrValue::Bits(IrBits::zero(0)));
            }
            let element_width = bits(element)?.1;
            self.charge(constant_work(value))?;
            let elements = value.as_elements().ok()?;
            // Visit each output bit once, starting in the last array element.
            return Some(IrValue::Bits(IrBits::from_lsb_fn(width, |i| {
                elements[size - 1 - i / element_width]
                    .as_bits()
                    .expect("checked cast from a bits array")
                    .get_bit(i % element_width)
                    .expect("bit index within element")
            })));
        }
        let source = value.as_bits().ok()?;
        if let Type::Enum { name, .. } = to {
            // DSLX bytecode checks the original bits before constructing an
            // enum. Hardware IR uses the ordinary bit conversion.
            if matches!(from, Type::Enum { .. }) || !self.enums.get(name)?.contains(source) {
                self.failure = Some(ConstantFailure::InvalidEnumCast(name.clone()));
                return None;
            }
        }
        let fill = repr_bits(from)?.0 && source.is_negative();
        Some(IrValue::Bits(IrBits::from_lsb_fn(width, |i| {
            source.get_bit(i).unwrap_or(fill)
        })))
    }

    /// Apply a preceding pure helper to concrete arguments in its own lexical
    /// scope. Charge arguments, definitions and body evaluation to the caller.
    fn call(
        &mut self,
        name: &str,
        args: &[TypedExpr],
        names: &ConstantScope<'_>,
    ) -> Option<IrValue> {
        if name == DEFERRED_CALLBACK_VALUE {
            self.failure = Some(ConstantFailure::DeferredCallbackValue);
            return None;
        }
        let Some(functions) = self.functions.as_mut() else {
            self.failure = Some(ConstantFailure::NeedsFunctions);
            return None;
        };
        functions.calls += 1;
        if name == UNBOUND_CALLBACK {
            // A concrete callback still needs constant arguments. Only defer
            // the declaration when its arguments have passed that check.
            self.eager_values(args, names)?;
            self.failure = Some(ConstantFailure::UnboundCallback);
            return None;
        }
        let symbol = if let Some(index) = name.strip_prefix(PENDING_FUNCTION_PREFIX) {
            let index = index
                .parse::<usize>()
                .expect("generated pending function index");
            let Some(symbol) = functions.pending_symbols.get(&index) else {
                self.failure = Some(ConstantFailure::PendingFunction(index));
                return None;
            };
            symbol.as_str()
        } else {
            name
        };
        let function = functions.available.borrow().get(symbol)?.clone();
        // Never evaluate just the value of an asserting function as a constant.
        if function.has_assertions() {
            return None;
        }
        let args = self.eager_values(args, names)?;
        self.charge(
            args.iter()
                .fold(1usize, |work, arg| work.saturating_add(constant_work(arg))),
        )?;
        let call = ConstantCall {
            name: function.name.clone(),
            arguments: args,
            // Ordinary BX and reset calls share evaluation rules once the
            // concrete arguments have crossed into the helper's lexical scope.
            usage: if self.usage.is_bx() {
                ConstantUse::Bx
            } else {
                self.usage
            },
        };
        if let Some(cached) = self.functions.as_ref()?.values.get(&call) {
            self.needs_dslx_replay |= cached.needs_dslx_replay;
            return Some(cached.value.clone());
        }
        let argument_replay = std::mem::take(&mut self.needs_dslx_replay);
        let result = on_constant_stack(|| self.function_body(&function, &call.arguments));
        let needs_dslx_replay = self.needs_dslx_replay;
        self.needs_dslx_replay |= argument_replay;
        let value = result?;
        self.functions.as_mut()?.values.insert(
            call,
            FoldedConstant {
                value: value.clone(),
                needs_dslx_replay,
            },
        );
        Some(value)
    }

    /// Execute the selected pure DSLX specialization with concrete BX inputs.
    fn imported_call(
        &mut self,
        id: usize,
        args: &[TypedExpr],
        names: &ConstantScope<'_>,
    ) -> Option<IrValue> {
        let args = self.eager_values(args, names)?;
        if self.imports.is_none() {
            self.failure = Some(ConstantFailure::NeedsImport);
            return None;
        }
        if let Some(functions) = self.functions.as_mut() {
            functions.calls += 1;
        }
        self.charge(
            args.iter()
                .fold(1usize, |sum, arg| sum.saturating_add(constant_work(arg))),
        )?;
        match self.imports.as_mut()?.evaluate_constant_call(id, args) {
            Ok(value) => {
                self.charge(constant_work(&value))?;
                Some(value)
            }
            Err(error) => {
                self.failure = Some(ConstantFailure::ImportedCall(error));
                None
            }
        }
    }

    /// Evaluate the checked bindings and output with only the callee's
    /// concrete parameters in scope.
    fn function_body(&mut self, function: &CheckedFunction, args: &[IrValue]) -> Option<IrValue> {
        self.charge(function.bindings.len())?;
        let definitions = function
            .bindings
            .iter()
            .enumerate()
            .map(|(i, b)| (b.name.as_str(), i))
            .collect();
        let mut locals = function
            .params
            .iter()
            .zip(args)
            .map(|(p, value)| (p.name.as_str(), value.clone()))
            .collect();
        let outer = std::mem::replace(&mut self.inside_loop, true);
        let result = constant_iteration(
            &function.bindings,
            &function.output,
            &ConstantScope::Outer(&BTreeMap::new()),
            &mut locals,
            &definitions,
            self,
        );
        self.inside_loop = outer;
        result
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

    /// Evaluate a fold with constant inputs, sharing the work budget across
    /// nested loops. Each evaluation of a typed body expression spends from
    /// this budget, so speculative folding cannot expand loops indefinitely.
    fn constant(
        &self,
        names: &ConstantScope<'_>,
        remaining: &mut CountedWork<'_>,
    ) -> Option<IrValue> {
        remaining.charge(1)?;
        let mut carry = self.seed.constant_with_budget(names, remaining)?;
        if self.trip_count == 0 {
            return Some(carry);
        }
        let array = match &self.iterable {
            TypedIterable::Array(array) => Some(array.constant_with_budget(names, remaining)?),
            TypedIterable::Range { .. } => None,
        };
        let element_work = match &self.iterable {
            TypedIterable::Range { start } if self.uses_element => {
                start.get_bit_count().div_ceil(64).max(1)
            }
            _ => 1,
        };
        remaining.charge(self.trip_count.saturating_mul(element_work))?;
        remaining.charge(self.bindings.len())?;
        let definitions = self
            .bindings
            .iter()
            .enumerate()
            .map(|(index, binding)| (binding.name.as_str(), index))
            .collect();
        let mut locals = BTreeMap::new();
        for ordinal in 0..self.trip_count {
            locals.clear();
            if self.uses_element {
                let ordinal = if self.reverse {
                    self.trip_count - 1 - ordinal
                } else {
                    ordinal
                };
                let element = match &self.iterable {
                    TypedIterable::Array(_) => array.as_ref()?.get_element(ordinal).ok()?,
                    TypedIterable::Range { start } => {
                        let offset =
                            IrBits::make_ubits(start.get_bit_count(), ordinal.try_into().ok()?)
                                .ok()?;
                        IrValue::Bits(start.add(&offset))
                    }
                };
                locals.insert(self.element.name.as_str(), element);
            }
            locals.insert(self.accumulator.name.as_str(), carry);
            carry = constant_iteration(
                &self.bindings,
                &self.output,
                names,
                &mut locals,
                &definitions,
                remaining,
            )?;
        }
        Some(carry)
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

    /// Evaluate each element in a child scope of the caller, sharing its work
    /// limit and resolving captured constants only when the body reads them.
    fn constant(&self, names: &ConstantScope<'_>, work: &mut CountedWork<'_>) -> Option<IrValue> {
        let array = self.array.constant_with_budget(names, work)?;
        let elements = array.as_elements().ok()?;
        work.charge(elements.len())?;
        work.charge(self.bindings.len())?;
        let definitions = self
            .bindings
            .iter()
            .enumerate()
            .map(|(index, b)| (b.name.as_str(), index))
            .collect();
        let mut locals = BTreeMap::new();
        let mut values = Vec::with_capacity(elements.len());
        for element in elements {
            locals.clear();
            locals.insert(self.element.name.as_str(), element.clone());
            values.push(constant_iteration(
                &self.bindings,
                &self.output,
                names,
                &mut locals,
                &definitions,
                work,
            )?);
        }
        IrValue::make_array(&values).ok()
    }
}

/// Evaluate only the lets that the iteration result reads. The explicit
/// stack preserves lexical order even for long chains of local aliases.
fn constant_iteration<'a>(
    bindings: &'a [CheckedBinding],
    output: &TypedExpr,
    parent: &ConstantScope<'_>,
    locals: &mut BTreeMap<&'a str, IrValue>,
    definitions: &BTreeMap<&str, usize>,
    work: &mut CountedWork<'_>,
) -> Option<IrValue> {
    let depth = parent.depth() + 1;
    let mut pending: Vec<usize> = Vec::new();
    loop {
        let index = pending.last().copied().unwrap_or(bindings.len());
        let expr = match bindings.get(index) {
            Some(binding) if locals.contains_key(binding.name.as_str()) => {
                pending.pop();
                continue;
            }
            Some(binding) => &binding.value,
            None => output,
        };
        let scope = ConstantScope::Iteration {
            parent,
            locals,
            definitions,
            before: index,
            depth,
        };
        if let Some(value) = expr.constant_with_budget(&scope, work) {
            let Some(index) = pending.pop() else {
                return Some(value);
            };
            locals.insert(bindings[index].name.as_str(), value);
        } else if work
            .missing_local
            .as_ref()
            .is_some_and(|(owner, _)| *owner == depth)
        {
            let (_, mut required) = work.missing_local.take().expect("checked owner");
            expr.all_inputs(false, &mut |name, _| {
                if let Some(&i) = definitions.get(name)
                    && i < index
                    && !locals.contains_key(name)
                {
                    required.insert(i);
                }
                true
            });
            work.charge(required.len())?;
            pending.extend(required.into_iter().rev());
        } else {
            return None;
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
fn array_value_work(element: &IrType, length: usize) -> usize {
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

/// Select the first matching arm, charging only the alternatives inspected
/// during counted constant evaluation. Range comparisons scan the bit value
/// for each endpoint and may also compare equality at the inclusive limit.
fn constant_match_arm<'a>(
    arms: &'a [TypedMatchArm],
    value: &IrValue,
    ty: &Type,
    work: &mut CountedWork<'_>,
) -> Option<&'a TypedExpr> {
    let mut charge = |cost| {
        if work.inside_loop {
            work.charge(cost)
        } else {
            Some(())
        }
    };
    for arm in arms {
        charge(1)?;
        for pattern in &arm.patterns {
            if pattern.matches_counted(value, ty, &mut charge)? {
                return Some(&arm.value);
            }
        }
    }
    None
}

impl TypedExpr {
    /// Visit an executed sequence operand, including prerequisites retained
    /// only for bytecode. Other expressions expose their unconditional inputs.
    fn unconditional_sequence_inputs(
        &self,
        bytecode: bool,
        visit: &mut dyn FnMut(&str, CaptureUse) -> bool,
    ) {
        if let K::Sequence {
            operands,
            result,
            bytecode_only,
        } = &self.kind
        {
            if !bytecode_only || bytecode {
                for operand in operands {
                    operand.unconditional_sequence_inputs(bytecode, visit);
                }
            }
            result.unconditional_sequence_inputs(bytecode, visit);
        } else {
            self.all_inputs(false, visit);
        }
    }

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
            K::TupleIndex { value, .. } | K::Cast { value } | K::Unary { value, .. } => {
                value.all_inputs(branches, accept)
            }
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

    /// Collect deferred lets needed unconditionally. Once a conditional's
    /// selector is known, the evaluator requests its chosen branch on demand.
    pub(super) fn deferred_inputs(
        &self,
        names: &BTreeMap<String, ConstantBinding>,
        pending: &mut BTreeSet<usize>,
        usage: ConstantUse,
        has_functions: bool,
    ) {
        self.all_inputs(false, &mut |name, _| {
            if let Some(index) = names
                .get(name)
                .and_then(|b| b.deferred_definition(usage, has_functions))
            {
                pending.insert(index);
            }
            true
        });
    }

    /// Ordinary BX bounds and dimensions require their value inputs on every
    /// branch. Additional operands retained for an assertion do not change
    /// these checks.
    pub(super) fn has_constant_inputs(&self, names: &BTreeSet<String>) -> bool {
        self.all_inputs(true, &mut |name, usage| {
            !usage.runtime(false) || names.contains(name)
        })
    }

    /// BX folding can skip a scope's expression statements and tuple
    /// prerequisites.
    pub(super) fn needs_dslx_inputs(&self, names: &BTreeMap<String, ConstantBinding>) -> bool {
        !self.all_inputs(true, &mut |name, usage| {
            !usage.constexpr()
                || usage.runtime(false)
                    && names
                        .get(name)
                        .and_then(|value| {
                            value.deferred_definition(
                                ConstantUse::Declaration,
                                /* has_functions= */ true,
                            )
                        })
                        .is_none()
        })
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

    /// Evaluate a lexical constant. Module initializers may additionally
    /// invoke the checked local functions visible at their declaration.
    pub(super) fn fold(
        &self,
        names: &BTreeMap<String, ConstantBinding>,
        remaining: &mut usize,
        replaying: bool,
        usage: ConstantUse,
        callees: ConstantCallees<'_>,
        enums: &BTreeMap<String, CheckedEnum>,
    ) -> Result<Option<FoldedConstant>, ConstantFailure> {
        let may_call = callees.local.is_some() || callees.imports.is_some();
        let mut work = CountedWork {
            enums,
            remaining,
            inside_loop: replaying,
            inside_match: usage == ConstantUse::MatchSubject,
            needs_dslx_replay: false,
            usage: usage.binding_use(),
            failure: None,
            missing_local: None,
            functions: callees.local,
            imports: callees.imports,
        };
        if replaying && work.charge(1).is_none() {
            return Err(ConstantFailure::WorkLimit);
        }
        let mut evaluate = || {
            self.evaluate_with_captures(
                &ConstantScope::Outer(names),
                &mut work,
                usage == ConstantUse::MatchSubject,
            )
        };
        let value = if may_call {
            on_constant_stack(evaluate)
        } else {
            evaluate()
        };
        if let Some(failure) = work.failure {
            Err(failure)
        } else {
            Ok(value.map(|value| FoldedConstant {
                value,
                needs_dslx_replay: work.needs_dslx_replay,
            }))
        }
    }

    fn constant_with_budget(
        &self,
        names: &ConstantScope<'_>,
        remaining: &mut CountedWork<'_>,
    ) -> Option<IrValue> {
        self.evaluate_with_captures(names, remaining, false)
    }

    /// Match subjects and bytecode-emitting expressions need all their free
    /// names to be available before executing the selected path.
    fn evaluate_with_captures(
        &self,
        names: &ConstantScope<'_>,
        remaining: &mut CountedWork<'_>,
        match_subject: bool,
    ) -> Option<IrValue> {
        // DSLX emits bytecode for a constexpr match or loop with bindings for
        // all its free names, including unselected arms. A helper's parameters
        // and iteration locals already have concrete values when executed.
        if !remaining.usage.is_bx()
            && names.depth() == 0
            && (match_subject || matches!(self.kind, K::Match { .. } | K::For(_) | K::Map(_)))
        {
            let mut deferred = None;
            let ready = self.all_inputs(true, &mut |name, usage| {
                if !remaining.usage.requires_capture(usage) {
                    return true;
                }
                if remaining.charge(1).is_none() {
                    return false;
                }
                if names.read(name, remaining).is_some() {
                    return true;
                }
                if let Some(failure) = remaining.take_callback_failure() {
                    // Bytecode needs every capture, even if a preceding one
                    // can only be evaluated after callback specialization.
                    deferred = Some(failure);
                    return true;
                }
                false
            });
            if !ready {
                return None;
            }
            if deferred.is_some() {
                remaining.failure = deferred;
                return None;
            }
        }
        let value = match &self.kind {
            K::Sequence {
                operands,
                result,
                bytecode_only,
            } => {
                if remaining.usage != ConstantUse::Declaration {
                    remaining.needs_dslx_replay = true;
                }
                if remaining.usage == ConstantUse::Declaration
                    && (!bytecode_only || names.depth() != 0 || remaining.inside_match)
                {
                    for (index, operand) in operands.iter().enumerate() {
                        let following = operands[index + 1..].iter().chain([result.as_ref()]);
                        if remaining.eager_operand(operand, following, names).is_none() {
                            remaining.queue_sequence_inputs(names, &operands[index..]);
                            return None;
                        }
                    }
                }
                result.constant_with_budget(names, remaining)
            }
            // As with a function call, do not fold just the data result of
            // an asserting body. constant_iteration visits only the bindings
            // the result reads, so it would miss fail!'s separate check.
            K::Map(_) | K::For(_) if self.kind.has_assertions() => None,
            K::Map(map) => {
                let outer = std::mem::replace(&mut remaining.inside_loop, true);
                let value = map.constant(names, remaining);
                remaining.inside_loop = outer;
                value
            }
            K::For(fold) => {
                let outer = std::mem::replace(&mut remaining.inside_loop, true);
                let value = fold.constant(names, remaining);
                remaining.inside_loop = outer;
                value
            }
            K::Literal(v) => Some(v.clone()),
            K::Name(name) => Some(names.read(name, remaining)?.clone()),
            K::Tuple(fields) => {
                let mut values = Vec::new();
                let mut work = TupleWork::EMPTY;
                for (i, field) in fields.iter().enumerate() {
                    let value = remaining.eager_operand(field, &fields[i + 1..], names)?;
                    work = work.with_field(constant_work(&value));
                    remaining.check_aggregate_work(work.0)?;
                    values.push(value);
                }
                Some(IrValue::Tuple(values.into()))
            }
            K::Array(elements) => {
                let Type::Array { size, .. } = &self.ty else {
                    return None;
                };
                let fill = size.checked_sub(elements.len())?;
                let (first, rest) = elements.split_first()?;
                let first = remaining.eager_operand(first, rest, names)?;
                // All elements have the same layout. Preflight the written
                // members and the ellipsis before copying a second value.
                let element_work = constant_work(&first);
                remaining
                    .check_aggregate_work(element_work.saturating_mul(*size).saturating_add(1))?;
                let mut values = Vec::with_capacity(elements.len());
                values.push(first);
                for (i, item) in rest.iter().enumerate() {
                    values.push(remaining.eager_operand(item, &rest[i + 1..], names)?);
                }
                if fill > 0 {
                    remaining.charge(fill.saturating_mul(element_work))?;
                    values.resize(*size, values.last()?.clone());
                }
                IrValue::make_array(&values).ok()
            }
            K::Index {
                value,
                index,
                constant_index,
            } => {
                let array = remaining.eager_operand(value, [index.as_ref()], names)?;
                let size = array.get_element_count().ok()?;
                let index = index.constant_with_budget(names, remaining)?;
                let bits = index.as_bits().ok()?;
                let i = if *constant_index || names.depth() > 0 || !remaining.usage.is_bx() {
                    // A helper, iteration or constexpr actual can supply an
                    // index whose bounds the checker could not yet verify.
                    ir_bits_to_usize_in_range(bits, size)?
                } else {
                    let last = size.checked_sub(1)?;
                    let index = ir_bits_to_usize(bits);
                    remaining.needs_dslx_replay |= index.is_none_or(|i| i > last);
                    index.unwrap_or(last).min(last)
                };
                array.get_element(i).ok()
            }
            K::ArrayUpdate {
                array,
                index,
                replacement,
            } => {
                let IrValue::Array(array) = remaining.eager_operand(
                    array,
                    [index.as_ref(), replacement.as_ref()],
                    names,
                )?
                else {
                    return None;
                };
                // DSLX constexpr evaluation requires an in-bounds update.
                // Runtime IR handles an out-of-bounds index as a no-op.
                let i = ir_bits_to_usize_in_range(
                    remaining
                        .eager_operand(index, [replacement.as_ref()], names)?
                        .as_bits()
                        .ok()?,
                    array.elements().len(),
                )?;
                let replacement = replacement.constant_with_budget(names, remaining)?;
                // Straight-line updates preserve the bounded input's layout.
                // Counted evaluation must reserve its copy before allocation.
                if remaining.inside_loop {
                    remaining.charge(array_value_work(
                        array.element_type(),
                        array.elements().len(),
                    ))?;
                }
                let mut elements = array.elements().to_vec();
                elements[i] = replacement;
                return IrValue::make_array_typed(array.element_type().clone(), &elements).ok();
            }
            K::Builtin { op, args } => {
                let args = remaining.eager_values(args, names)?;
                remaining.charge(op.evaluation_work(&args))?;
                if let Some(work) = op.aggregate_result_work(&args, remaining.inside_loop) {
                    remaining.charge(work)?;
                    // The aggregate was charged before expansion, including
                    // in loops where scalar results are charged below.
                    return op.evaluate(&args);
                }
                op.evaluate(&args)
            }
            K::WidthSlice { value, start } => {
                let value = remaining.eager_operand(value, [start.as_ref()], names)?;
                let source = value.as_bits().ok()?;
                let start = start.constant_with_budget(names, remaining)?;
                let width = bits(&self.ty)?.1;
                let slice = match ir_bits_to_usize_in_range(
                    start.as_bits().ok()?,
                    source.get_bit_count(),
                ) {
                    Some(offset) => source.width_slice(offset as i64, width as i64),
                    None => IrBits::zero(width),
                };
                Some(IrValue::Bits(slice))
            }
            K::TupleIndex { value, index } => value
                .constant_with_budget(names, remaining)?
                .get_element(*index)
                .ok(),
            K::BindingTupleIndex { name, index } => {
                names.read(name, remaining)?.get_element(*index).ok()
            }
            K::Call { name, args } => remaining.call(name, args, names),
            K::ImportedCall { id, args } => remaining.imported_call(*id, args, names),
            K::InstanceOutput { .. } | K::Assert(_) | K::AssertCall(_) => None,
            K::Match { subject, arms } => {
                let outer = std::mem::replace(&mut remaining.inside_match, true);
                let result = (|| {
                    let value = subject.constant_with_budget(names, remaining)?;
                    constant_match_arm(arms, &value, &subject.ty, remaining)?
                        .constant_with_budget(names, remaining)
                })();
                remaining.inside_match = outer;
                result
            }
            K::If {
                condition,
                then_value,
                else_value,
            } => {
                if condition
                    .constant_with_budget(names, remaining)?
                    .to_bool()
                    .ok()?
                {
                    then_value.constant_with_budget(names, remaining)
                } else {
                    else_value.constant_with_budget(names, remaining)
                }
            }
            K::Cast { value } => {
                let source = value.constant_with_budget(names, remaining)?;
                remaining.cast(&source, &value.ty, &self.ty)
            }
            K::Unary { op, value } => {
                let v = value
                    .constant_with_budget(names, remaining)?
                    .to_bits()
                    .ok()?;
                match op {
                    UnaryOp::Not => Some(IrValue::Bits(v.not())),
                    UnaryOp::Neg => Some(IrValue::Bits(v.negate())),
                }
            }
            K::Binary {
                op: BinaryOp::Concat,
                left,
                right,
            } if matches!(self.ty, Type::Array { .. }) => {
                let lhs = remaining.eager_operand(left, [right.as_ref()], names)?;
                let rhs = right.constant_with_budget(names, remaining)?;
                let (IrValue::Array(a), IrValue::Array(b)) = (&lhs, &rhs) else {
                    return None;
                };
                remaining.charge(constant_work(&lhs).saturating_add(constant_work(&rhs)))?;
                let elements = [a.elements(), b.elements()].concat();
                IrValue::make_array_typed(a.element_type().clone(), &elements).ok()
            }
            K::Binary { op, left, right } => {
                let lhs = remaining.eager_operand(left, [right.as_ref()], names)?;
                let rhs = right.constant_with_budget(names, remaining)?;
                if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
                    return Some(IrValue::bool((lhs == rhs) == (*op == BinaryOp::Eq)));
                }
                let a = lhs.as_bits().ok()?;
                let b = rhs.as_bits().ok()?;
                let (signed, width) = bits(&left.ty)?;
                let result = match op {
                    BinaryOp::Add => a.add(b),
                    BinaryOp::Sub => a.sub(b),
                    BinaryOp::Mul => a.umul(b).width_slice(0, width as i64),
                    BinaryOp::Div if signed => a.sdiv(b),
                    BinaryOp::Div => a.udiv(b),
                    BinaryOp::Mod if signed => a.smod(b),
                    BinaryOp::Mod => a.umod(b),
                    BinaryOp::And | BinaryOp::LogicalAnd => a.and(b),
                    BinaryOp::Or | BinaryOp::LogicalOr => a.or(b),
                    BinaryOp::Xor => a.xor(b),
                    BinaryOp::Lt => IrBits::bool(if signed { a.slt(b) } else { a.ult(b) }),
                    BinaryOp::Le => IrBits::bool(if signed { a.sle(b) } else { a.ule(b) }),
                    BinaryOp::Gt => IrBits::bool(if signed { a.sgt(b) } else { a.ugt(b) }),
                    BinaryOp::Ge => IrBits::bool(if signed { a.sge(b) } else { a.uge(b) }),
                    BinaryOp::Shl | BinaryOp::Shr => {
                        let shift = ir_bits_to_usize(b).unwrap_or(width).min(width) as i64;
                        if *op == BinaryOp::Shl {
                            a.shll(shift)
                        } else if signed {
                            a.shra(shift)
                        } else {
                            a.shrl(shift)
                        }
                    }
                    BinaryOp::Concat => IrBits::from_lsb_fn(bits(&self.ty)?.1, |i| {
                        if i < b.get_bit_count() {
                            b.get_bit(i).expect("index within right operand")
                        } else {
                            a.get_bit(i - b.get_bit_count())
                                .expect("index within left operand")
                        }
                    }),
                    BinaryOp::Eq | BinaryOp::Ne => {
                        unreachable!("equality evaluated on arbitrary values above")
                    }
                };
                Some(IrValue::Bits(result))
            }
        }?;
        // A register reset can call a helper without materializing and
        // charging every straight-line expression around it. Its returned
        // value still consumes work, including on a cache hit.
        if remaining.inside_loop || matches!(self.kind, K::Call { .. }) {
            remaining.charge(constant_work(&value))?;
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use xlsynth_pir::{IrBits, IrValue};

    use super::{
        CONSTEXPR_PREFIX, CheckedBinding, CheckedStmtKind, ConstantBinding, ConstantCallees,
        ConstantFailure, ConstantFunctions, ConstantUse, TEST_DISCARD_PREFIX, Type, TypedExpr,
        TypedExprKind, body_inputs,
    };
    use crate::{check_module, parse_module};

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

    #[test]
    fn nested_constant_helper_expressions_fit_a_small_stack() -> Result<(), String> {
        let source = format!(
            "fn inner(x:u8)->u8 {{ {}x }} fn outer(x:u8)->u8 {{ {}inner(x) }} fn result()->u8 {{ outer(u8:1) }}",
            "!".repeat(60),
            "!".repeat(27),
        );
        let functions = check_module(&parse_module(&source)?)?.functions;
        // Exercise only evaluation, after the parser and checker have released
        // their frames. Each helper expression fits individually on this stack.
        std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(move || {
                let available: super::AvailableFunctions = Default::default();
                for f in functions {
                    available
                        .borrow_mut()
                        .insert(f.name.clone(), super::Rc::new(f));
                }
                let result = available.borrow()["result"].clone();
                let mut calls = ConstantFunctions::new(available);
                let mut remaining = crate::check::MAX_TYPE_SIZE;
                assert_eq!(
                    result
                        .output
                        .fold(
                            &BTreeMap::new(),
                            &mut remaining,
                            true,
                            ConstantUse::Bx,
                            ConstantCallees {
                                local: Some(&mut calls),
                                imports: None
                            },
                            &BTreeMap::new(),
                        )
                        .map(|v| v.map(|fold| fold.value)),
                    Ok(Some(IrValue::make_ubits(8, 254).unwrap()))
                );
            })
            .map_err(|e| e.to_string())?
            .join()
            .expect("constant evaluator thread completed");
        Ok(())
    }

    #[test]
    fn speculative_aggregate_folding_bounds_members_before_visiting_the_rest() -> Result<(), String>
    {
        let module = parse_module(
            r#"
type Lane = u1[1024][512];
fn tupled(x: Lane, pending: Lane) -> (Lane, Lane, Lane) { (x, x, pending) }
fn arrayed(x: Lane, pending: Lane) -> Lane[3] { [x, pending, x] }
"#,
        )?;
        let checked = check_module(&module)?;
        // Sharing the row keeps the fixture small. Its logical cost is still
        // 512 copies, so two lanes exceed the concrete value budget.
        let row =
            IrValue::make_array(&vec![IrValue::bool(false); 1024]).map_err(|e| e.to_string())?;
        let lane = IrValue::make_array(&vec![row; 512]).map_err(|e| e.to_string())?;
        let inputs = BTreeMap::from([("x".to_owned(), ConstantBinding::Known(lane))]);
        // Reading 'pending' would return an unknown result. The tuple's first
        // two members or the array's first member and length establish the
        // limit before the evaluator reaches that input.
        for function in &checked.functions {
            let mut budget = crate::check::MAX_TYPE_SIZE;
            assert_eq!(
                function.output.fold(
                    &inputs,
                    &mut budget,
                    false,
                    ConstantUse::Bx,
                    ConstantCallees::default(),
                    &BTreeMap::new(),
                ),
                Err(ConstantFailure::WorkLimit),
                "{}",
                function.name,
            );
        }
        Ok(())
    }

    #[test]
    fn constexpr_array_builtins_charge_wide_results_before_expansion() -> Result<(), String> {
        let module = parse_module(
            r#"
fn sliced(x: uN[256][2], witness: uN[256][8]) -> uN[256][8] {
    array_slice(x, u32:0, witness)
}
fn paired(x: uN[256][2]) -> (uN[256], uN[256])[2] { zip(x, x) }
"#,
        )?;
        let checked = check_module(&module)?;
        let word = IrValue::Bits(IrBits::zero(256));
        let x = IrValue::make_array(&[word.clone(), word.clone()]).map_err(|e| e.to_string())?;
        let inputs = BTreeMap::from([("x".to_owned(), ConstantBinding::Known(x))]);
        let pair = IrValue::make_tuple(&[word.clone(), word.clone()]);
        let pairs = IrValue::make_array(&[pair.clone(), pair]).map_err(|e| e.to_string())?;
        let slice = IrValue::make_array(&vec![word; 8]).map_err(|e| e.to_string())?;

        // Slice emits one IR operation and returns 33 value units. Zip's IR
        // types cost six nodes per lane plus four for the result array. Its
        // concrete result costs another 19 units including the pair tuples.
        for (name, required, expected) in [("sliced", 34, slice), ("paired", 35, pairs)] {
            let function = checked.functions.iter().find(|f| f.name == name).unwrap();
            let fold = |mut budget| {
                function
                    .output
                    .fold(
                        &inputs,
                        &mut budget,
                        false,
                        ConstantUse::Bx,
                        ConstantCallees::default(),
                        &BTreeMap::new(),
                    )
                    .map(|result| result.map(|folded| folded.value))
            };
            assert_eq!(
                fold(required - 1),
                Err(ConstantFailure::WorkLimit),
                "{name}"
            );
            assert_eq!(fold(required), Ok(Some(expected)), "{name}");
        }
        Ok(())
    }

    #[test]
    fn deeply_nested_constant_map_stays_within_the_work_budget() -> Result<(), String> {
        let mut expr = "map(A, |x| inc(x))".to_owned();
        for _ in 0..32 {
            expr = format!("if true {{ {expr} }} else {{ A }}");
        }
        let source = format!(
            "fn inc(x:u16)->u16 {{ x + u16:1 }} const A = map(u16:0..u16:1024, |i| i); const C = ({expr})[u32:1023];"
        );
        let checked = check_module(&parse_module(&source)?)?;
        assert_eq!(
            checked.constants()[1].value,
            IrValue::make_ubits(16, 1024).unwrap()
        );
        Ok(())
    }

    #[test]
    fn counted_reset_checks_indices_on_the_selected_iteration_path() -> Result<(), String> {
        let source = |body| {
            format!(
                r#"
block folded(clk, x: u8) -> u8 {{
    let xs = [u8:2, u8:3];
    reg q: u8 = for (i, a) in u32:0..u32:3 {{ {body} }}(u8:0);
    q := x;
    q
}}
"#
            )
        };
        let invalid = parse_module(&source("xs[i]"))?;
        assert!(
            check_module(&invalid)
                .unwrap_err()
                .contains("must be a compile-time constant")
        );
        let valid = check_module(&parse_module(&source(
            "if i < u32:2 { a + xs[i] } else { a }",
        ))?)?;
        let expected = IrValue::make_ubits(8, 5).unwrap();
        assert!(valid.blocks()[0].statements.iter().any(|stmt| matches!(
            &stmt.kind, CheckedStmtKind::Reg { reset: Some(value), .. } if value == &expected
        )));
        Ok(())
    }

    #[test]
    fn counted_match_charges_only_inspected_alternatives() -> Result<(), String> {
        let alternatives = (0..64)
            .map(|n| format!("u16:{n}"))
            .collect::<Vec<_>>()
            .join(" | ");
        for (seed, expected) in [
            (0, Ok(Some(IrValue::make_ubits(16, 0).unwrap()))),
            (65535, Err(ConstantFailure::WorkLimit)),
        ] {
            let source = format!(
                r#"
block folded(clk) -> u16 {{
    for (_, a) in u32:0..u32:4 {{
        match a {{ {alternatives} => u16:0, _ => a }}
    }}(u16:{seed})
}}
"#
            );
            let module = check_module(&parse_module(&source)?)?;
            let mut remaining = 128;
            assert_eq!(
                module.blocks()[0]
                    .output
                    .fold(
                        &BTreeMap::new(),
                        &mut remaining,
                        false,
                        ConstantUse::Bx,
                        ConstantCallees::default(),
                        &BTreeMap::new()
                    )
                    .map(|v| v.map(|fold| fold.value)),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn constant_fill_charges_the_shape_of_each_repeated_element() -> Result<(), String> {
        let source = "fn tile(row: uN[256][1]) -> uN[256][1][4] { uN[256][1][4]:[row, ...] }";
        let module = check_module(&parse_module(source)?)?;
        let row =
            IrValue::make_array(&[IrValue::Bits(IrBits::zero(256))]).map_err(|e| e.to_string())?;
        let names = BTreeMap::from([("row".to_owned(), ConstantBinding::Known(row))]);
        let mut remaining = 4;
        assert_eq!(
            module.functions()[0].output.fold(
                &names,
                &mut remaining,
                false,
                ConstantUse::Bx,
                ConstantCallees::default(),
                &BTreeMap::new(),
            ),
            Err(ConstantFailure::WorkLimit),
        );
        Ok(())
    }

    #[test]
    fn constant_casts_charge_array_work_outside_loops() -> Result<(), String> {
        let source = r#"
fn unpack(x: uN[0]) -> uN[0][64] { x as uN[0][64] }
fn pack(x: uN[256][2]) -> uN[512] { x as uN[512] }
"#;
        let module = check_module(&parse_module(source)?)?;
        for function in module.functions() {
            let input = match function.name.as_str() {
                "unpack" => IrValue::Bits(IrBits::zero(0)),
                "pack" => IrValue::make_array(&[
                    IrValue::Bits(IrBits::all_ones(256)),
                    IrValue::Bits(IrBits::zero(256)),
                ])
                .map_err(|e| e.to_string())?,
                _ => unreachable!("only the two cast functions are declared"),
            };
            let names = BTreeMap::from([("x".to_owned(), ConstantBinding::Known(input))]);
            let mut remaining = 4;
            assert_eq!(
                function.output.fold(
                    &names,
                    &mut remaining,
                    false,
                    ConstantUse::Bx,
                    ConstantCallees::default(),
                    &BTreeMap::new(),
                ),
                Err(ConstantFailure::WorkLimit),
            );
        }
        Ok(())
    }

    #[test]
    fn nested_maps_replay_local_arrays_within_one_constant_work_budget() -> Result<(), String> {
        let source = r#"
block folded(clk, rows: u8[2][2]) -> u8[2][2] {
    map(rows, |row| {
        let cells = row;
        map(cells, |cell| {
            let plus = cell + u8:1;
            plus
        })
    })
}
"#;
        let module = check_module(&parse_module(source)?)?;
        let output = &module.blocks()[0].output;
        let input = IrValue::parse_typed("[[bits[8]:0, bits[8]:1], [bits[8]:255, bits[8]:2]]")
            .map_err(|e| e.to_string())?;
        let expected = IrValue::parse_typed("[[bits[8]:1, bits[8]:2], [bits[8]:0, bits[8]:3]]")
            .map_err(|e| e.to_string())?;
        let names = BTreeMap::from([("rows".to_string(), ConstantBinding::Known(input))]);
        let mut ample = 1024;
        assert_eq!(
            output
                .fold(
                    &names,
                    &mut ample,
                    false,
                    ConstantUse::Bx,
                    ConstantCallees::default(),
                    &BTreeMap::new()
                )
                .map(|v| v.map(|fold| fold.value)),
            Ok(Some(expected))
        );
        let mut limited = 26;
        assert_eq!(
            output.fold(
                &names,
                &mut limited,
                false,
                ConstantUse::Bx,
                ConstantCallees::default(),
                &BTreeMap::new()
            ),
            Err(ConstantFailure::WorkLimit)
        );
        Ok(())
    }

    #[test]
    fn structural_iterations_and_specializations_share_speculative_work() -> Result<(), String> {
        let body = r#"
            let sum = unroll_for! (_, a) in u8:0..u8:TRIPS {
                for (_, b) in u8:0..u8:64 { b + uN[65536]:1 }(a)
            }(uN[65536]:0);
            let two = u32:1 + u32:1;
            reg q: u32 = for (_, b) in u32:0..two { b + u32:1 }(two);
            q := sum as u32;
            q
        "#;
        let source = format!(
            r#"
block ordinary(clk) -> u32 {{ {} }}
block folded<T>(clk, unused: T) -> u32 {{ {} }}
block wrapper(clk, x: u8, y: u16) -> (u32, u32) {{
    let a = folded(x);
    let b = folded(y);
    (a, b)
}}
"#,
            body.replace("TRIPS", "8"),
            body.replace("TRIPS", "4")
        );
        let module = check_module(&parse_module(&source)?)?;
        let mut specialized_runtime = Vec::new();
        for block in module.blocks().iter().filter(|b| b.name != "wrapper") {
            let runtime = block.statements.iter().any(|stmt| {
                matches!(
                    &stmt.kind,
                    CheckedStmtKind::Let {
                        value: TypedExpr {
                            kind: TypedExprKind::For(_),
                            ..
                        },
                        ..
                    }
                )
            });
            if block.name == "ordinary" {
                assert!(runtime);
            } else {
                specialized_runtime.push(runtime);
            }
            assert!(block.statements.iter().any(|stmt| matches!(&stmt.kind,
                CheckedStmtKind::Reg { reset: Some(value), .. } if *value == IrValue::u32(4)
            )));
        }
        // Four wide folds fit in one body allowance. The second distinct
        // specialization must emit remaining iterations as runtime loops.
        assert_eq!(specialized_runtime, [false, true]);
        Ok(())
    }

    #[test]
    fn required_uses_replay_a_small_counted_let_after_speculative_exhaustion() -> Result<(), String>
    {
        let source = r#"
block stage(clk, input: u8) -> (u8, u8) {
    let spent = for (i, a) in uN[1000000]:0..uN[1000000]:128 { a + (i as u8) }(u8:0);
    let small = for (_, a) in u32:0..u32:3 { a + u8:2 }(u8:0);
    let alias = if true { small + u8:1 } else { spent };
    let selected = if false { input } else { alias };
    reg qa: u8 = selected;
    reg qb: u8 = (for (_, a) in u32:0..u32:3 { a + u8:2 }(u8:0)) + u8:1;
    qa := u8:0;
    qb := u8:0;
    (qa, qb)
}
"#;
        let module = check_module(&parse_module(source)?)?;
        let resets: Vec<_> = module.blocks()[0]
            .statements
            .iter()
            .filter_map(|stmt| {
                if let CheckedStmtKind::Reg { reset, .. } = &stmt.kind {
                    reset.clone()
                } else {
                    None
                }
            })
            .collect();
        let seven = IrValue::make_ubits(8, 7).map_err(|e| e.to_string())?;
        assert_eq!(resets, [seven.clone(), seven]);
        Ok(())
    }

    #[test]
    fn counted_constants_read_captures_and_body_lets_only_on_selected_paths() -> Result<(), String>
    {
        let source = r#"
block stage(clk, x: u32) -> u32 {
    let spent = for (i, b) in uN[1000000]:0..uN[1000000]:128 { b + (i as u32) }(u32:0);
    reg q: u32 = for (_, a) in u32:0..u32:2 {
        let runtime = x + u32:1;
        let costly = spent + u32:1;
        let next = a + u32:1;
        if true { for (_, b) in u32:0..u32:1 { b + next }(u32:0) } else { runtime + costly }
    }(u32:0);
    q := x;
    q
}
"#;
        let checked = check_module(&parse_module(source)?)?;
        assert!(
            checked.blocks()[0]
                .statements
                .iter()
                .any(|s| matches!(&s.kind,
                    CheckedStmtKind::Reg { reset: Some(value), .. } if *value == IrValue::u32(2)
                ))
        );
        for (live, expected) in [
            ("runtime", "must be a compile-time constant"),
            ("costly", "constant evaluation exceeds the work limit"),
        ] {
            let source = source
                .replace("if true", "if false")
                .replace("runtime + costly }", &format!("{live} }}"));
            let error = check_module(&parse_module(&source)?).unwrap_err();
            assert!(error.contains(expected), "{live}: {error}");
        }
        Ok(())
    }

    #[test]
    fn required_constant_reports_a_work_limited_let_through_its_alias() -> Result<(), String> {
        let source = r#"
block wrapper(clk) -> u8 {
    let deferred = for (i, acc) in uN[1000000]:0..uN[1000000]:128 { acc + (i as u8) }(u8:0);
    let alias = deferred + u8:1;
    reg q: u8 = alias;
    q := u8:0;
    q
}
"#;
        let error = check_module(&parse_module(source)?).unwrap_err();
        assert!(
            error.contains("constant evaluation exceeds the work limit"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn speculative_counted_folding_charges_wide_indices_and_nominal_captures() -> Result<(), String>
    {
        let module = parse_module(
            r#"
struct Payload { word: uN[65536] }

block wide_index(clk) -> u8 {
    for (i, acc) in uN[1000000]:0..uN[1000000]:128 { acc + (i as u8) }(u8:0)
}

block wide_capture(clk, data: Payload) -> bool {
    for (_, acc) in u32:0..u32:8192 { acc && (data == data) }(true)
}
"#,
        )?;
        let checked = check_module(&module)?;
        let values = BTreeMap::from([(
            "data".to_owned(),
            ConstantBinding::Known(IrValue::Tuple(
                vec![IrValue::Bits(IrBits::zero(65536))].into(),
            )),
        )]);
        for block in checked.blocks() {
            let mut remaining = crate::check::MAX_TYPE_SIZE;
            assert_eq!(
                block.output.fold(
                    &values,
                    &mut remaining,
                    false,
                    ConstantUse::Bx,
                    ConstantCallees::default(),
                    &BTreeMap::new()
                ),
                Err(ConstantFailure::WorkLimit),
                "{}",
                block.name
            );
        }
        Ok(())
    }
}
