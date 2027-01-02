// SPDX-License-Identifier: Apache-2.0

//! BX name resolution, value type checking, and structural driver checks.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::path::Path;
use std::rc::Rc;
use xlsynth_pir::ir::Type as IrType;
use xlsynth_pir::ir_value_utils::{ir_bits_to_usize, zero_ir_value_for_type};
use xlsynth_pir::{IrBits, IrValue};

use crate::ImportOptions;
use crate::ast::{
    BinaryOp, BindingName, Block, BlockStages, BodySpans, CallbackParam, Expr, ExternBlock,
    ExternFn, ForIterable, Function, InvariantDecl, InvariantLemma, LetBinding, LocatedName,
    MatchArm, MatchPattern, Module, NodeLocation, OutputCycles, Param, SourceNode, SourcePosition,
    SourceSpan, StatementOrigin, Stmt, StructArgument, StructDef, StructLiteralArgs, StructSplat,
    Type, UnaryOp, WidthSliceType,
};
use crate::bx_import::{library_item, library_subject};
use crate::constexpr::{
    ConstantBinding, ConstantCallees, ConstantFailure, ConstantFunctions, ConstantUse,
};
use crate::dslx_import::ImportResolver;
use crate::import_structs::{CapturedSources, ImportBackend, TypeCapture};
use crate::infer_literal::{
    CommonTypeHint, ContextOperands, WidthLookup, binding_widths, check_argument_widths,
    check_match_operand_width, check_result_width, common_type_hint, context_operands,
    has_callback_fold_result, has_common_bit_type, has_concrete_leaf_type, minimum_operand_type,
    minimum_type, projected_type_compatible, unify_inferred_members,
};
use crate::parser::{character_or_bool_digits, explicit_width_hint};
use crate::scoped_bindings::ScopedBindings;
mod binding_inference;
mod builtin_arrays;
mod builtin_calls;
mod builtin_types;
pub(crate) use builtin_calls::BUILTIN_PREFIX;
mod callables;
mod counted_for;
mod enums;
mod from_bits;
mod function_assertions;
mod function_specializations;
mod generic_blocks;
mod generic_inputs;
mod imported_parametrics;
mod locals;
mod map;
mod match_patterns;
mod module_bindings;
mod module_constants;
mod observations;
mod scope;
pub(crate) use scope::TuplePatternLayout;
mod source_patterns;
mod struct_parametrics;
mod to_bits;
use struct_parametrics::{BoundStructArgument, StructApplication, StructArguments};
mod test_program;
mod tuple_match;
mod unroll;
mod validity;
mod value_parametrics;

pub use crate::builtin::BuiltinOp;
pub use crate::typed::TypedMatchPattern as ScalarPattern;
use crate::typed::{
    BoundParametricValue, TupleWork, TypedExprKind as K, array_storage_work, bits,
    check_materialization_work, repr_bits, scalar_value_work,
};
pub use crate::typed::{
    CheckedBinding, CheckedBlock, CheckedConstant, CheckedEnum, CheckedFunction, CheckedModule,
    CheckedStmt, CheckedStmtKind, CheckedValidityPath, TypedExpr, TypedExprKind, TypedFor,
    TypedIterable, TypedMap, TypedMatchArm, TypedMatchPattern, ValidityRoot,
};
use binding_inference::BindingContext;
use callables::{BlockCallbackBinding, BlockCallbackFormal, BoundCallback, CalleeBinding};
use counted_for::CarryContext;
use function_specializations::{
    CallbackTarget, FunctionSpecialization, FunctionSpecializations, PendingFunction,
};
use generic_blocks::{Bindings, BlockPortTypes, TypeArgument};
use locals::LocalBinding;
pub(crate) use locals::LocalBindings;
use module_bindings::ModuleBinding;
pub(crate) use module_bindings::is_call_builtin;
use module_constants::{ModuleDimensions, SignatureBinding};
use observations::{AnalysisContext, BindingTypes, CheckObservations};

/// Context for a slice operand. Retain the expression that supplied the
/// type so that even a nested helper invocation is elaborated only once.
struct SliceContext<'e> {
    ty: Type,
    witness: Option<(&'e Expr, TypedExpr)>,
}

/// Render the common DSLX expressions used in a symbolic type annotation.
struct Dimension<'e>(&'e Expr);

impl fmt::Display for Dimension<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Expr::Name(name) => f.write_str(name),
            Expr::Bool(value) => write!(f, "{value}"),
            Expr::Literal { ty: Some(ty), text } => write!(f, "{ty}:{text}"),
            Expr::Literal { ty: None, text } => f.write_str(text),
            Expr::Unary { op, value } => write!(f, "{op}{}", Dimension(value)),
            Expr::Binary { op, left, right } => {
                write!(f, "({} {op} {})", Dimension(left), Dimension(right))
            }
            Expr::Call { name, args, .. } => {
                write!(f, "{name}(")?;
                for (index, arg) in args.iter().enumerate() {
                    if index != 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{}", Dimension(arg))?;
                }
                f.write_str(")")
            }
            expr => write!(f, "{expr:?}"),
        }
    }
}

impl fmt::Display for StructArgument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Type(ty) => ty.fmt(f),
            Self::Value(value) => Dimension(value).fmt(f),
        }
    }
}

/// Display the arguments of a struct in declaration order.
fn display_application(
    f: &mut fmt::Formatter<'_>,
    name: &str,
    args: impl IntoIterator<Item = impl fmt::Display>,
) -> fmt::Result {
    write!(f, "{name}<")?;
    for (i, arg) in args.into_iter().enumerate() {
        if i != 0 {
            f.write_str(", ")?;
        }
        write!(f, "{arg}")?;
    }
    f.write_str(">")
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Bits { signed, width } => {
                let prefix = if *signed { "s" } else { "u" };
                if (1..=64).contains(width) {
                    write!(f, "{prefix}{width}")
                } else {
                    write!(f, "{prefix}N[{width}]")
                }
            }
            Type::Bool => write!(f, "bool"),
            Type::Named(name) | Type::Enum { name, .. } => write!(f, "{name}"),
            Type::Applied { name, args } => display_application(f, name, args),
            Type::ParametricStruct { name, args } => {
                display_application(f, name, args.iter().map(Dimension))
            }
            Type::TypeApplied { name, args } => display_application(f, name, args),
            Type::MixedApplied { name, args } => display_application(f, name, args),
            Type::Array { element, size } => write!(f, "{element}[{size}]"),
            Type::ParametricBits { signed, width } => match &**signed {
                Expr::Bool(false) => write!(f, "uN[{}]", Dimension(width)),
                Expr::Bool(true) => write!(f, "sN[{}]", Dimension(width)),
                signed => write!(f, "xN[{}][{}]", Dimension(signed), Dimension(width)),
            },
            Type::ParametricArray { element, size } => write!(f, "{element}[{}]", Dimension(size)),
            Type::Tuple(items) => {
                write!(f, "(")?;
                for (i, ty) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{ty}")?;
                }
                if items.len() == 1 {
                    write!(f, ",")?;
                }
                write!(f, ")")
            }
        }
    }
}

/// Add a bit-width spelling hint only after nominal name resolution fails.
fn unknown_declaration(kind: &str, name: &str) -> String {
    let error = format!("unknown {kind} '{name}'");
    if kind == "struct"
        && let Some(hint) = explicit_width_hint(name)
    {
        return format!("{error} ({hint})");
    }
    error
}

/// Choose the physical output ports from the source result's outermost type.
///
/// A named struct contributes its fields in declaration order. A tuple
/// contributes `out_0`, `out_1`, and so on, with no ports for the empty tuple.
/// Every other type contributes one `out` port. Nested aggregates stay intact.
/// Use the declarations from the module that owns the result type. An unknown
/// struct name returns an error, and sorting the fields would change the port
/// positions even when their types are identical.
pub fn output_ports(result: &Type, structs: &[StructDef]) -> Result<Vec<Param>, String> {
    match result {
        Type::Named(name) => structs
            .iter()
            .find(|s| s.name == *name)
            .map(|s| s.fields.clone())
            .ok_or_else(|| unknown_declaration("struct", name)),
        Type::Tuple(items) => Ok(items
            .iter()
            .enumerate()
            .map(|(i, ty)| Param {
                location: Default::default(),
                name: format!("out_{i}"),
                ty: ty.clone(),
            })
            .collect()),
        _ => Ok(vec![Param {
            location: Default::default(),
            name: "out".into(),
            ty: result.clone(),
        }]),
    }
}

/// Aggregate constructors share member types with the other operand or branch.
fn has_aggregate_literal(expr: &Expr) -> bool {
    if let Some(seed) = expr.unannotated_loop_seed() {
        return has_aggregate_literal(seed);
    }
    match expr {
        Expr::Scope { result, .. } | Expr::SelectedMatchArm(result) => {
            has_aggregate_literal(result)
        }
        Expr::Array(_)
        | Expr::Range { .. }
        | Expr::UnrollMap(_)
        | Expr::Tuple(_)
        | Expr::ArrayLiteral {
            annotation: None, ..
        } => true,
        Expr::If {
            then_value,
            else_value,
            ..
        } => has_aggregate_literal(then_value) || has_aggregate_literal(else_value),
        Expr::Match { arms, .. } => arms.iter().any(|arm| has_aggregate_literal(&arm.value)),
        _ => false,
    }
}

/// Literal width bindings visible along an expression's result edges.
#[derive(Clone, Copy)]
enum WitnessWidths {
    Enclosing,
    WithoutNames,
    None,
}

/// Where an iteration's result can supply type evidence. Parametric arguments
/// must have their map input prepared, and use ordinary range inference.
enum IterationWitnessContext {
    Sibling,
    ParametricArgument,
}

/// A match subject and its patterns, checked independently of the result
/// group. Each pattern group consumes exactly one checked arm value.
#[derive(Clone)]
struct MatchSelector {
    subject: TypedExpr,
    patterns: Vec<Vec<TypedMatchPattern>>,
}

/// Runtime matches must cover the domain and have an IR default arm. A const
/// match only needs a predicate covering the selected compile-time value.
#[derive(Clone, Copy, Eq, PartialEq)]
enum MatchKind {
    Runtime,
    Const,
}

impl MatchSelector {
    /// Select the first matching arm for a compile-time subject.
    fn selected_arm(&self, value: &IrValue) -> Result<usize, String> {
        for (index, patterns) in self.patterns.iter().enumerate() {
            for pattern in patterns {
                if pattern.matches_value(value, &self.subject.ty)? {
                    return Ok(index);
                }
            }
        }
        Err("no pattern matches the subject value".into())
    }

    fn with_values(self, values: &mut impl Iterator<Item = TypedExpr>) -> TypedExpr {
        let arms: Vec<_> = self
            .patterns
            .into_iter()
            .map(|patterns| TypedMatchArm {
                patterns,
                value: values.next().expect("one checked result per match arm"),
            })
            .collect();
        TypedExpr {
            ty: arms[0].value.ty.clone(),
            kind: K::Match {
                subject: Box::new(self.subject),
                arms,
            },
        }
    }
}

/// Retains each selector while nested branch results are inferred together.
enum BranchSelector {
    Value,
    If(TypedExpr),
    Match(MatchSelector),
}

/// Count branches for a selection that produces a new wire. Lowering can
/// forward a single arm or repeated references to the same existing wire.
fn unrolled_select_inputs<'a>(mut cases: impl Iterator<Item = &'a TypedExpr>) -> usize {
    let Some(first) = cases.next() else { return 0 };
    let first = &first.runtime_result().kind;
    let mut count = 1usize;
    let mut identical = true;
    for case in cases {
        count += 1;
        identical &= match (first, &case.runtime_result().kind) {
            (K::Name(a), K::Name(b)) => a == b,
            (
                K::InstanceOutput {
                    instance: a,
                    port: p,
                },
                K::InstanceOutput {
                    instance: b,
                    port: q,
                },
            ) => a == b && p == q,
            _ => false,
        };
    }
    if identical { 0 } else { count }
}

/// Collect the subject and literal constraints in source order.
fn match_operands<'e>(
    subject: &'e Expr,
    arms: &'e [MatchArm],
    mut is_named_pattern: impl FnMut(&str) -> Result<bool, String>,
) -> Result<Vec<&'e Expr>, String> {
    if arms.is_empty() || arms.iter().any(|arm| arm.patterns.is_empty()) {
        return Err("match requires at least one arm and a pattern for each arm".into());
    }
    source_patterns::validate_match_pattern_size(arms)?;
    let mut operands = vec![subject];
    for (_, pattern) in arms
        .iter()
        .flat_map(|arm| &arm.patterns)
        .flat_map(MatchPattern::nodes)
    {
        if matches!(pattern, MatchPattern::Tuple(_)) {
            continue;
        }
        for literal in pattern.literals() {
            if !matches!(literal, Expr::Bool(_) | Expr::Literal { .. })
                && !matches!(pattern, MatchPattern::Literal(Expr::Name(name)) if is_named_pattern(name)?)
            {
                return Err(
                    "scalar match patterns require a literal, value parametric, module constant, or enum member"
                        .into(),
                );
            }
            operands.push(literal);
        }
    }
    Ok(operands)
}

/// DSLX's bool and u1 are the same unsigned bit type, including in tuples.
fn compatible(a: &Type, b: &Type) -> bool {
    match (a, b) {
        (Type::Tuple(x), Type::Tuple(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| compatible(x, y))
        }
        (Type::Named(x), Type::Named(y)) => x == y,
        (Type::Enum { .. }, Type::Enum { .. }) => a == b,
        (
            Type::Array {
                element: x,
                size: n,
            },
            Type::Array {
                element: y,
                size: m,
            },
        ) => n == m && compatible(x, y),
        _ => bits(a).is_some_and(|t| Some(t) == bits(b)),
    }
}

/// Compute the concatenation result from two independently typed operands.
fn concat_type(left: &Type, right: &Type) -> Result<Type, String> {
    Ok(match (left, right) {
        (
            Type::Array { element, size },
            Type::Array {
                element: other,
                size: tail,
            },
        ) => {
            if !compatible(element, other) {
                return Err(format!(
                    "array concatenation requires matching element types, got {element} and {other}"
                ));
            }
            Type::Array {
                element: element.clone(),
                size: size
                    .checked_add(*tail)
                    .ok_or("concatenation length overflow")?,
            }
        }
        (Type::Array { .. }, _) | (_, Type::Array { .. }) => {
            return Err(format!(
                "array concatenation requires two arrays, got {left} and {right}"
            ));
        }
        _ => {
            let (Some((false, left_width)), Some((false, right_width))) = (bits(left), bits(right))
            else {
                return Err(format!(
                    "bit concatenation requires unsigned operands, got {left} and {right}"
                ));
            };
            Type::Bits {
                signed: false,
                width: left_width
                    .checked_add(right_width)
                    .ok_or("concatenation width overflow")?,
            }
        }
    })
}

/// Data arguments and output wires of a local or linked child.
struct BlockInterface {
    params: Vec<Param>,
    result: Type,
    outputs: Vec<Param>,
    /// Concrete type nodes for wiring one instance of this interface.
    port_type_nodes: usize,
}

/// Names occupied by physical ports and the cost of their checked types.
struct BlockPortLayout {
    names: BTreeSet<String>,
    type_nodes: usize,
}

/// A source block with symbolic data ports and a result in its declaration
/// scope.
struct BlockTemplate<'m> {
    /// Declaration-scope defaults whose types are independent of the call.
    fixed_type_defaults: BTreeMap<&'m str, (Type, TypeShape)>,
    /// Earlier value bindings used to resolve type defaults in declaration
    /// order.
    values_for_type_defaults: BTreeSet<&'m str>,
    block: &'m Block,
    /// Parametrics that need the caller's result type to choose a
    /// specialization.
    result_context: Option<ResultContext>,
    /// Module constants give every specialization the same local port stages.
    stages: BlockStages<u64>,
    ports: BlockPortTypes,
    /// Source nodes visited when specializing a parameter-dependent signature,
    /// including phantom struct arguments. Fixed signatures skip this pass.
    port_binding_work: usize,
    /// Written input type nodes matched against data on every dependent call.
    input_pattern_work: usize,
    /// Fixed annotations resolve at declaration. Dependent ones resolve with
    /// the earlier constexpr values and inferred types at specialization.
    value_types: Vec<Option<Type>>,
    /// Position after the last required value or callback in the explicit
    /// prefix.
    required_arguments: usize,
    callback_params: Vec<BlockCallbackFormal>,
}

/// The concrete interface shared by instances with identical parametric
/// bindings.
struct BlockSpecialization<'m> {
    block: &'m Block,
    name: String,
    interface: BlockInterface,
    bindings: Bindings,
    parametric_values: Rc<[BoundParametricValue]>,
    callbacks: Vec<Rc<BoundCallback<'m>>>,
    path: Vec<&'m str>,
}

/// A concrete block can have a private verification-only interface. A
/// specialization also supplies type, value, and callback bindings.
enum BlockDefinition<'a, 'm> {
    Concrete(&'m Block, &'a BlockInterface),
    Invariant(&'m InvariantDecl, &'a BlockInterface),
    Specialized(&'a BlockSpecialization<'m>),
}

/// Required dimensions and reset constants retain their own counted-loop
/// evaluation allowance when speculative propagation exhausts its allowance.
struct ConstantBudgets {
    speculative: usize,
    required: usize,
}

impl Default for ConstantBudgets {
    fn default() -> Self {
        Self {
            speculative: MAX_TYPE_SIZE,
            required: MAX_TYPE_SIZE,
        }
    }
}

/// Lexical constants and their checked definitions share the active body's
/// budgets. Statements precede every initializer that can depend on them.
struct ConstantContext<'a> {
    enums: &'a BTreeMap<String, CheckedEnum>,
    names: &'a mut BTreeMap<String, ConstantBinding>,
    constexpr_names: &'a BTreeSet<String>,
    /// Modules with value-parametric callees replay selected ordinary inputs
    /// before using a folded let as a parametric actual.
    check_parametric_inputs: bool,
    statements: &'a [CheckedStmt],
    budgets: &'a mut ConstantBudgets,
    /// Module initializers and specialized functions charge intermediate
    /// values outside loops as well as in their bodies.
    charge_values: bool,
    functions: Option<&'a mut ConstantFunctions>,
    imports: &'a mut ImportResolver,
    temporary_bindings: Option<&'a mut TemporaryConstantBindings>,
    deferred_callback_declaration: Option<&'a mut bool>,
}

/// Outer bindings to restore after a constexpr expression temporarily enables
/// helper execution.
struct TemporaryConstantBindings {
    first_local: usize,
    saved: Vec<(String, ConstantBinding)>,
    start: SaveBindingReplays,
}

/// Ordinary replay results remain reusable until an evaluation needs a
/// capability specific to its constexpr consumer.
enum SaveBindingReplays {
    All,
    AfterHelperCall(usize),
    AfterResetOnlyBinding,
}

impl TemporaryConstantBindings {
    fn new(first_local: usize) -> Self {
        Self {
            first_local,
            saved: Vec::new(),
            start: SaveBindingReplays::All,
        }
    }

    /// Restore the bindings visible to ordinary BX expressions.
    fn restore(self, names: &mut BTreeMap<String, ConstantBinding>) {
        for (name, binding) in self.saved.into_iter().rev() {
            names.insert(name, binding);
        }
    }
}

impl ConstantContext<'_> {
    fn cache_replay(&mut self, name: &str, definition: usize, binding: Option<ConstantBinding>) {
        let previous = match binding {
            Some(binding) => self.names.insert(name.to_owned(), binding),
            None => self.names.remove(name),
        };
        if let Some(cache) = &mut self.temporary_bindings
            && definition < cache.first_local
            && let Some(previous) = previous
        {
            let save = match cache.start {
                SaveBindingReplays::All => true,
                SaveBindingReplays::AfterHelperCall(before) => self
                    .functions
                    .as_ref()
                    .is_some_and(|functions| functions.calls > before),
                SaveBindingReplays::AfterResetOnlyBinding => matches!(
                    previous,
                    ConstantBinding::DeferredCall {
                        parametric_inputs: false,
                        ..
                    }
                ),
            };
            if save {
                // Subsequent replays may read the temporarily available value.
                cache.start = SaveBindingReplays::All;
                cache.saved.push((name.to_owned(), previous));
            }
        }
    }
}

/// The concrete source types, compile-time values, and selected functions of a
/// block.
#[derive(Eq, Hash, PartialEq)]
struct BlockKey<'m> {
    name: &'m str,
    types: Vec<TypeArgument>,
    values: Rc<[BoundParametricValue]>,
    callbacks: Vec<CallbackTarget<'m>>,
}

/// Interns specialized block interfaces as calls are checked. Checking queued
/// bodies iteratively also discovers calls inside those bodies.
struct BlockSpecializations<'m> {
    cache: HashMap<BlockKey<'m>, Rc<BlockSpecialization<'m>>>,
    validated_callbacks: HashMap<BlockCallbackBinding<'m>, Rc<BoundCallback<'m>>>,
    pending: VecDeque<Rc<BlockSpecialization<'m>>>,
    reserved: BTreeSet<String>,
    next_id: usize,
    expansion_budget: ExpansionBudget,
    reference_copy_work: Cell<usize>,
    constant_budgets: ConstantBudgets,
}

/// Concrete compile-time arguments selected for a block call.
struct BlockParametricArguments<'m> {
    bindings: Bindings,
    values: Vec<BoundParametricValue>,
    callbacks: Vec<Rc<BoundCallback<'m>>>,
}

impl<'m> BlockSpecializations<'m> {
    fn new(reserved: BTreeSet<String>) -> Self {
        Self {
            cache: HashMap::new(),
            validated_callbacks: HashMap::new(),
            pending: VecDeque::new(),
            reserved,
            next_id: 0,
            expansion_budget: ExpansionBudget::new("generic block specialization"),
            reference_copy_work: Cell::new(0),
            constant_budgets: ConstantBudgets::default(),
        }
    }

    /// Reserve storage for concrete arguments and callback signatures across
    /// block calls.
    fn charge_binding_storage(&mut self, description: &str, work: usize) -> Result<(), String> {
        self.expansion_budget.charge(
            ExpansionCost::Elaboration,
            work,
            format_args!("{description} exceed"),
        )
    }

    /// Scalar type arguments have fixed lookup cost. Aggregates and nominal
    /// names copy additional syntax when the specialization key is built.
    fn charge_type_argument(&mut self, shape: TypeShape) -> Result<(), String> {
        self.charge_binding_storage(
            "block type arguments",
            shape.source_nodes - 1 + shape.name_bytes,
        )
    }

    /// Assign one name and interface per binding tuple. Recursive calls can
    /// otherwise request a different (and growing) payload type at each step.
    fn intern(
        &mut self,
        template: &BlockTemplate<'m>,
        arguments: BlockParametricArguments<'m>,
        path: &[&'m str],
        dimensions: ModuleDimensions<'_, 'm>,
        types: &mut TypeResolver<'_, 'm>,
    ) -> Result<Rc<BlockSpecialization<'m>>, String> {
        let block = template.block;
        let name = block.name.as_str();
        if path.contains(&name) {
            return Err(format!("recursive block dependency involving '{name}'"));
        }
        if path.len() >= MAX_ELABORATION_DEPTH {
            return Err(format!(
                "block dependency depth exceeds {MAX_ELABORATION_DEPTH} levels at '{name}'"
            ));
        }
        let BlockParametricArguments {
            bindings,
            values,
            callbacks,
        } = arguments;
        // Even a cache hit hashes the value and any nominal type name.
        // Single-word scalar values have fixed lookup cost.
        for value in &values {
            let value_work = crate::typed::constant_work(&value.value);
            let work = match &value.ty {
                Type::Named(name) | Type::Enum { name, .. } => {
                    value_work.saturating_add(name.len())
                }
                ty @ (Type::Tuple(_) | Type::Array { .. }) => {
                    value_work.saturating_sub(1).saturating_add(
                        types
                            .structs
                            .type_shape(ty, MAX_ELABORATION_DEPTH)?
                            .name_bytes,
                    )
                }
                _ => value_work.saturating_sub(1),
            };
            self.charge_binding_storage("block value bindings", work)?;
        }
        let parametric_values: Rc<[_]> = values.into();
        let key = BlockKey {
            name,
            types: bindings.arguments(&block.type_params)?,
            values: Rc::clone(&parametric_values),
            callbacks: callbacks.iter().map(|bound| bound.target).collect(),
        };
        if let Some(prior) = self.cache.get(&key) {
            return Ok(Rc::clone(prior));
        }
        // An acyclic template graph can still request exponentially many
        // distinct specializations. Repeated instances of one type share this
        // budget entry.
        if self.cache.len() >= MAX_SPECIALIZATIONS {
            return Err(format!(
                "generic block specialization limit of {MAX_SPECIALIZATIONS} exceeded"
            ));
        }
        let concrete_ports = template.specialize_dependent_ports(
            dimensions,
            types,
            &bindings,
            &parametric_values,
        )?;
        // A new specialization retains one slot for each type and value
        // binding. Charge its interface before cloning the concrete ports.
        let mut formal_nodes = 0;
        self.expansion_budget.charge(
            ExpansionCost::Elaboration,
            key.types.len().saturating_add(parametric_values.len()),
            "block signature exceeds",
        )?;
        let (ports, parameters) = match &concrete_ports {
            Some(ports) => (ports, None),
            None => (&template.ports, Some(&bindings)),
        };
        for ty in ports.params.iter().map(|p| &p.ty).chain([&ports.result]) {
            let shape = types
                .structs
                .formal_shape(ty, MAX_ELABORATION_DEPTH, parameters)?;
            formal_nodes += shape.ir_nodes;
            self.expansion_budget.charge(
                ExpansionCost::Elaboration,
                shape.ir_nodes,
                "block signature exceeds",
            )?;
        }
        let BlockPortTypes { params, result } = if let Some(ports) = concrete_ports {
            ports
        } else {
            let params: Vec<Param> = template
                .ports
                .params
                .iter()
                .map(|p| {
                    Ok(Param {
                        location: p.location.clone(),
                        name: p.name.clone(),
                        ty: types.materialize_type_applications(
                            bindings.concrete_type(&p.ty)?,
                            Some(&bindings),
                            dimensions,
                            MAX_ELABORATION_DEPTH,
                        )?,
                    })
                })
                .collect::<Result<_, String>>()?;
            let result = types.materialize_type_applications(
                bindings.concrete_type(&template.ports.result)?,
                Some(&bindings),
                dimensions,
                MAX_ELABORATION_DEPTH,
            )?;
            BlockPortTypes { params, result }
        };
        let interface = BlockInterface::new(
            block.clock.as_deref(),
            block.reset.as_deref(),
            params,
            result,
            types.structs,
            None,
        )?;
        self.expansion_budget.charge(
            ExpansionCost::Elaboration,
            interface.port_type_nodes.saturating_sub(formal_nodes),
            "block signature exceeds",
        )?;
        let symbol = loop {
            let candidate = format!("{name}__{}", self.next_id);
            self.next_id += 1;
            if self.reserved.insert(candidate.clone()) {
                break candidate;
            }
        };
        let mut path = path.to_vec();
        path.push(name);
        let spec = Rc::new(BlockSpecialization {
            block,
            name: symbol,
            interface,
            bindings,
            parametric_values,
            callbacks,
            path,
        });
        self.cache.insert(key, Rc::clone(&spec));
        self.pending.push_back(Rc::clone(&spec));
        Ok(spec)
    }
}

/// Resolved signature used to check both local and externally linked calls.
struct FunctionInterface {
    /// Original declaration for method calls, including imported methods.
    location: NodeLocation,
    params: Vec<Param>,
    result: Type,
    callback_params: Vec<CallbackFormal>,
    local: bool,
    public: bool,
}

/// A resolved callback signature and the cost of validating a new actual
/// against it. The declaration order determines the cache's formal index.
struct CallbackFormal {
    signature: CallbackParam,
    binding_work: usize,
}

/// Nodes visited when comparing or cloning a checked BX source type.
/// A nominal reference is a single name and an array carries one element type.
pub(crate) fn source_type_nodes(ty: &Type) -> usize {
    match ty {
        Type::Tuple(fields) => 1 + fields.iter().map(source_type_nodes).sum::<usize>(),
        Type::Array { element, .. } | Type::ParametricArray { element, .. } => {
            1 + source_type_nodes(element)
        }
        Type::ParametricBits { .. } => 1,
        Type::Applied { args, .. } => 1 + args.len(),
        Type::ParametricStruct { args, .. } => 1 + args.len(),
        Type::TypeApplied { args, .. } => 1 + args.iter().map(source_type_nodes).sum::<usize>(),
        Type::MixedApplied { args, .. } => {
            1 + args
                .iter()
                .map(|a| a.as_type().map_or(1, source_type_nodes))
                .sum::<usize>()
        }
        Type::Named(_) | Type::Enum { .. } | Type::Bool | Type::Bits { .. } => 1,
    }
}

/// Storage copied when cloning a literal: wide bits own their limbs, and an
/// array owns its IR element type. Tuple and array element values are shared.
pub(crate) fn literal_copy_work(value: &IrValue) -> usize {
    match value {
        IrValue::Bits(bits) => bits_copy_work(bits),
        IrValue::Array(array) => crate::typed::ir_type_nodes(array.element_type()) - 1,
        _ => 0,
    }
}

/// A cloned scalar only allocates when its bits exceed one inline limb.
fn bits_copy_work(bits: &IrBits) -> usize {
    let width = bits.get_bit_count();
    if width > 64 { width.div_ceil(64) } else { 0 }
}

/// Source declaration indices for lookup during checking.
#[derive(Default)]
struct Declarations<'a> {
    body_spans: Option<&'a BTreeMap<String, BodySpans>>,
    observations: RefCell<CheckObservations<'a>>,
    /// Pure tests observe IR contracts in discarded tuple fields and array
    /// iterables erased during unrolling.
    evaluate_pure_test_discards: bool,
    has_test_discards: Cell<bool>,
    /// Only modules with lexical checks in ordinary functions can introduce
    /// assertions through a named call, including an unspecialized template.
    has_asserting_helpers: bool,
    /// A declaration, assertion or range bound may need the constexpr
    /// operands of any visible pure helper.
    needs_constexpr_operands: bool,
    /// A compile-time declaration, register reset, or unrolled iterable
    /// instantiated a callee whose body may have no hardware users.
    constexpr_instantiated_callee: Cell<bool>,
    /// One binding per declared name, shared by all bodies and specializations.
    bindings: ScopedBindings<ModuleBinding>,
    zero_uses: Option<&'a BTreeMap<String, String>>,
    positions: BTreeMap<&'a str, usize>,
    /// Method targets become known after lexical declaration-order checking.
    /// None denotes the root module.
    ordered_modules: BTreeSet<Option<&'a str>>,
    /// Canonical types evaluated in each alias's declaration scope.
    type_aliases: BTreeMap<&'a str, CheckedTypeAlias>,
    /// Aggregate type nodes copied when substituting transparent aliases.
    alias_copy_work: Cell<usize>,
    constants: BTreeMap<&'a str, CheckedConstant>,
    functions: BTreeMap<&'a str, FunctionInterface>,
    function_templates: BTreeMap<&'a str, &'a Function>,
    /// Functions with type defaults and the earlier value bindings needed to
    /// resolve them.
    function_type_defaults: BTreeMap<&'a str, value_parametrics::FunctionTypeDefaults<'a>>,
    /// Factories whose arguments alone cannot determine a specialization.
    result_context: BTreeMap<&'a str, Vec<usize>>,
    /// Fast path for modules without value- or type-parametric functions.
    has_value_templates: bool,
    has_block_value_parametrics: bool,
    blocks: BTreeMap<&'a str, BlockInterface>,
    templates: BTreeMap<&'a str, BlockTemplate<'a>>,
}

/// Which calls to a function need a sibling or enclosing result type.
enum ResultContext {
    TypeParameter,
    /// Supplying this many explicit arguments binds every result-only value.
    ExplicitValues(usize),
}

/// A transparent alias and the cost of copying its expanded type at a use site.
struct CheckedTypeAlias {
    ty: Type,
    copy_work: usize,
}

impl Declarations<'_> {
    /// An explicit argument can supply a formal that otherwise needs a result
    /// constraint. Positions count types, values and callbacks together.
    fn function_needs_result(
        &self,
        name: &str,
        actuals: &[Expr],
        is_type: impl FnMut(&Expr) -> bool,
    ) -> bool {
        let Some(required) = self.result_context.get(name) else {
            return false;
        };
        if actuals.is_empty() {
            return true;
        }
        let kinds = actuals.iter().map(is_type).collect::<Vec<_>>();
        let formals = self.function_templates[name]
            .all_parametric_bindings()
            .map(|formal| formal.kind());
        let mut required = required.iter().copied().peekable();
        crate::ast::align_call_parametrics(formals, &kinds)
            .enumerate()
            .any(|(i, (_, pos))| required.next_if_eq(&i).is_some() && pos.is_none())
    }

    /// Resolve the spelling shared by a source module's zero intrinsic and
    /// functions.
    fn zero_binding(&self, owner: &str) -> String {
        self.zero_uses
            .and_then(|uses| uses.get(owner))
            .cloned()
            .unwrap_or_else(|| crate::bx_import::zero_binding(owner))
    }

    /// Qualified imports are visible from their use binding; qualified
    /// externs are introduced by their full source name.
    fn visible(&self, name: &str, at: Option<usize>) -> bool {
        let root = name.split_once("::").map_or(name, |(root, _)| root);
        let position = self
            .positions
            .get(name)
            .or_else(|| self.positions.get(root));
        at.zip(position).is_none_or(|(at, &p)| p <= at)
    }

    fn check_type_name_visibility(&self, name: &str, at: Option<usize>) -> Result<(), String> {
        if self.visible(name, at) {
            Ok(())
        } else {
            Err(format!("type '{name}' is declared later in the module"))
        }
    }

    fn check_type_visibility(
        &self,
        ty: &Type,
        at: Option<usize>,
        is_bound: impl Fn(&str) -> bool,
    ) -> Result<(), String> {
        if at.is_none() {
            return Ok(());
        }
        let mut pending = vec![ty];
        while let Some(ty) = pending.pop() {
            match ty {
                Type::Named(name) if is_bound(name) => {
                    // The enclosing scope already resolved this name.
                }
                Type::Named(name)
                | Type::Applied { name, .. }
                | Type::ParametricStruct { name, .. } => {
                    self.check_type_name_visibility(name, at)?
                }
                Type::MixedApplied { name, args } => {
                    self.check_type_name_visibility(name, at)?;
                    pending.extend(args.iter().rev().filter_map(StructArgument::as_type));
                }
                Type::TypeApplied { name, args } => {
                    self.check_type_name_visibility(name, at)?;
                    pending.extend(args.iter().rev());
                }
                Type::Tuple(fields) => pending.extend(fields.iter().rev()),
                Type::Array { element, .. } | Type::ParametricArray { element, .. } => {
                    pending.push(element)
                }
                Type::Bool
                | Type::Bits { .. }
                | Type::ParametricBits { .. }
                | Type::Enum { .. } => { /* Resolved types have no declaration to look up. */ }
            }
        }
        Ok(())
    }
}

/// Checked nominal BX and DSLX types, with cached sizes for struct layouts.
#[derive(Clone, Default)]
struct StructTable<'m> {
    enums: BTreeMap<String, CheckedEnum>,
    imported_enum_count: usize,
    definitions: Vec<StructDef>,
    indices: BTreeMap<String, (usize, TypeShape)>,
    imported_count: usize,
    /// Ordinary BX declarations, including records whose layout is still
    /// pending.
    declared_records: BTreeMap<&'m str, &'m StructDef>,
    templates: BTreeMap<&'m str, &'m StructDef>,
    instances: BTreeMap<String, struct_parametrics::StructInstance<'m>>,
    /// Explicit prefixes whose trailing defaults have already been evaluated.
    default_instances: BTreeMap<String, usize>,
    instance_layout_nodes: usize,
    active_templates: BTreeSet<&'m str>,
}

/// Look up a DSLX module member in the source scope. Block-local values
/// shadow the module qualifier or the directly bound member.
fn lookup_use(
    name: &str,
    resolver: &ImportResolver,
    is_local: impl FnOnce(&str) -> bool,
) -> Result<Option<(String, String)>, String> {
    let member = resolver.lookup(name)?;
    let binding = name.split_once("::").map_or(name, |(head, _)| head);
    if member.is_some() && is_local(binding) {
        return Err(format!("'{binding}' names a local value here"));
    }
    Ok(member)
}

/// Copy a source type into the checked module, resolving qualified names as
/// we go.
///
/// Bound the walk before cloning recursive types from AST callers. When
/// capture is enabled, save imported type annotations under their written
/// names before returning the resolved BX type.
fn resolve_type<'m>(
    ty: &Type,
    is_local: &dyn Fn(&str) -> bool,
    bindings: Option<&Bindings>,
    dimensions: ModuleDimensions<'_, 'm>,
    types: &mut TypeResolver<'_, 'm>,
    remaining: usize,
) -> Result<Type, String> {
    match ty {
        Type::TypeApplied { name, args } => {
            if is_local(name) {
                return Err(format!("'{name}' names a local value here"));
            }
            if let Some(bindings) = bindings {
                bindings.reject_value(name)?;
            }
            let template = types
                .structs
                .template(name)
                .ok_or_else(|| format!("unknown type-parametric struct '{name}'"))?;
            dimensions
                .decls
                .check_type_name_visibility(name, dimensions.position)?;
            struct_parametrics::check_type_arity(template, args.len())?;
            let budget = child_type_budget(remaining)?;
            let args = args
                .iter()
                .map(|arg| resolve_type(arg, is_local, bindings, dimensions, types, budget))
                .collect::<Result<Vec<_>, _>>()?;
            types.resolve_struct_type_application(name, args, bindings, dimensions, remaining)
        }
        Type::ParametricStruct { .. } | Type::MixedApplied { .. } => {
            resolve_struct_application(ty, is_local, bindings, dimensions, types, remaining)
        }
        Type::Named(name) | Type::Applied { name, .. } => {
            if name == "Self"
                && matches!(ty, Type::Named(_))
                && let Some(record) = dimensions.method_receiver
            {
                return Ok(Type::Named(record.to_owned()));
            }
            if is_local(name) {
                return Err(format!("'{name}' names a local value here"));
            }
            if let Some(bindings) = bindings {
                if matches!(ty, Type::Named(_)) && bindings.declares(name) {
                    // Keep type parameters symbolic until the dimensions have
                    // been resolved and the substituted layout has been
                    // bounded.
                    return Ok(ty.clone());
                }
                bindings.reject_value(name)?;
            }
            if let Some(alias) = dimensions.decls.type_aliases.get(name.as_str()) {
                if !matches!(ty, Type::Named(_)) {
                    return Err(format!("type alias '{name}' takes no arguments"));
                }
                // A short chain of tuple aliases can describe exponentially
                // many source nodes. Budget the expansion before cloning it.
                let work = dimensions
                    .decls
                    .alias_copy_work
                    .get()
                    .saturating_add(alias.copy_work);
                if work > MAX_TYPE_SIZE {
                    return Err(format!(
                        "type alias '{name}' exceeds the type expansion limit of {MAX_TYPE_SIZE}"
                    ));
                }
                dimensions.decls.alias_copy_work.set(work);
                return Ok(alias.ty.clone());
            }
            if let Some((subject, member)) = lookup_use(name, types.resolver, is_local)? {
                let values = if let Type::Applied { args, .. } = ty {
                    Some(types.struct_scope(dimensions).imported_struct_prefix(
                        &subject,
                        &member,
                        StructLiteralArgs::Integers(args),
                    )?)
                } else {
                    None
                };
                types
                    .resolver
                    .resolve_written_type(ty, &subject, &member, values.as_deref())
            } else if let Some((qualifier, _)) = name.split_once("::") {
                Err(format!("unknown use binding '{qualifier}' in '{name}'"))
            } else if let Some(template) = types.structs.template(name) {
                dimensions
                    .decls
                    .check_type_name_visibility(name, dimensions.position)?;
                let args = match ty {
                    Type::Applied { args, .. } => args.as_slice(),
                    _ => &[],
                };
                let mut checker = types.struct_scope(dimensions);
                let args = checker.struct_prefix(name, StructLiteralArgs::Integers(args))?;
                checker.specialize_struct(
                    template,
                    StructArguments {
                        explicit: &args,
                        ..Default::default()
                    },
                    remaining,
                )
            } else if matches!(ty, Type::Applied { .. }) {
                Err(format!(
                    "'{name}' requires an imported DSLX struct template"
                ))
            } else {
                Ok(types
                    .structs
                    .enums
                    .get(name)
                    .map_or_else(|| ty.clone(), CheckedEnum::ty))
            }
        }
        Type::Array { element, size } => Ok(Type::array(
            resolve_type(
                element,
                is_local,
                bindings,
                dimensions,
                types,
                child_type_budget(remaining)?,
            )?,
            *size,
        )),
        Type::Tuple(items) => {
            let child_budget = child_type_budget(remaining)?;
            items
                .iter()
                .map(|item| resolve_type(item, is_local, bindings, dimensions, types, child_budget))
                .collect::<Result<_, _>>()
                .map(Type::Tuple)
        }
        Type::Enum {
            name,
            signed,
            width,
        } => {
            let definition = types.structs.enums.get(name).or_else(|| {
                types
                    .resolver
                    .enum_definitions()
                    .iter()
                    .find(|def| def.name == *name)
            });
            if definition.is_some_and(|def| def.signed == *signed && def.width == *width) {
                Ok(ty.clone())
            } else {
                Err(format!(
                    "enum '{name}' has no matching declaration for its representation"
                ))
            }
        }
        Type::ParametricBits { signed, width } => {
            let fixed_sign = if dimensions.defer_bit_or_array_operand(signed, is_local, types)? {
                None
            } else {
                Some(dimensions.signed(signed, is_local, bindings, types)?)
            };
            let fixed_width =
                dimensions.resolve_or_defer_size(width, "bit width", is_local, bindings, types)?;
            if let (Some(signed), Some(width)) = (fixed_sign, fixed_width) {
                Ok(Type::Bits { signed, width })
            } else {
                Ok(Type::ParametricBits {
                    signed: fixed_sign.map_or_else(|| signed.clone(), |s| Box::new(Expr::Bool(s))),
                    width: fixed_width.map_or_else(
                        || width.clone(),
                        |width| {
                            Box::new(Expr::Literal {
                                ty: None,
                                text: width.to_string(),
                            })
                        },
                    ),
                })
            }
        }
        Type::ParametricArray { element, size } => {
            let element = resolve_type(
                element,
                is_local,
                bindings,
                dimensions,
                types,
                child_type_budget(remaining)?,
            )?;
            if let Some(size) =
                dimensions.resolve_or_defer_size(size, "array length", is_local, bindings, types)?
            {
                Ok(Type::array(element, size))
            } else {
                Ok(Type::ParametricArray {
                    element: Box::new(element),
                    size: size.clone(),
                })
            }
        }
        Type::Bits { .. } | Type::Bool => Ok(ty.clone()),
    }
}

/// Resolve a value or mixed struct application. Keep dependent operands in a
/// block signature until specialization can construct the concrete instance.
fn resolve_struct_application<'m>(
    ty: &Type,
    is_local: &dyn Fn(&str) -> bool,
    bindings: Option<&Bindings>,
    dimensions: ModuleDimensions<'_, 'm>,
    types: &mut TypeResolver<'_, 'm>,
    remaining: usize,
) -> Result<Type, String> {
    let (name, args) = ty.struct_application().expect("struct application");
    let dependent = dimensions.has_dependent_port_operand(ty);
    if matches!(args, StructLiteralArgs::Expressions(_)) && !dependent {
        let mut checker = types.annotation_scope(dimensions, is_local, bindings);
        let bound = checker.struct_prefix(name, args)?;
        return checker.struct_applied_type(name, &bound, remaining, Some(ty));
    }
    if is_local(name) {
        return Err(format!("'{name}' names a local value here"));
    }
    dimensions
        .decls
        .check_type_name_visibility(name, dimensions.position)?;
    if let Some(bindings) = bindings {
        bindings.reject_value(name)?;
        if bindings.has_unbound_variable(ty) || dependent {
            let Some(template) = types.structs.template(name) else {
                let (subject, member) = lookup_use(name, types.resolver, is_local)?
                    .ok_or_else(|| format!("unknown parametric struct '{name}'"))?;
                let mut checker = types.annotation_scope(dimensions, is_local, Some(bindings));
                checker.check_deferred_imported_struct(&subject, &member, args, dimensions)?;
                return Ok(ty.clone());
            };
            struct_parametrics::check_arity(template, args.len())?;
            if template.parametric_bindings().skip(args.len()).any(|formal|
                !matches!(formal, crate::ast::StructParametricRef::Value(p) if p.default.is_some())
            ) {
                return Err(format!("missing required argument in type '{ty}'"));
            }
            let depth = child_type_budget(remaining)?;
            let resolved = if let Type::MixedApplied { args, .. } = ty {
                Type::MixedApplied {
                    name: name.to_owned(),
                    args: args
                        .iter()
                        .map(|arg| match arg {
                            StructArgument::Type(ty) => {
                                resolve_type(ty, is_local, Some(bindings), dimensions, types, depth)
                                    .map(StructArgument::Type)
                            }
                            StructArgument::Value(_) => Ok(arg.clone()),
                        })
                        .collect::<Result<_, String>>()?,
                }
            } else {
                ty.clone()
            };
            types.structs.update_imports(types.resolver)?;
            let mut checker = types.annotation_scope(dimensions, is_local, Some(bindings));
            checker.check_deferred_struct_arguments(
                template,
                args,
                resolved.struct_application().expect("struct application").1,
                bindings,
                dimensions,
            )?;
            return Ok(resolved);
        }
    }
    let mut checker = types.annotation_scope(dimensions, is_local, bindings);
    let args = checker.struct_prefix_at(name, args, remaining, None)?;
    checker.struct_applied_type(name, &args, remaining, Some(ty))
}

/// Shared module state used to resolve types and evaluate struct arguments.
struct TypeResolver<'a, 'm> {
    resolver: &'a mut ImportResolver,
    structs: &'a mut StructTable<'m>,
    functions: Option<&'a mut FunctionSpecializations<'m>>,
}

impl<'m> TypeResolver<'_, 'm> {
    /// Keep a struct application symbolic until its type arguments are bound,
    /// then substitute the caller's bindings and resolve the struct's fields.
    fn resolve_struct_type_application(
        &mut self,
        name: &str,
        args: Vec<Type>,
        bindings: Option<&Bindings>,
        dimensions: ModuleDimensions<'_, 'm>,
        remaining: usize,
    ) -> Result<Type, String> {
        let application = Type::TypeApplied {
            name: name.to_owned(),
            args,
        };
        let ty = match bindings {
            Some(bindings)
                if bindings.has_unbound_variable(&application)
                    || dimensions.has_dependent_port_operand(&application) =>
            {
                return Ok(application);
            }
            Some(bindings) => bindings.concrete_type(&application)?,
            None => application,
        };
        self.materialize_type_applications(ty, bindings, dimensions, remaining)
    }

    /// Resolve struct applications whose arguments have already been resolved
    /// and substituted. Their fields are evaluated in the declaration scope.
    fn materialize_type_applications(
        &mut self,
        ty: Type,
        bindings: Option<&Bindings>,
        dimensions: ModuleDimensions<'_, 'm>,
        remaining: usize,
    ) -> Result<Type, String> {
        match ty {
            Type::TypeApplied { name, args } => {
                let template = self
                    .structs
                    .template(&name)
                    .ok_or_else(|| format!("unknown type-parametric struct '{name}'"))?;
                let budget = child_type_budget(remaining)?;
                let args = args
                    .into_iter()
                    .map(|arg| {
                        self.materialize_type_applications(arg, bindings, dimensions, budget)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.structs.update_imports(self.resolver)?;
                self.struct_scope(dimensions).specialize_struct(
                    template,
                    StructArguments {
                        explicit: &args
                            .into_iter()
                            .map(BoundStructArgument::Type)
                            .collect::<Vec<_>>(),
                        ..Default::default()
                    },
                    remaining,
                )
            }
            Type::MixedApplied { name, args } => {
                let budget = child_type_budget(remaining)?;
                let args = args
                    .into_iter()
                    .map(|arg| match arg {
                        StructArgument::Type(ty) => self
                            .materialize_type_applications(ty, bindings, dimensions, budget)
                            .map(StructArgument::Type),
                        StructArgument::Value(_) => Ok(arg),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.structs.update_imports(self.resolver)?;
                let mut checker = self.struct_scope(dimensions);
                // Values may use a type formal in a cast or an annotated
                // literal. Type arguments already carry the concrete caller
                // identity.
                checker.function_type_bindings = bindings.cloned();
                let args = checker.struct_prefix_with_types(
                    &name,
                    StructLiteralArgs::Mixed(&args),
                    |_, ty| Ok(ty.clone()),
                )?;
                checker.struct_applied_type(&name, &args, remaining, None)
            }
            Type::Tuple(fields) => {
                let budget = child_type_budget(remaining)?;
                fields
                    .into_iter()
                    .map(|field| {
                        self.materialize_type_applications(field, bindings, dimensions, budget)
                    })
                    .collect::<Result<_, _>>()
                    .map(Type::Tuple)
            }
            Type::Array { element, size } => Ok(Type::array(
                self.materialize_type_applications(
                    *element,
                    bindings,
                    dimensions,
                    child_type_budget(remaining)?,
                )?,
                size,
            )),
            _ => Ok(ty),
        }
    }

    /// Use the module registry so a type argument can specialize a generic
    /// helper.
    fn struct_scope<'a>(&'a mut self, dimensions: ModuleDimensions<'a, 'm>) -> BodyChecker<'a, 'm> {
        BodyChecker::struct_type_scope(
            dimensions,
            self.resolver,
            self.structs,
            self.functions.as_deref_mut(),
        )
    }

    /// Check expressions inside a type with the lexical names and type
    /// bindings that are visible at the annotation.
    fn annotation_scope<'a>(
        &'a mut self,
        dimensions: ModuleDimensions<'a, 'm>,
        is_local: &'a dyn Fn(&str) -> bool,
        bindings: Option<&Bindings>,
    ) -> BodyChecker<'a, 'm> {
        let mut checker = self.struct_scope(dimensions);
        checker.enclosing_type_locals = Some(is_local);
        checker.function_type_bindings = bindings.cloned();
        checker
    }
}

/// Resolve struct fields in the enclosing module scope.
fn resolve_fields<'m>(
    params: &[Param],
    dimensions: ModuleDimensions<'_, 'm>,
    types: &mut TypeResolver<'_, 'm>,
) -> Result<Vec<Param>, String> {
    params
        .iter()
        .map(|p| {
            Ok(Param {
                location: p.location.clone(),
                name: p.name.clone(),
                ty: resolve_type(
                    &p.ty,
                    &|_| false,
                    None,
                    dimensions,
                    types,
                    MAX_ELABORATION_DEPTH,
                )?,
            })
        })
        .collect()
}

/// Resolve a signature in declaration order. Each parameter shadows outer
/// names in its annotation. Later annotations can use its resolved type.
fn resolve_signature<'a, 'm>(
    params: &'a [Param],
    result: &Type,
    timing_ports: impl IntoIterator<Item = &'a String>,
    mut scope: BTreeMap<&'a str, SignatureBinding>,
    bindings: Option<&Bindings>,
    dimensions: ModuleDimensions<'_, 'm>,
    types: &mut TypeResolver<'_, 'm>,
) -> Result<(Vec<Param>, Type), String> {
    scope.extend(
        timing_ports
            .into_iter()
            .map(|name| (name.as_str(), SignatureBinding::Timing)),
    );
    let mut resolved = Vec::with_capacity(params.len());
    for p in params {
        // The owning function or block diagnoses duplicate declarations
        // with its own source context after resolving the signature.
        if let Some(name) = p.binding_name() {
            scope.insert(name, SignatureBinding::Data(resolved.len()));
        }
        let ty = resolve_type(
            &p.ty,
            &|name| scope.contains_key(name),
            bindings,
            dimensions.with_signature(&resolved, &scope),
            types,
            MAX_ELABORATION_DEPTH,
        )?;
        resolved.push(Param {
            location: p.location.clone(),
            name: p.name.clone(),
            ty,
        });
    }
    let result = resolve_type(
        result,
        &|name| scope.contains_key(name),
        bindings,
        dimensions.with_signature(&resolved, &scope),
        types,
        MAX_ELABORATION_DEPTH,
    )?;
    Ok((resolved, result))
}

/// Check dimensions and IR layout size for a type with no named declarations.
pub(crate) fn validate_structural_type(ty: &Type) -> Result<(), String> {
    StructTable::default().validate_type(ty)
}

/// Validated shapes of the DSLX layouts reflected so far, in dependency order.
#[derive(Default)]
pub(crate) struct ImportedValueShapes {
    named: BTreeMap<String, TypeShape>,
}

impl ImportedValueShapes {
    /// Validate the compact layout used to represent an imported constexpr.
    pub(crate) fn validate(&mut self, ty: &Type, definitions: &[StructDef]) -> Result<(), String> {
        for def in &definitions[self.named.len()..] {
            let shape = TypeShape::aggregate(
                def.fields.iter().map(|field| &field.ty),
                MAX_ELABORATION_DEPTH,
                &|name| self.shape(name),
            )?;
            self.named.insert(def.name.clone(), shape);
        }
        TypeShape::for_type(ty, MAX_ELABORATION_DEPTH, &|name| self.shape(name)).map(|_| ())
    }

    fn shape(&self, name: &str) -> Result<TypeShape, String> {
        self.named
            .get(name)
            .map(|shape| TypeShape {
                source_nodes: 1,
                name_bytes: name.len(),
                ..*shape
            })
            .ok_or_else(|| unknown_declaration("struct", name))
    }
}

/// Caller-built ASTs can bypass the parser, including on qualified extern
/// names (`chip::f`) and methods (`S.f`).
fn require_name(name: &str) -> Result<(), String> {
    if name.split([':', '.']).any(|part| part == "_") {
        return Err("'_' cannot be used as a name".into());
    }
    Ok(())
}

fn declare(names: &mut BTreeSet<String>, name: &str) -> Result<(), String> {
    require_name(name)?;
    if names.insert(name.to_owned()) {
        Ok(())
    } else {
        Err(format!("duplicate name '{name}'"))
    }
}

/// Record a single driver in the scope that declared the wire.
fn record_wire_driver(wires: &mut BTreeMap<String, bool>, name: &str) -> Result<(), String> {
    let driven = wires
        .get_mut(name)
        .ok_or_else(|| format!("'{name}' is not a declared wire"))?;
    if std::mem::replace(driven, true) {
        return Err(format!("multiple drivers for wire '{name}'"));
    }
    Ok(())
}

/// DSLX installs these builtin bindings before parsing any module constants.
/// Keep the spellings in sync with GetParametricBuiltins in the pinned
/// frontend. Sized type keywords are already excluded by the lexer.
pub(crate) fn is_dslx_builtin_value(name: &str) -> bool {
    is_call_builtin(name)
        || crate::import_structs::is_token_builtin(name)
        || matches!(
            name,
            "all_ones!"
                | "emit_fmt!"
                | "emit_cells!"
                | "map"
                | "decode"
                | "bit_count"
                | "element_count"
                | "widening_cast"
                | "checked_cast"
                | "range"
                | "send"
                | "send_if"
                | "recv"
                | "recv_if"
                | "recv_non_blocking"
                | "recv_if_non_blocking"
                | "join"
                | "read"
                | "write"
        )
}

/// Collect unresolved local names that can refer to type parameters.
fn type_parameter_references<'a>(ty: &'a Type, result: &mut Vec<&'a str>) {
    type_dependencies(
        ty,
        |ty, name| {
            if matches!(ty, Type::Named(_)) {
                result.push(name);
            }
        },
        |_| {},
    );
}

/// Bare names in dimensions and nominal value arguments can be inferred from a
/// concrete signature. A computed expression gets checked after binding.
fn direct_value_witnesses<'a>(types: impl Iterator<Item = &'a Type>) -> BTreeSet<&'a str> {
    let mut names = BTreeSet::new();
    for ty in types {
        type_dependencies(
            ty,
            |_, _| {},
            |expr| {
                if let Expr::Name(name) = expr {
                    names.insert(name.as_str());
                }
            },
        );
    }
    names
}

/// A symbolic mixed application retains constexpr arguments until its type
/// arguments bind.
fn has_mixed_application(ty: &Type) -> bool {
    let mut mixed = false;
    type_dependencies(
        ty,
        |ty, _| mixed |= matches!(ty, Type::MixedApplied { .. }),
        |_| {},
    );
    mixed
}

/// Walk nominal dependencies and the expressions supplying dimensions without
/// recursively copying potentially nested source types.
fn type_dependencies<'a>(
    ty: &'a Type,
    mut nominal: impl FnMut(&'a Type, &'a str),
    mut dimension: impl FnMut(&'a Expr),
) {
    let mut pending = vec![ty];
    while let Some(ty) = pending.pop() {
        match ty {
            Type::Named(name)
            | Type::Enum { name, .. }
            | Type::Applied { name, .. }
            | Type::ParametricStruct { name, .. } => {
                nominal(ty, name);
                if let Type::ParametricStruct { args, .. } = ty {
                    for arg in args {
                        dimension(arg);
                    }
                }
            }
            Type::MixedApplied { name, args } => {
                nominal(ty, name);
                for arg in args.iter().rev() {
                    match arg {
                        StructArgument::Type(arg) => pending.push(arg),
                        StructArgument::Value(arg) => dimension(arg),
                    }
                }
            }
            Type::TypeApplied { name, args } => {
                nominal(ty, name);
                pending.extend(args.iter().rev());
            }
            Type::Array { element, .. } => pending.push(element),
            Type::ParametricArray { element, size } => {
                dimension(size);
                pending.push(element);
            }
            Type::ParametricBits { signed, width } => {
                dimension(signed);
                dimension(width);
            }
            Type::Tuple(fields) => pending.extend(fields.iter().rev()),
            Type::Bool | Type::Bits { .. } => { /* Primitives have no local dependencies. */ }
        }
    }
}

/// Bound work when BX expands IR types, values, or specialized bodies.
pub(crate) const MAX_TYPE_SIZE: usize = 1 << 20;

/// DSLX limits the width of an individual bits-like scalar when concretizing
/// it.
pub(crate) const MAX_BIT_WIDTH: usize = 1_000_000;

/// Apply DSLX's array-unification high-bit check to every concrete dimension.
pub(crate) const MAX_ARRAY_LENGTH: usize = i32::MAX as usize;

pub(crate) fn validate_bit_width(width: usize) -> Result<(), String> {
    if width > MAX_BIT_WIDTH {
        return Err(format!(
            "bit width {width} exceeds DSLX maximum of {MAX_BIT_WIDTH}"
        ));
    }
    Ok(())
}

pub(crate) fn validate_array_length(size: usize) -> Result<(), String> {
    if size > MAX_ARRAY_LENGTH {
        return Err(format!(
            "array length {size} exceeds BX maximum of {MAX_ARRAY_LENGTH}"
        ));
    }
    Ok(())
}

/// Named struct fields expand inline in IR. An array stores one element type.
pub(crate) fn validate_ir_type_nodes(nodes: usize) -> Result<(), String> {
    if nodes > MAX_TYPE_SIZE {
        return Err(format!(
            "expanded IR type exceeds the limit of {MAX_TYPE_SIZE} nodes"
        ));
    }
    Ok(())
}

/// Bound the number of distinct instances in each BX or native function
/// registry.
pub(crate) const MAX_SPECIALIZATIONS: usize = 4096;

/// Bound recursion in downstream layout construction and hierarchy elaboration.
pub(crate) const MAX_ELABORATION_DEPTH: usize = 64;

/// Storage cost and maximum aggregate nesting of a fully expanded source type.
#[derive(Clone, Copy)]
struct TypeShape {
    /// Materialization units, counting scalar words and aggregate storage.
    value_work: usize,
    /// Exact packed width for IR consumers that compute it in a usize.
    flat_bits: usize,
    depth: usize,
    /// Nodes in the lowered IR type. Arrays store their element type once,
    /// and nominal structs expand to tuples.
    ir_nodes: usize,
    /// Sum of the IR type sizes of fields projected by a recursive tuple
    /// select. Array leaves are selected as single wires.
    projected_type_nodes: usize,
    /// Sum of the result type sizes when constructing every aggregate and
    /// scalar individually, including each array element in a derived decoder.
    constructor_work: usize,
    /// Nodes in the source type copied during substitution.
    source_nodes: usize,
    /// Bytes in nominal names retained when this type is copied.
    name_bytes: usize,
}

impl<'a> Declarations<'a> {
    /// An AST without a position for this function cannot rely on a
    /// visibility cutoff. Introduce its name with the completed signature.
    fn publish_unpositioned_function(&mut self, name: &str) {
        if !self.positions.contains_key(name) {
            self.bindings
                .insert(name.to_owned(), ModuleBinding::Function);
        }
    }

    /// Resolve and validate each function signature before checking call sites.
    fn add_function(
        &mut self,
        name: &'a str,
        params: &[Param],
        result: &Type,
        local: Option<&'a Function>,
        types: &mut TypeResolver<'_, 'a>,
    ) -> Result<(), String> {
        if let Some(f) = local
            && f.has_inferred_parametrics()
        {
            self.add_value_template(f, types.structs)?;
            self.publish_unpositioned_function(name);
            return Ok(());
        }
        let mut scope = BTreeMap::new();
        let mut callback_params = Vec::new();
        if let Some(function) = local {
            let dimensions = self.module_dimensions(name);
            for callback in &function.callback_params {
                require_name(&callback.name)?;
                let mut resolve = |ty: &Type| {
                    self.check_type_visibility(ty, dimensions.position, |_| false)?;
                    resolve_type(
                        ty,
                        &|name| scope.contains_key(name),
                        None,
                        dimensions.with_signature(&[], &scope),
                        types,
                        MAX_ELABORATION_DEPTH,
                    )
                };
                callback_params.push(CallbackParam {
                    name: callback.name.clone(),
                    params: callback
                        .params
                        .iter()
                        .map(&mut resolve)
                        .collect::<Result<_, _>>()?,
                    result: resolve(&callback.result)?,
                });
                if scope
                    .insert(callback.name.as_str(), SignatureBinding::Function)
                    .is_some()
                {
                    return Err(format!("duplicate name '{}'", callback.name));
                }
            }
        }
        let mut dimensions = self.module_dimensions(name);
        dimensions.method_receiver = local.and_then(Function::receiver_type);
        let (params, result) =
            resolve_signature(params, result, [], scope, None, dimensions, types)?;
        let TypeResolver {
            resolver, structs, ..
        } = types;
        structs.update_imports(resolver)?;
        let callback_params = callback_params
            .into_iter()
            .map(|signature| {
                let mut binding_work = 0usize;
                for ty in signature.params.iter().chain([&signature.result]) {
                    structs
                        .validate_type(ty)
                        .map_err(|e| format!("callback '{}': {e}", signature.name))?;
                    binding_work = binding_work.saturating_add(source_type_nodes(ty));
                }
                Ok(CallbackFormal {
                    signature,
                    binding_work,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut names = callback_params
            .iter()
            .map(|callback| callback.signature.name.clone())
            .collect();
        for p in &params {
            if let Some(name) = p.binding_name() {
                declare(&mut names, name)?;
            }
            structs
                .validate_type(&p.ty)
                .map_err(|e| format!("parameter '{}': {e}", p.name))?;
        }
        structs
            .validate_type(&result)
            .map_err(|e| format!("result: {e}"))?;
        self.functions.insert(
            name,
            FunctionInterface {
                location: local.map(|f| f.location.clone()).unwrap_or_default(),
                params,
                result,
                callback_params,
                local: local.is_some(),
                public: local.is_some_and(|f| f.public),
            },
        );
        // Specializing a callback template requires its complete interface,
        // even if a programmatic module omitted the declaration's position.
        if let Some(function) = local
            && !function.callback_params.is_empty()
        {
            self.function_templates.insert(name, function);
        }
        self.publish_unpositioned_function(name);
        Ok(())
    }

    /// Check the shared physical port ABI before any parent uses this
    /// signature.
    fn add_block(
        &mut self,
        name: &'a str,
        clock: Option<&str>,
        reset: Option<&str>,
        params: Vec<Param>,
        result: Type,
        structs: &StructTable,
    ) -> Result<(), String> {
        let interface = BlockInterface::new(clock, reset, params, result, structs, None)?;
        self.blocks.insert(name, interface);
        Ok(())
    }
}

impl BlockInterface {
    /// Validate the concrete physical port ABI for a block definition.
    fn new(
        clock: Option<&str>,
        reset: Option<&str>,
        params: Vec<Param>,
        result: Type,
        structs: &StructTable,
        private_outputs: Option<&BTreeSet<String>>,
    ) -> Result<Self, String> {
        let mut layout = BlockPortLayout::new(clock, reset, &params, Some(&result), structs, None)?;
        let mut outputs = output_ports(&result, &structs.definitions)?;
        for output in &mut outputs {
            if let Some(reserved) = private_outputs {
                while reserved.contains(&output.name) {
                    output.name.push('_');
                }
            }
            layout.check_output_name(&output.name)?;
        }
        Ok(Self {
            params,
            result,
            outputs,
            port_type_nodes: layout.type_nodes,
        })
    }
}

impl BlockPortLayout {
    /// Reserve input names and check the size of the concrete or minimum
    /// layout.
    fn new(
        clock: Option<&str>,
        reset: Option<&str>,
        params: &[Param],
        result: Option<&Type>,
        structs: &StructTable,
        parameters: Option<&Bindings>,
    ) -> Result<Self, String> {
        let mut names = BTreeSet::new();
        for name in clock.into_iter().chain(reset) {
            declare(&mut names, name)?;
        }
        let mut type_nodes = 0usize;
        for p in params {
            declare(&mut names, &p.name)?;
            let shape = structs
                .formal_shape(&p.ty, MAX_ELABORATION_DEPTH, parameters)
                .map_err(|e| format!("input '{}': {e}", p.name))?;
            type_nodes = type_nodes.saturating_add(shape.ir_nodes);
        }
        let result_shape = match result {
            Some(result) => structs
                .formal_shape(result, MAX_ELABORATION_DEPTH, parameters)
                .map_err(|e| format!("result: {e}"))?,
            None => TypeShape::LEAF,
        };
        Ok(Self {
            names,
            type_nodes: type_nodes.saturating_add(result_shape.ir_nodes),
        })
    }

    /// A struct template determines its output names before its field types are
    /// bound.
    fn check_template_outputs(
        &mut self,
        result: &Type,
        structs: &StructTable,
        resolver: &ImportResolver,
    ) -> Result<(), String> {
        if let Some((name, _)) = result.struct_application() {
            if let Some(template) = structs.template(name) {
                for field in &template.fields {
                    self.check_output_name(&field.name)?;
                }
            } else {
                let (module, member) = resolver
                    .lookup(name)?
                    .ok_or_else(|| unknown_declaration("struct", name))?;
                let fields = resolver
                    .struct_field_names(&module, &member)
                    .ok_or_else(|| unknown_declaration("struct", name))?;
                for field in fields {
                    self.check_output_name(field)?;
                }
            }
        } else {
            for output in output_ports(result, &structs.definitions)? {
                self.check_output_name(&output.name)?;
            }
        }
        Ok(())
    }

    fn check_output_name(&mut self, name: &str) -> Result<(), String> {
        // A native DSLX struct can contain a field spelled `_`.
        if name == "_" {
            return Err("'_' cannot name an output port".into());
        }
        if !xlsynth_pir::ir_builder::is_valid_identifier(name) {
            return Err(format!(
                "output port '{name}' is not a valid XLS IR identifier"
            ));
        }
        declare(&mut self.names, name)
    }
}

/// The lowered tuple slot and the source field it implements, if named.
struct FieldProjection<'a> {
    index: usize,
    ty: &'a Type,
    declaration: Option<&'a NodeLocation>,
}

impl StructTable<'_> {
    /// Validate a definition after its dependencies and index it for field
    /// selection.
    fn index(&mut self, index: usize) -> Result<TypeShape, String> {
        let def = &self.definitions[index];
        let shape = self.definition_shape(def)?;
        self.indices.insert(def.name.clone(), (index, shape));
        Ok(shape)
    }

    /// Check the complete field layout before registering the nominal type.
    fn definition_shape(&self, def: &StructDef) -> Result<TypeShape, String> {
        TypeShape::aggregate(
            def.fields.iter().map(|p| &p.ty),
            MAX_ELABORATION_DEPTH,
            &|name| self.named_shape(name),
        )
        .map_err(|e| format!("struct '{}': {e}", def.name))
    }

    /// Import newly reflected definitions in dependency order. A call can
    /// introduce a type even when the BX source has no explicit annotation
    /// for its result.
    fn update_imports(&mut self, resolver: &ImportResolver) -> Result<(), String> {
        for def in &resolver.enum_definitions()[self.imported_enum_count..] {
            self.enums.insert(def.name.clone(), def.clone());
            self.imported_enum_count += 1;
        }
        for def in &resolver.struct_defs()[self.imported_count..] {
            let index = self.definitions.len();
            self.definitions.push(def.clone());
            self.index(index)?;
            self.imported_count += 1;
        }
        Ok(())
    }

    fn definition(&self, name: &str) -> Result<&StructDef, String> {
        self.indices
            .get(name)
            .map(|(i, _)| &self.definitions[*i])
            .ok_or_else(|| unknown_declaration("struct", name))
    }

    /// Resolve a source selector to its physical tuple index and member type.
    fn field<'a>(&'a self, ty: &'a Type, name: &str) -> Result<FieldProjection<'a>, String> {
        match ty {
            Type::Tuple(items) => {
                let index: usize = name
                    .parse()
                    .map_err(|_| format!("invalid tuple field '{name}'"))?;
                let ty = items
                    .get(index)
                    .ok_or_else(|| format!("tuple field {index} out of bounds"))?;
                Ok(FieldProjection {
                    index,
                    ty,
                    declaration: None,
                })
            }
            Type::Named(s) => self
                .definition(s)?
                .fields
                .iter()
                .enumerate()
                .find(|(_, p)| p.name == name)
                .map(|(index, field)| FieldProjection {
                    index,
                    ty: &field.ty,
                    declaration: Some(&field.location),
                })
                .ok_or_else(|| format!("unknown field '{s}.{name}'")),
            other => Err(format!("cannot project field '{name}' from {other}")),
        }
    }

    fn validate_type(&self, ty: &Type) -> Result<(), String> {
        self.type_shape(ty, MAX_ELABORATION_DEPTH).map(|_| ())
    }

    /// Bound the concrete layout, including the full depth of memoized named
    /// types.
    fn type_shape(&self, ty: &Type, remaining: usize) -> Result<TypeShape, String> {
        self.formal_shape(ty, remaining, None)
    }

    fn named_shape(&self, name: &str) -> Result<TypeShape, String> {
        self.indices
            .get(name)
            .map(|(_, shape)| TypeShape {
                source_nodes: 1,
                name_bytes: name.len(),
                ..*shape
            })
            .ok_or_else(|| unknown_declaration("struct", name))
    }

    /// An unbound type occupies at least one unit. This lower bound lets
    /// declarations check fixed dimensions and nominal names before any call.
    fn formal_shape(
        &self,
        ty: &Type,
        remaining: usize,
        parameters: Option<&Bindings>,
    ) -> Result<TypeShape, String> {
        TypeShape::for_type(ty, remaining, &|name| {
            parameters
                .and_then(|p| p.shape(name))
                .map_or_else(|| self.named_shape(name), Ok)
        })
    }
}

impl TypeShape {
    const LEAF: Self = Self {
        value_work: 1,
        // An unbound type argument can be zero bits wide.
        flat_bits: 0,
        depth: 0,
        ir_nodes: 1,
        projected_type_nodes: 0,
        constructor_work: 1,
        source_nodes: 1,
        name_bytes: 0,
    };

    /// Construct the shape shared by primitive bits and enum representations.
    fn bits(width: usize) -> Result<Self, String> {
        validate_bit_width(width)?;
        Ok(Self {
            value_work: scalar_value_work(width),
            flat_bits: width,
            ..Self::LEAF
        })
    }

    /// Compute the expanded layout without allocating its substituted type.
    /// Named leaves supply a previously checked struct or type argument shape.
    fn for_type(
        ty: &Type,
        remaining: usize,
        named_shape: &impl Fn(&str) -> Result<Self, String>,
    ) -> Result<Self, String> {
        let shape = match ty {
            Type::Bool => Self {
                flat_bits: 1,
                ..Self::LEAF
            },
            Type::Bits { width, .. } => Self::bits(*width)?,
            Type::Enum { name, width, .. } => Self {
                name_bytes: name.len(),
                ..Self::bits(*width)?
            },
            Type::Tuple(items) => Self::aggregate(items, remaining, named_shape)?,
            Type::Array { element, size } => {
                validate_array_length(*size)?;
                let child = Self::for_type(element, child_type_budget(remaining)?, named_shape)?;
                TypeShape {
                    flat_bits: child
                        .flat_bits
                        .checked_mul(*size)
                        .ok_or("packed type width overflow")?,
                    value_work: array_storage_work(*size, || child.value_work, || child.ir_nodes),
                    depth: child.depth + 1,
                    ir_nodes: child.ir_nodes.saturating_add(1),
                    projected_type_nodes: 0,
                    constructor_work: child
                        .ir_nodes
                        .saturating_add(1)
                        .saturating_add(size.saturating_mul(child.constructor_work)),
                    source_nodes: child.source_nodes.saturating_add(1),
                    name_bytes: child.name_bytes,
                }
            }
            Type::Named(name) => {
                let mut shape = named_shape(name)?;
                shape.name_bytes = shape.name_bytes.max(name.len());
                shape
            }
            // Substitution checks visit source annotations before import
            // resolution. An application is a single nominal leaf there;
            // the checker validates its full layout after resolution.
            Type::Applied { .. } | Type::ParametricStruct { .. } => Self::LEAF,
            Type::TypeApplied { name, args } => {
                Self::application(name, args.iter(), args.len(), remaining, named_shape)?
            }
            Type::MixedApplied { name, args } => {
                let types = args.iter().filter_map(StructArgument::as_type);
                Self::application(name, types, args.len(), remaining, named_shape)?
            }
            Type::ParametricBits { .. } | Type::ParametricArray { .. } => {
                return Err("unresolved value-parametric dimension".into());
            }
        };
        if shape.depth > remaining {
            return Err(format!(
                "expanded type nesting exceeds {MAX_ELABORATION_DEPTH} levels"
            ));
        }
        validate_ir_type_nodes(shape.ir_nodes)?;
        Self::check_source_budget(shape.source_nodes, shape.name_bytes)?;
        Ok(shape)
    }

    /// Count the source arguments of a symbolic application, including phantom
    /// arguments. The concrete fields determine its IR layout after interning.
    fn application<'t>(
        name: &str,
        types: impl Iterator<Item = &'t Type>,
        argument_count: usize,
        remaining: usize,
        named_shape: &impl Fn(&str) -> Result<Self, String>,
    ) -> Result<Self, String> {
        let budget = child_type_budget(remaining)?;
        let mut shape = Self {
            depth: 1,
            name_bytes: name.len(),
            source_nodes: 1 + argument_count,
            ..Self::LEAF
        };
        for arg in types {
            let arg = Self::for_type(arg, budget, named_shape)?;
            shape.depth = shape.depth.max(arg.depth + 1);
            shape.source_nodes = shape.source_nodes.saturating_add(arg.source_nodes - 1);
            shape.name_bytes = shape.name_bytes.saturating_add(arg.name_bytes);
        }
        Ok(shape)
    }

    fn aggregate<'t>(
        fields: impl IntoIterator<Item = &'t Type>,
        remaining: usize,
        named_shape: &impl Fn(&str) -> Result<Self, String>,
    ) -> Result<TypeShape, String> {
        let child_budget = child_type_budget(remaining)?;
        let mut shape = TypeShape {
            depth: 1,
            flat_bits: 0,
            ..Self::LEAF
        };
        let mut value_work = TupleWork::EMPTY;
        for field in fields {
            let child = Self::for_type(field, child_budget, named_shape)?;
            value_work = value_work.with_field(child.value_work);
            shape.flat_bits = shape
                .flat_bits
                .checked_add(child.flat_bits)
                .ok_or("packed type width overflow")?;
            shape.ir_nodes = shape.ir_nodes.saturating_add(child.ir_nodes);
            // Each field contributes both its own construction and its
            // copy in the resulting tuple's type.
            shape.constructor_work = shape
                .constructor_work
                .saturating_add(child.ir_nodes)
                .saturating_add(child.constructor_work);
            shape.projected_type_nodes = shape
                .projected_type_nodes
                .saturating_add(child.ir_nodes)
                .saturating_add(child.projected_type_nodes);
            shape.source_nodes = shape.source_nodes.saturating_add(child.source_nodes);
            shape.depth = shape.depth.max(child.depth + 1);
            shape.name_bytes = shape.name_bytes.saturating_add(child.name_bytes);
            validate_ir_type_nodes(shape.ir_nodes)?;
            Self::check_source_budget(shape.source_nodes, shape.name_bytes)?;
        }
        shape.value_work = value_work.0;
        Ok(shape)
    }

    /// Budget a scalar-array traversal by its element visits and packed words.
    fn scalar_array_expansion_work(&self, length: usize) -> usize {
        length
            .saturating_add(self.flat_bits.max(length) / 64)
            .saturating_add(1)
    }

    fn check_source_budget(source_nodes: usize, name_bytes: usize) -> Result<(), String> {
        if source_nodes > MAX_TYPE_SIZE {
            return Err(format!(
                "type syntax exceeds the limit of {MAX_TYPE_SIZE} nodes"
            ));
        }
        if name_bytes > MAX_TYPE_SIZE {
            return Err(format!(
                "type names exceed the limit of {MAX_TYPE_SIZE} bytes"
            ));
        }
        Ok(())
    }
}

fn child_type_budget(remaining: usize) -> Result<usize, String> {
    remaining
        .checked_sub(1)
        .ok_or_else(|| format!("expanded type nesting exceeds {MAX_ELABORATION_DEPTH} levels"))
}

/// A dependency in progress or its fully checked depth in the dependency graph.
#[derive(Clone, Copy)]
enum Visit {
    Unseen,
    Active,
    Complete(usize),
}

/// Visit named dependencies in source order, rejecting cycles and excessive
/// depth.
fn dependency_order<'a>(
    kind: &str,
    graph: &[(&'a str, Vec<&'a str>)],
) -> Result<Vec<usize>, (usize, String)> {
    fn visit(
        i: usize,
        kind: &str,
        graph: &[(&str, Vec<&str>)],
        indices: &BTreeMap<&str, usize>,
        status: &mut [Visit],
        order: &mut Vec<usize>,
        remaining: usize,
    ) -> Result<usize, (usize, String)> {
        let too_deep = || {
            (
                i,
                format!(
                    "{kind} dependency depth exceeds {MAX_ELABORATION_DEPTH} levels at '{}'",
                    graph[i].0
                ),
            )
        };
        if remaining == 0 {
            return Err(too_deep());
        }
        match status[i] {
            Visit::Complete(depth) if depth > remaining => return Err(too_deep()),
            Visit::Complete(depth) => return Ok(depth),
            Visit::Active => {
                return Err((
                    i,
                    format!("recursive {kind} dependency involving '{}'", graph[i].0),
                ));
            }
            Visit::Unseen => status[i] = Visit::Active,
        }
        let mut depth = 1;
        for dep in &graph[i].1 {
            let next = *indices.get(dep).ok_or_else(|| {
                (
                    i,
                    format!("{} in '{}'", unknown_declaration(kind, dep), graph[i].0),
                )
            })?;
            let child_depth = visit(next, kind, graph, indices, status, order, remaining - 1)?;
            depth = depth.max(child_depth + 1);
        }
        status[i] = Visit::Complete(depth);
        order.push(i);
        Ok(depth)
    }
    let indices = graph
        .iter()
        .enumerate()
        .map(|(i, (name, _))| (*name, i))
        .collect();
    let mut order = Vec::with_capacity(graph.len());
    let mut status = vec![Visit::Unseen; graph.len()];
    for i in 0..graph.len() {
        visit(
            i,
            kind,
            graph,
            &indices,
            &mut status,
            &mut order,
            MAX_ELABORATION_DEPTH,
        )?;
    }
    Ok(order)
}

/// Type-check a parsed module without requiring the external functions' IR
/// bodies. Pipeline stage inference runs on Block IR during lowering.
pub fn check_module(module: &Module) -> Result<CheckedModule, String> {
    check_module_with_options(module, &ImportOptions::default())
}

/// Check BX declarations and resolve the imported DSLX functions for lowering.
pub fn check_module_with_options(
    module: &Module,
    options: &ImportOptions<'_>,
) -> Result<CheckedModule, String> {
    source_patterns::validate_source_ast(module)?;
    let imports = crate::bx_import::link(module, options)?;
    check_sources(module, imports, options).map_err(crate::bx_import::diagnostic)
}

/// Check the root and all loaded libraries against one DSLX source snapshot.
pub(crate) fn check_sources(
    root: &Module,
    imports: crate::bx_import::SourceImports<'_>,
    options: &ImportOptions<'_>,
) -> Result<CheckedModule, String> {
    check_sources_with_roots(root, imports, options, CheckRoots::Module, |_| {}, None)
}

/// A checking failure with its originating declaration and optional body span.
pub(crate) struct CheckFailure {
    owner: Option<String>,
    span: Option<SourceSpan>,
    pub(crate) message: String,
    /// Import prefix needed by text-only CLI diagnostics.
    pub(crate) import_context: Option<String>,
}

impl CheckFailure {
    fn into_diagnostic(self) -> String {
        match self.import_context {
            Some(context) => format!("{context}: {}", self.message),
            None => self.message,
        }
    }

    fn in_body(owner: &str, span: Option<SourceSpan>, message: String) -> Self {
        Self {
            owner: Some(owner.to_owned()),
            span,
            message,
            import_context: None,
        }
    }

    fn with_context(mut self, owner: &str, context: String) -> Self {
        self.owner.get_or_insert_with(|| owner.to_owned());
        self.message = format!("{context}: {}", self.message);
        self
    }

    pub(crate) fn declaration(owner: &str, message: String) -> Self {
        Self::in_body(owner, None, message)
    }
}

impl From<String> for CheckFailure {
    fn from(message: String) -> Self {
        Self {
            owner: None,
            span: None,
            message,
            import_context: None,
        }
    }
}

impl From<&str> for CheckFailure {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

/// Check one source snapshot and resolve the failing declaration's source file.
pub(crate) fn check_for_analysis(
    root: &Module,
    imports: crate::bx_import::SourceImports<'_>,
    options: &ImportOptions<'_>,
    root_path: &Path,
    body_spans: &BTreeMap<String, BodySpans>,
    facts: &mut crate::SemanticFacts,
) -> Result<CheckedModule, crate::SourceDiagnostic> {
    let paths: BTreeMap<_, _> = imports
        .libraries
        .iter()
        .flat_map(|linked| {
            linked
                .library_modules
                .iter()
                .map(|(name, info)| (name.clone(), info.path.clone()))
        })
        .collect();
    check_sources_impl(
        root,
        imports,
        options,
        CheckRoots::Module,
        Some(AnalysisContext {
            root: root_path,
            body_spans,
            facts,
        }),
        ImportCheck {
            backend: ImportBackend::Automatic,
            on_import: |_| {},
            captured_sources: None,
        },
    )
    .map(|checked| checked.expect("native fallback allowed"))
    .map_err(|error| {
        let subject = error
            .owner
            .as_deref()
            .and_then(crate::bx_import::library_item)
            .map(|(subject, _)| subject);
        let file = subject
            .and_then(|name| paths.get(name))
            .map_or(root_path, |p| p.as_path());
        crate::SourceDiagnostic {
            file: file.to_owned(),
            span: error.span,
            message: crate::bx_import::diagnostic_in_module(error.message, subject),
            severity: crate::DiagnosticSeverity::Error,
        }
    })
}

/// Which definitions must survive checking for the requested lowering.
pub(crate) enum CheckRoots<'a> {
    Module,
    WithTests(&'a mut crate::test_runner::TestSuite),
    Function(&'a str),
}

/// Check the source module, then retain the selected roots and their callees.
/// Test harnesses are elaborated before draining the specialization queues.
///
/// The import callback receives one checked DSLX module per retained batch, in
/// the order stored on the checked module. Supplying `captured_sources` also
/// retains the requested annotations, even for imports used only as types.
pub(crate) fn check_sources_with_roots(
    root: &Module,
    imports: crate::bx_import::SourceImports<'_>,
    options: &ImportOptions<'_>,
    roots: CheckRoots<'_>,
    on_import: impl FnMut(xlsynth::dslx::TypecheckedModule),
    captured_sources: Option<(TypeCapture, &mut CapturedSources)>,
) -> Result<CheckedModule, String> {
    check_sources_impl(
        root,
        imports,
        options,
        roots,
        None,
        ImportCheck {
            // Written annotations are owned by native DSLX modules.
            backend: if captured_sources.is_some() {
                ImportBackend::Native
            } else {
                ImportBackend::Automatic
            },
            on_import,
            captured_sources,
        },
    )
    .map(|checked| checked.expect("native fallback allowed"))
    .map_err(CheckFailure::into_diagnostic)
}

pub(crate) fn check_sources_with_rust_imports(
    root: &Module,
    imports: crate::bx_import::SourceImports<'_>,
    options: &ImportOptions<'_>,
) -> Result<Option<CheckedModule>, String> {
    check_sources_impl(
        root,
        imports,
        options,
        CheckRoots::Module,
        None,
        ImportCheck {
            backend: ImportBackend::RustOnly,
            on_import: |_| {},
            captured_sources: None,
        },
    )
    .map_err(CheckFailure::into_diagnostic)
}

/// Import validation policy and the checked DSLX artifacts requested by a
/// caller.
struct ImportCheck<'a, F> {
    backend: ImportBackend,
    on_import: F,
    captured_sources: Option<(TypeCapture, &'a mut CapturedSources)>,
}

fn check_sources_impl(
    root: &Module,
    imports: crate::bx_import::SourceImports<'_>,
    options: &ImportOptions<'_>,
    roots: CheckRoots<'_>,
    analysis: Option<AnalysisContext<'_>>,
    import_check: ImportCheck<'_, impl FnMut(xlsynth::dslx::TypecheckedModule)>,
) -> Result<Option<CheckedModule>, CheckFailure> {
    let (mut tests, function_root) = match roots {
        CheckRoots::Module => (None, None),
        CheckRoots::WithTests(suite) => (Some(suite), None),
        CheckRoots::Function(name) => (None, Some(name)),
    };
    let linked = imports.libraries.as_ref();
    let module = linked.map_or(root, |l| &l.module);
    let mut uses = BTreeSet::new();
    for (i, path) in module.uses.iter().enumerate() {
        let leaf = path.binding().ok_or("empty DSLX use path")?;
        let name = linked.map_or(leaf, |l| l.dslx_bindings[i].as_str());
        if !uses.insert(name) {
            return Err(CheckFailure::declaration(
                name,
                format!("duplicate use binding '{name}'"),
            ));
        }
    }
    for f in &module.externs {
        if let Some((qualifier, _)) = f.name.split_once("::")
            && uses.contains(qualifier)
        {
            return Err(CheckFailure::declaration(
                &f.name,
                format!(
                    "extern fn '{}' conflicts with use binding '{qualifier}'",
                    f.name
                ),
            ));
        }
    }
    // Reserve every spelling for duplicate checks and generated names.
    // A non-recursive type enters the scope only after its definition.
    let mut names: BTreeSet<_> = uses.iter().map(|&name| name.to_owned()).collect();
    let mut declare_item =
        |name: &str| declare(&mut names, name).map_err(|e| CheckFailure::declaration(name, e));
    let mut bindings = ScopedBindings::default();
    for constant in &module.constants {
        let source_name = constant.name.as_str();
        let name = linked
            .and_then(|_| crate::bx_import::library_item(source_name))
            .map_or(source_name, |(_, n)| n);
        if !(crate::parser::is_use_identifier(name) || name == "self") {
            return Err(CheckFailure::declaration(
                source_name,
                format!("invalid module constant name '{name}'"),
            ));
        }
        if is_dslx_builtin_value(name) {
            return Err(CheckFailure::declaration(
                source_name,
                format!("constant '{name}' shadows a builtin"),
            ));
        }
        declare_item(source_name)?;
        bindings.insert(source_name.to_owned(), ModuleBinding::Constant);
    }
    let mut session = imports.native_session;
    let Some(mut resolver) = ImportResolver::with_bindings(
        &module.uses,
        options,
        linked.map(|l| l.dslx_bindings.as_slice()),
        imports.native,
        import_check.backend,
        session.as_deref_mut(),
    )?
    else {
        return Ok(None);
    };
    for order in imports.declaration_orders {
        order.verify(&resolver)?;
    }
    if let Some((capture, _)) = &import_check.captured_sources {
        resolver.capture_written_types(*capture);
    }
    for name in uses {
        bindings.insert(name.to_owned(), ModuleBinding::import(name, &resolver)?);
    }
    let mut structs = StructTable::default();
    for alias in &module.type_aliases {
        let name =
            crate::bx_import::library_item(&alias.name).map_or(alias.name.as_str(), |(_, n)| n);
        if !(crate::parser::is_use_identifier(name) || name == "self") {
            return Err(CheckFailure::declaration(
                &alias.name,
                format!("invalid type alias name '{name}'"),
            ));
        }
        declare_item(&alias.name)?;
    }
    for def in &module.enums {
        let name = crate::bx_import::library_item(&def.name).map_or(def.name.as_str(), |(_, n)| n);
        if !(crate::parser::is_use_identifier(name) || name == "self") {
            return Err(CheckFailure::declaration(
                &def.name,
                format!("invalid enum name '{name}'"),
            ));
        }
        declare_item(&def.name)?;
    }
    for def in &module.structs {
        declare_item(&def.name)?;
        if def.is_parametric() {
            bindings.insert(def.name.clone(), ModuleBinding::Struct { parametric: true });
        }
        if def.name.contains("::") {
            return Err(CheckFailure::declaration(
                &def.name,
                format!("BX struct '{}' must have an unqualified name", def.name),
            ));
        }
        let mut fields = BTreeSet::new();
        for field in &def.fields {
            declare(&mut fields, &field.name).map_err(|e| {
                CheckFailure::declaration(&def.name, format!("struct '{}': {e}", def.name))
            })?;
        }
        structs
            .register_template(def)
            .map_err(|e| CheckFailure::declaration(&def.name, e))?;
        if !def.is_parametric() {
            structs.declared_records.insert(&def.name, def);
        }
        structs.definitions.push(StructDef {
            location: def.location.clone(),
            name: def.name.clone(),
            public: def.public,
            derives_to_bits: def.derives_to_bits,
            derives_from_bits: def.derives_from_bits,
            // Reserve local indices before reflection appends imported layouts.
            fields: Vec::new(),
            value_parametrics: Vec::new(),
            type_params: Vec::new(),
        });
    }
    // Keep the lexical names for warnings about uninstantiated templates,
    // where no concrete callee summary is available.
    let lexical_checks: BTreeSet<_> = module
        .functions
        .iter()
        .filter(|f| {
            function_assertions::assertion_sites(&f.body, |_| false)
                .next()
                .is_some()
        })
        .map(|f| f.name.as_str())
        .collect();
    let mut declarations = Declarations {
        body_spans: analysis.as_ref().map(|a| a.body_spans),
        observations: RefCell::new(CheckObservations::new(analysis.is_some())),
        needs_constexpr_operands: source_patterns::needs_constexpr_operands(
            module,
            tests.is_some(),
        ),
        has_asserting_helpers: !lexical_checks.is_empty(),
        evaluate_pure_test_discards: tests.is_some()
            && module
                .tests
                .iter()
                .any(|t| t.kind == crate::ast::TestKind::Function),
        bindings,
        zero_uses: linked.map(|l| &l.zero_uses),
        ordered_modules: linked
            .into_iter()
            .flat_map(|l| &l.library_modules)
            .filter(|(_, info)| info.require_define_before_use)
            .map(|(subject, _)| Some(subject.as_str()))
            .chain(root.require_define_before_use.then_some(None))
            .collect(),
        positions: module
            .declaration_order
            .iter()
            .enumerate()
            .map(|(i, name)| (name.as_str(), i + 1))
            .collect(),
        ..Declarations::default()
    };
    // Without an explicit cross-kind order, programmatic modules introduce
    // their constants first and preserve source order within each list.
    if declarations.positions.is_empty() {
        declarations.positions.extend(
            module
                .enums
                .iter()
                .map(|e| e.name.as_str())
                .chain(module.externs.iter().map(|f| f.name.as_str()))
                .chain(module.constants.iter().map(|c| c.name.as_str()))
                .chain(module.structs.iter().map(|s| s.name.as_str()))
                .chain(module.type_aliases.iter().map(|a| a.name.as_str()))
                .chain(module.functions.iter().map(|f| f.name.as_str()))
                .chain(module.const_asserts.keys().map(String::as_str))
                .enumerate()
                .map(|(i, name)| (name, i + 1)),
        );
    }
    // Source allowances inspect the entire module. Only functions with
    // known positions can keep their forward bindings after that pass.
    let before_functions = declarations.bindings.mark();
    let mut declare_function = |name: &str| -> Result<(), CheckFailure> {
        declare_item(name)?;
        if declarations.positions.contains_key(name) {
            declarations
                .bindings
                .insert(name.to_owned(), ModuleBinding::Function);
        } else {
            declarations
                .bindings
                .bind(name.to_owned(), ModuleBinding::Function);
        }
        Ok(())
    };
    for f in &module.externs {
        declare_function(&f.name)?;
    }
    for f in &module.functions {
        declare_function(&f.name)?;
        if f.name.contains("::") {
            return Err(CheckFailure::declaration(
                &f.name,
                format!("BX function '{}' must have an unqualified name", f.name),
            ));
        }
    }
    for (name, clock, reset) in module
        .blocks
        .iter()
        .map(|b| (&b.name, &b.clock, &b.reset))
        .chain(
            module
                .extern_blocks
                .iter()
                .map(|b| (&b.name, &b.clock, &b.reset)),
        )
    {
        declare_item(name)?;
        declarations.bindings.insert(
            name.clone(),
            ModuleBinding::Block {
                clocked: clock.is_some(),
            },
        );
        if clock.is_none() && reset.is_some() {
            return Err(CheckFailure::declaration(
                name,
                format!("block '{name}': a reset port requires a clock"),
            ));
        }
    }
    source_patterns::check_source_allowances(module, tests.is_some(), &declarations)?;
    declarations.bindings.restore(before_functions);
    let mut harness_names = Vec::new();
    let mut invariant_harnesses = Vec::new();
    if let Some(suite) = &mut tests {
        suite.reserve_names(&names);
        for test in &module.tests {
            let harness = suite.harness_name(&test.name);
            names.insert(harness.clone());
            harness_names.push(harness);
        }
        for property in &module.invariants {
            let harness = suite.harness_name(&property.block.name);
            names.insert(harness.clone());
            invariant_harnesses.push(harness);
        }
    }
    let mut function_registry = FunctionSpecializations::new(names.clone());
    let function_bodies =
        function_registry.check_sources(module, &mut declarations, &mut resolver, &mut structs)?;
    for (owner, types) in &module.overwritten_literal_types {
        for name in types {
            if let Some((head, _)) = name.split_once("::") {
                // An unlinked module retains its qualified source spelling.
                // Only the qualifier's scope matters after the outer type wins.
                if !names.contains(head) {
                    return Err(CheckFailure::declaration(
                        owner,
                        format!("unknown name '{head}' in literal annotation"),
                    ));
                }
                continue;
            }
            let is_type = match resolver
                .lookup(name)
                .map_err(|e| CheckFailure::declaration(owner, e))?
            {
                Some((subject, member)) => resolver.has_public_type(&subject, &member),
                None => {
                    declarations.type_aliases.contains_key(name.as_str())
                        || structs.enums.contains_key(name)
                        || structs.declared_records.contains_key(name.as_str())
                        || structs.template(name).is_some()
                }
            };
            if !is_type {
                return Err(CheckFailure::declaration(
                    owner,
                    format!("in '{owner}': '{name}' does not name a type in literal annotation"),
                ));
            }
        }
    }
    let externs = module
        .externs
        .iter()
        .map(|f| {
            let interface = &declarations.functions[f.name.as_str()];
            ExternFn {
                location: f.location.clone(),
                name: f.name.clone(),
                params: interface.params.clone(),
                result: interface.result.clone(),
                symbol: f.symbol.clone(),
            }
        })
        .collect();
    for b in &module.blocks {
        if b.reset.is_some() {
            let library = crate::bx_import::library_item(&b.name)
                .and_then(|(subject, _)| linked?.library_modules.get(subject));
            if !library.map_or(root.allow_block_reset_signal, |m| {
                m.allow_block_reset_signal
            }) {
                return Err(CheckFailure::declaration(
                    &b.name,
                    format!(
                        "block '{}': declaring an explicit reset signal requires #![allow(block_reset_signal)] in the defining module; omit `rst` to infer reset",
                        b.name
                    ),
                ));
            }
        }
        let dimensions = declarations.module_dimensions(&b.name);
        let mut types = TypeResolver {
            resolver: &mut resolver,
            structs: &mut structs,
            functions: Some(&mut function_registry),
        };
        if b.is_parametric() {
            generic_blocks::validate_declaration(b).map_err(|e| {
                CheckFailure::declaration(&b.name, format!("block '{}': {e}", b.name))
            })?;
            let bindings = Bindings::new(&b.type_params);
            let template =
                BlockTemplate::new(b, &bindings, dimensions, &mut types).map_err(|e| {
                    CheckFailure::declaration(&b.name, format!("block '{}': {e}", b.name))
                })?;
            declarations.has_block_value_parametrics |= !b.value_parametrics.is_empty();
            declarations.templates.insert(&b.name, template);
            continue;
        }
        let (params, result) = resolve_signature(
            &b.params,
            &b.result,
            b.clock.iter().chain(&b.reset),
            BTreeMap::new(),
            None,
            dimensions,
            &mut types,
        )
        .map_err(|e| CheckFailure::declaration(&b.name, e))?;
        structs
            .update_imports(&resolver)
            .map_err(|e| CheckFailure::declaration(&b.name, e))?;
        declarations
            .add_block(
                &b.name,
                b.clock.as_deref(),
                b.reset.as_deref(),
                params,
                result,
                &structs,
            )
            .map_err(|e| CheckFailure::declaration(&b.name, format!("block '{}': {e}", b.name)))?;
    }
    let mut extern_blocks = Vec::with_capacity(module.extern_blocks.len());
    for b in &module.extern_blocks {
        let timing_ports = b.clock.iter().chain(&b.reset);
        let (params, result) = resolve_signature(
            &b.params,
            &b.result,
            timing_ports,
            BTreeMap::new(),
            None,
            declarations.module_dimensions(&b.name),
            &mut TypeResolver {
                resolver: &mut resolver,
                structs: &mut structs,
                functions: Some(&mut function_registry),
            },
        )
        .map_err(|e| CheckFailure::declaration(&b.name, e))?;
        structs
            .update_imports(&resolver)
            .map_err(|e| CheckFailure::declaration(&b.name, e))?;
        // The extern's reset is a role. Its physical name comes from linked
        // IR, so a data output can use the BX role's spelling.
        declarations
            .add_block(
                &b.name,
                b.clock.as_deref(),
                None,
                params.clone(),
                result.clone(),
                &structs,
            )
            .map_err(|e| {
                CheckFailure::declaration(&b.name, format!("extern block '{}': {e}", b.name))
            })?;
        extern_blocks.push(ExternBlock {
            location: b.location.clone(),
            name: b.name.clone(),
            clock: b.clock.clone(),
            reset: b.reset.clone(),
            params,
            result,
        });
    }
    // Static loops can instantiate children. Order the checked blocks using
    // the instances actually elaborated, including children declared later.
    let mut specializations = BlockSpecializations::new(names);
    let mut checked = Vec::new();
    for block in module.blocks.iter().filter(|b| !b.is_parametric()) {
        let body = BodyChecker::check_block(
            &declarations,
            BlockDefinition::Concrete(block, &declarations.blocks[block.name.as_str()]),
            &mut resolver,
            &mut structs,
            &mut specializations,
            &mut function_registry,
        )
        .map_err(|e| e.with_context(&block.name, format!("block '{}'", block.name)))?;
        declarations
            .observations
            .borrow_mut()
            .warnings
            .record_block(&block.name, body.has_block_only_behavior);
        checked.push(body.block);
    }
    let mut test_functions = Vec::new();
    if let Some(suite) = tests.as_deref_mut() {
        for (test, harness) in module.tests.iter().zip(harness_names) {
            let mut checker = BodyChecker::new(
                &declarations,
                &mut resolver,
                &mut structs,
                match test.kind {
                    crate::ast::TestKind::Function => BodyKind::Function,
                    crate::ast::TestKind::Block => BodyKind::Block,
                },
            );
            checker.specializations = Some(&mut specializations);
            checker.function_registry = Some(&mut function_registry);
            checker.warning_owner = Some(&test.name);
            checker.zero_binding = declarations.zero_binding(&test.name);
            let position = declarations.positions.get(test.name.as_str()).copied();
            match test.kind {
                crate::ast::TestKind::Function => checker.function_position = position,
                crate::ast::TestKind::Block => checker.block_position = position,
            }
            checker.check_test(test, harness, suite, &mut test_functions, &mut checked)?;
        }
        for (property, harness) in module.invariants.iter().zip(invariant_harnesses) {
            let block = &property.block;
            if block.clock.is_none() {
                return Err(format!("invariant '{}' requires a clock", block.name).into());
            }
            let (params, result) = resolve_signature(
                &block.params,
                &block.result,
                block.clock.iter().chain(&block.reset),
                BTreeMap::new(),
                None,
                declarations.module_dimensions(&block.name),
                &mut TypeResolver {
                    resolver: &mut resolver,
                    structs: &mut structs,
                    functions: Some(&mut function_registry),
                },
            )?;
            if bits(&result) != Some((false, 1)) {
                return Err(
                    format!("invariant '{}' must return bool, got {result}", block.name).into(),
                );
            }
            let mut fields = vec![result];
            fields.resize(property.lemmas.len() + 1, Type::Bool);
            structs.update_imports(&resolver)?;
            let interface = BlockInterface::new(
                block.clock.as_deref(),
                block.reset.as_deref(),
                params,
                Type::Tuple(fields),
                &structs,
                Some(&invariant_reserved_names(block)),
            )?;
            let mut body = BodyChecker::check_block(
                &declarations,
                BlockDefinition::Invariant(property, &interface),
                &mut resolver,
                &mut structs,
                &mut specializations,
                &mut function_registry,
            )
            .map_err(|e| e.with_context(&block.name, format!("invariant '{}'", block.name)))?
            .block;
            body.name.clone_from(&harness);
            suite.invariants.push(crate::test_runner::InvariantProgram {
                name: block.name.clone(),
                position: property.position,
                harness,
                params: body.params.clone(),
                lemmas: property.lemmas.clone(),
            });
            checked.push(body);
        }
    }
    let mut specialized_blocks = BTreeSet::new();
    while let Some(spec) = specializations.pending.pop_front() {
        let block = BodyChecker::check_block(
            &declarations,
            BlockDefinition::Specialized(&spec),
            &mut resolver,
            &mut structs,
            &mut specializations,
            &mut function_registry,
        )
        .map_err(|e| {
            e.with_context(
                &spec.block.name,
                format!("block '{}' ({})", spec.block.name, spec.name),
            )
        })?;
        declarations
            .observations
            .borrow_mut()
            .warnings
            .record_block(&spec.block.name, block.has_block_only_behavior);
        specialized_blocks.insert(spec.name.clone());
        checked.push(block.block);
    }
    let mut graph = Vec::new();
    for block in &checked {
        let children = block
            .statements
            .iter()
            .filter_map(|stmt| match &stmt.kind {
                CheckedStmtKind::Inst { block, .. } => Some(block.as_str()),
                _ => None,
            })
            .collect();
        graph.push((block.name.as_str(), children));
    }
    graph.extend(extern_blocks.iter().map(|b| (b.name.as_str(), Vec::new())));
    let order = dependency_order("block", &graph).map_err(|(i, message)| {
        let owner = checked
            .get(i)
            .map_or(graph[i].0, |b| b.source_name.as_str());
        CheckFailure::declaration(owner, message)
    })?;
    let mut checked: Vec<_> = checked.into_iter().map(Some).collect();
    let mut blocks: Vec<_> = order
        .into_iter()
        .filter_map(|i| checked.get_mut(i)?.take())
        .collect();
    let invariant_harnesses = tests
        .iter()
        .flat_map(|suite| &suite.invariants)
        .map(|invariant| invariant.harness.as_str())
        .collect();
    check_block_names_and_infer_resets(
        &mut blocks,
        &extern_blocks,
        &invariant_harnesses,
        analysis.is_some(),
    )?;
    // Consult the checked helper summaries before finish releases the registry.
    let mut observations = declarations.observations.take();
    let warnings = std::mem::take(&mut observations.warnings).finish(
        root,
        linked,
        &declarations.positions,
        |name| {
            declarations.is_block(name)
                || function_registry
                    .available
                    .borrow()
                    .get(name)
                    .map_or_else(|| lexical_checks.contains(name), |f| f.has_assertions())
        },
    );
    let mut functions = function_registry.finish(function_bodies)?;
    functions.extend(test_functions);
    let mut checked = CheckedModule {
        warnings,
        functions_with_test_discards: BTreeSet::new(),
        structs: structs
            .definitions
            .into_iter()
            .filter(|def| !structs.templates.contains_key(def.name.as_str()))
            .collect(),
        enums: structs.enums,
        constants: module
            .constants
            .iter()
            .map(|c| {
                declarations
                    .constants
                    .remove(c.name.as_str())
                    .expect("checked module constant")
            })
            .collect(),
        externs,
        library_extern_functions: BTreeMap::new(),
        functions,
        specialized_functions: function_registry.generated_names(),
        extern_blocks,
        library_extern_blocks: BTreeMap::new(),
        imports: Default::default(),
        blocks,
        specialized_blocks,
    };
    if declarations.has_test_discards.get()
        && let Some(suite) = tests
    {
        let harnesses = suite
            .programs
            .iter()
            .filter(|p| p.kind == crate::ast::TestKind::Function)
            .map(|p| p.harness.clone())
            .collect();
        checked.resolve_pure_test_dependencies(harnesses);
    }
    let used = if function_root.is_some()
        || linked.is_some()
        || declarations.constexpr_instantiated_callee.get()
        || resolver.call_count() != 0
    {
        let calls = checked.retain_reachable_dependencies(function_root);
        if linked.is_some() {
            checked.restore_extern_names();
        }
        Some(calls)
    } else {
        None
    };
    if let Some((_, sources)) = import_check.captured_sources {
        *sources = resolver.take_sources();
        sources.types.specializations = structs
            .instances
            .into_iter()
            .map(|(key, instance)| {
                (
                    key,
                    crate::import_structs::BxSpecialization {
                        template: instance.template.name.clone(),
                        arguments: instance.args,
                    },
                )
            })
            .collect();
    }
    checked.imports = resolver.finish_with_calls(used.as_ref(), import_check.on_import, session)?;
    if let Some(analysis) = analysis {
        observations.publish(analysis, linked, checked.structs(), &module.enums);
    }
    Ok(Some(checked))
}

/// Allocate names after elaboration so skipped calls do not count. Only
/// physical declarations compete for names, never local value bindings.
fn name_generated_hardware(
    statements: &mut [CheckedStmt],
    output_ports: &[Param],
    occupied: &mut BTreeSet<String>,
) {
    let outputs: BTreeSet<_> = output_ports.iter().map(|p| p.name.as_str()).collect();
    let mut groups = BTreeMap::<String, Vec<&mut String>>::new();
    for stmt in statements {
        match &mut stmt.kind {
            CheckedStmtKind::Reg { name, ir_name, .. } if outputs.contains(name.as_str()) => {
                // An output keeps its public name when it shares a spelling
                // with a register. Register suffixes have always started at 1.
                *ir_name = Some(numbered_hardware_name(name, &mut 1, occupied));
            }
            CheckedStmtKind::Inst {
                name,
                source_name: None,
                ..
            } => {
                groups.entry(name.clone()).or_default().push(name);
            }
            _ => { /* Other hardware names are already reserved. */ }
        }
    }
    // Reserve unsuffixed singletons before a different callee can claim
    // their name as a numbered instance (e.g. delay and delay__0).
    groups.retain(|base, names| {
        names.len() > 1
            || !xlsynth_pir::ir_builder::is_valid_identifier(base)
            || !xlsynth_vast::is_system_verilog_simple_identifier(base)
            || !occupied.insert(base.clone())
    });
    for (base, names) in groups {
        let mut suffix = 0;
        for name in names {
            *name = numbered_hardware_name(&base, &mut suffix, occupied);
        }
    }
}

/// Check labels against the elaborated hardware and propagate reset demand
/// in child-first order, allocating each inferred port a free name.
fn check_block_names_and_infer_resets(
    blocks: &mut [CheckedBlock],
    externs: &[ExternBlock],
    invariant_harnesses: &BTreeSet<&str>,
    has_source_spans: bool,
) -> Result<(), CheckFailure> {
    let mut resetful: BTreeMap<_, _> = externs
        .iter()
        .filter(|b| b.reset.is_some())
        .map(|b| (b.name.as_str(), b.name.as_str()))
        .collect();
    for block in blocks {
        let failure = |message| CheckFailure::declaration(&block.source_name, message);
        let explicit_instances: BTreeSet<_> = block
            .statements
            .iter()
            .filter_map(|stmt| match &stmt.kind {
                CheckedStmtKind::Inst {
                    name,
                    source_name: Some(_),
                    ..
                } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        if !explicit_instances.is_empty() {
            let mut seen = BTreeSet::new();
            for (name, kind) in fixed_hardware_names(block) {
                if explicit_instances.contains(name)
                    && (kind != "block instance" || !seen.insert(name))
                {
                    return Err(failure(format!(
                        "block '{}': instance name '{name}' collides with a {kind}",
                        block.source_name
                    )));
                }
            }
        }
        let mut labels = BTreeMap::new();
        collect_assertion_labels(&block.statements, &mut labels)
            .map_err(|e| failure(format!("block '{}': {e}", block.source_name)))?;
        if !labels.is_empty()
            && let Some((name, kind, position)) = fixed_hardware_names(block)
                .find_map(|(name, kind)| labels.get(name).map(|position| (name, kind, position)))
        {
            let location = if has_source_spans {
                String::new()
            } else {
                format!("{}: ", position.location(block.source.as_ref()))
            };
            let span = block.source.as_ref().and_then(|source| {
                let start = crate::source_diagnostic::byte_offset(&source.text, *position)?;
                source.text[start..]
                    .starts_with("assert!")
                    .then_some(SourceSpan {
                        start,
                        end: start + "assert!".len(),
                    })
            });
            return Err(CheckFailure::in_body(
                &block.source_name,
                span,
                format!(
                    "block '{}': {location}assertion label '{name}' collides with a {kind}",
                    block.source_name
                ),
            ));
        }
        let mut occupied = fixed_hardware_names(block)
            .map(|(name, _)| name.to_owned())
            .chain(labels.into_keys().map(str::to_owned))
            .collect();
        name_generated_hardware(&mut block.statements, &block.output_ports, &mut occupied);
        if block.reset.is_none() {
            for stmt in &block.statements {
                match &stmt.kind {
                    CheckedStmtKind::Reg {
                        name,
                        reset: Some(_),
                        ..
                    } => {
                        if invariant_harnesses.contains(block.name.as_str()) {
                            return Err(failure(format!(
                                "invariant '{}': initializer on register '{name}' requires a reset",
                                block.source_name
                            )));
                        }
                    }
                    CheckedStmtKind::Inst {
                        name,
                        block: target,
                        ..
                    } => {
                        let Some(child) = resetful.get(target.as_str()) else {
                            continue;
                        };
                        if invariant_harnesses.contains(block.name.as_str()) {
                            return Err(failure(format!(
                                "invariant '{}': instance '{name}' of '{child}' requires a parent reset",
                                block.source_name
                            )));
                        }
                    }
                    // Register and instance declarations are unconditional.
                    // Updates, including conditional updates, add no reset
                    // demand.
                    _ => continue,
                }
                block.reset = Some(inferred_reset_port(&occupied));
                break;
            }
        }
        if block.reset.is_some() {
            resetful.insert(&block.name, &block.source_name);
        }
    }
    Ok(())
}

/// Named assertions under any statement guard occupy the same module scope.
fn collect_assertion_labels<'a>(
    statements: &'a [CheckedStmt],
    labels: &mut BTreeMap<&'a str, SourcePosition>,
) -> Result<(), String> {
    for stmt in statements {
        match &stmt.kind {
            CheckedStmtKind::Assert {
                label, position, ..
            } => {
                // check_module also accepts ASTs built directly by its callers.
                let duplicate = labels.insert(label, *position).is_some();
                crate::parser::validate_block_assertion_label(label, duplicate)?;
            }
            CheckedStmtKind::If { body, .. } => collect_assertion_labels(body, labels)?,
            _ => { /* Other statements introduce no assertion label. */ }
        }
    }
    Ok(())
}

/// Ports, registers and explicitly named children take precedence over
/// generated instance names and inferred reset ports.
fn fixed_hardware_names(block: &CheckedBlock) -> impl Iterator<Item = (&str, &'static str)> {
    block
        .clock
        .as_deref()
        .into_iter()
        .chain(block.reset.as_deref())
        .chain(
            block
                .params
                .iter()
                .chain(&block.output_ports)
                .map(|p| p.name.as_str()),
        )
        .map(|name| (name, "port"))
        .chain(block.statements.iter().filter_map(|s| match &s.kind {
            CheckedStmtKind::Reg { name, .. } => Some((name.as_str(), "register")),
            CheckedStmtKind::Inst {
                name,
                source_name: Some(_),
                ..
            } => Some((name.as_str(), "block instance")),
            _ => None,
        }))
}

/// Reserve the next free suffix, resuming after earlier siblings.
fn numbered_hardware_name(
    base: &str,
    suffix: &mut usize,
    occupied: &mut BTreeSet<String>,
) -> String {
    loop {
        let name = format!("{base}__{suffix}");
        *suffix += 1;
        if occupied.insert(name.clone()) {
            return name;
        }
    }
}

/// Keep all fixed hardware names when adding an inferred reset port.
fn inferred_reset_port(occupied: &BTreeSet<String>) -> String {
    if !occupied.contains("rst") {
        return "rst".into();
    }
    let mut suffix = 1;
    loop {
        let candidate = format!("rst_{suffix}");
        if !occupied.contains(candidate.as_str()) {
            return candidate;
        }
        suffix += 1;
    }
}

/// Keep private invariant outputs clear of source hardware declarations.
fn invariant_reserved_names(block: &Block) -> BTreeSet<String> {
    let mut names: BTreeSet<_> = block
        .clock
        .iter()
        .chain(&block.reset)
        .chain(block.params.iter().map(|p| &p.name))
        .cloned()
        .collect();
    let mut pending: Vec<_> = block.statements.iter().collect();
    while let Some(statement) = pending.pop() {
        match statement {
            Stmt::Reg { name, .. }
            | Stmt::Let {
                instance_name: Some(name),
                ..
            }
            | Stmt::LetPattern(LetBinding {
                instance_name: Some(name),
                ..
            })
            | Stmt::Assert { label: name, .. } => {
                names.insert(name.clone());
            }
            Stmt::If { body, .. } => pending.extend(body),
            _ => { /* Other statements introduce no names to reserve. */ }
        }
    }
    names
}

/// Controls which declarations and bindings are available in a BX body.
#[derive(Clone, Copy, Eq, PartialEq)]
enum BodyKind {
    Function,
    Block,
}

/// Separately bound elaboration work and the IR type layouts retained by
/// unrolled operations in a source body or specialization registry.
struct ExpansionBudget {
    owner: &'static str,
    elaboration: usize,
    retained_layout: usize,
}

enum ExpansionCost {
    Elaboration,
    RetainedLayout,
}

impl ExpansionBudget {
    fn new(owner: &'static str) -> Self {
        Self {
            owner,
            elaboration: 0,
            retained_layout: 0,
        }
    }

    fn charge(
        &mut self,
        cost: ExpansionCost,
        work: usize,
        diagnostic: impl fmt::Display,
    ) -> Result<(), String> {
        let total = match cost {
            ExpansionCost::Elaboration => &mut self.elaboration,
            ExpansionCost::RetainedLayout => &mut self.retained_layout,
        };
        *total = total.saturating_add(work);
        if *total > MAX_TYPE_SIZE {
            return Err(format!(
                "{diagnostic} the {} expansion limit of {MAX_TYPE_SIZE}",
                self.owner
            ));
        }
        Ok(())
    }
}

/// The callback that owns local width inference and any loops opened inside it.
#[derive(Clone, Copy)]
struct MapScope {
    id: usize,
    outer_iterations: usize,
}

/// The checked body and whether its source needs hardware, including child
/// references resolved inside structural iterations that were skipped.
struct BlockBody {
    block: CheckedBlock,
    has_block_only_behavior: bool,
}

/// Lexical values, loop elaboration, and any hardware declared in one body.
struct BodyChecker<'a, 'm> {
    /// Bindings and callee uses pending a committed check.
    binding_types: Option<BindingTypes>,
    decls: &'a Declarations<'m>,
    structs: &'a mut StructTable<'m>,
    resolver: &'a mut ImportResolver,
    /// Local names that shadow module declarations in a type annotation.
    enclosing_type_locals: Option<&'a dyn Fn(&str) -> bool>,
    /// Bindings in the signature that owns an annotation.
    signature_parameters: Option<module_constants::SignatureParameters<'a>>,
    kind: BodyKind,
    has_block_only_behavior: Cell<bool>,
    /// A clockless source block requires every hardware operation to be
    /// combinational.
    clockless_block: Option<&'m Block>,
    /// The source body owns the expansion budget even while checking a lambda
    /// with function-local rules.
    source_kind: BodyKind,
    specializations: Option<&'a mut BlockSpecializations<'m>>,
    specialization: Option<&'a BlockSpecialization<'m>>,
    function_registry: Option<&'a mut FunctionSpecializations<'m>>,
    function_spec: Option<&'a FunctionSpecialization<'m>>,
    pending_functions: Vec<PendingFunction<'m>>,
    /// Type arguments in the function's declaration scope, including partial
    /// bindings while checking a callback signature.
    function_type_bindings: Option<Bindings>,
    /// The enclosing template's signature for abstract or concrete checking.
    source_template: Option<&'a FunctionInterface>,
    /// A required value depends on an abstract callback's implementation.
    deferred_callback_declaration: bool,
    /// Bound recursive type and expression walks over programmatically supplied
    /// templates.
    template_name_depth: Option<Cell<usize>>,
    /// Use DSLX literal inference inside a local call argument or scalar match.
    dslx_value_context: bool,
    /// Keep the source operands that DSLX may demand from a lexical assertion.
    preserve_assert_inputs: bool,
    /// Evaluate constexpr builtins and parametric actuals under the current
    /// predicate's rules when they occur inside an assertion.
    dslx_constant_use: ConstantUse,
    assertion_cache: Option<TemporaryConstantBindings>,
    /// Type and specialization operands erased from the current expression.
    assert_operands: Option<Vec<TypedExpr>>,
    /// Materialize only constexpr bindings while checking an erased
    /// operand that an assertion can later replay.
    in_erased_operand: bool,
    /// Let initializers inside a match execute as DSLX bytecode even when
    /// their definitions are shared and replayed outside its evaluator.
    in_match_bytecode: bool,
    /// A selected function parametric can supply a wider type at a reference
    /// to a let whose scalar initializer contained only unsized literals.
    parametric_argument_context: bool,
    /// Bound materialized operands while inferring a callback block's data
    /// ports.
    checking_callback_inputs: bool,
    function_position: Option<usize>,
    /// The source declaration whose expression is being checked, including
    /// while elaborating its parametric defaults and specializations.
    warning_owner: Option<&'m str>,
    /// The zero intrinsic can be shadowed in the body's own source module.
    zero_binding: String,
    /// Blocks allow forward hardware references, but introduce constants in
    /// source order.
    block_position: Option<usize>,
    local_callees: BTreeSet<String>,
    /// Each visible source name denotes one complete binding.
    locals: LocalBindings,
    /// Keep the source sites alive across copying and renaming of loop bodies
    /// and match arms. Only a live declaration diagnoses an open annotation.
    open_constant_types: BTreeMap<usize, NodeLocation>,
    /// Bare dimension bindings in a struct declaration can have any integer
    /// type.
    in_struct_definition: bool,
    /// A constructor is supplying a witness before its formal signature is
    /// complete.
    probing_constructor_types: bool,
    /// DUT calls in a procedural harness have synthetic replay paths.
    test_harness: bool,
    constants: BTreeMap<String, ConstantBinding>,
    /// Earlier local functions available to a module constant initializer.
    constant_functions: Option<ConstantFunctions>,
    /// Share pure call results across register initializers without enabling
    /// helper evaluation for ordinary expressions in the block.
    reset_functions: Option<ConstantFunctions>,
    /// Bindings whose entire initializer depends only on compile-time inputs.
    constexpr_names: BTreeSet<String>,
    regs: BTreeMap<String, Type>,
    writes: BTreeSet<String>,
    /// Deferred bindings in lexical scope and whether each has a driver.
    wires: BTreeMap<String, bool>,
    /// Source expression attributed to every statement emitted by elaboration.
    origin: Option<SourceSpan>,
    function_origins: Option<&'m BodySpans>,
    /// Location of the enclosing block statement during elaboration.
    statement_span: Option<SourceSpan>,
    /// The next lexical scope is the outer function body whose statement spans
    /// were recorded. Nested scopes retain their enclosing statement's span.
    function_body_spans: Option<&'m BodySpans>,
    /// A failure from a nested function specialization, before the surrounding
    /// expression checker adds its own diagnostic context.
    specialization_error: Option<Box<CheckFailure>>,
    statements: Vec<CheckedStmt>,
    /// Child connections use declaration order until hardware names are final.
    next_instance: usize,
    /// Source spelling behind each live `$scope_N` alias. Prepared loop
    /// iterables have no binding name.
    scope_alias_names: Vec<Option<String>>,
    /// Iterables checked before a scoped seed is prepared for result inference.
    prepared_loop_iterables: BTreeMap<String, counted_for::Iteration>,
    /// First lanes prepared for type inference and consumed by map elaboration.
    prepared_map_lanes: BTreeMap<String, unroll::PreparedMapLane>,
    /// Counted bodies bind runtime loop values even outside a structural
    /// unroll.
    in_counted_body: bool,
    assertion_guards: function_assertions::AssertionGuards,
    map_scope: Option<MapScope>,
    next_map: usize,
    next_counted_loop: usize,
    /// Zero-based ordinal of each enclosing unroll, outermost first.
    iteration_path: Vec<usize>,
    expansion_budget: ExpansionBudget,
    reference_copy_work: Cell<usize>,
    constant_budgets: ConstantBudgets,
    unroll_binding_count: usize,
}

impl<'a, 'm> BodyChecker<'a, 'm> {
    /// The source body has scope zero, and callbacks receive increasing IDs.
    fn width_scope(&self) -> usize {
        self.map_scope.map_or(0, |s| s.id)
    }

    /// Make already-checked helpers available for constexpr calls.
    fn enable_constant_functions(&mut self) {
        if self.constant_functions.is_none()
            && let Some(registry) = &self.function_registry
        {
            self.constant_functions = Some(ConstantFunctions::new(Rc::clone(&registry.available)));
        }
    }

    /// Generated bodies share their registry's evaluation budget. Ordinary
    /// source bodies own independent budgets as they do for unrolling.
    fn constant_context(&mut self, register_reset: bool) -> ConstantContext<'_> {
        let charge_values = self.constant_functions.is_some() || self.function_spec.is_some();
        let functions =
            if register_reset && let Some(registry) = &self.function_registry {
                if let Some(active) = self.constant_functions.as_mut() {
                    // A constexpr builtin may have enabled ordinary calls since
                    // an earlier reset populated the block's reset cache.
                    Some(self.reset_functions.as_mut().unwrap_or(active))
                } else {
                    Some(self.reset_functions.get_or_insert_with(|| {
                        ConstantFunctions::new(Rc::clone(&registry.available))
                    }))
                }
            } else {
                self.constant_functions.as_mut()
            };
        let budgets = match (
            &mut self.function_registry,
            self.function_spec,
            &mut self.specializations,
            self.specialization,
        ) {
            (Some(registry), spec, _, _) if spec.is_some() || registry.checking_definition() => {
                &mut registry.constant_budgets
            }
            (_, _, Some(registry), Some(_)) => &mut registry.constant_budgets,
            _ => &mut self.constant_budgets,
        };
        ConstantContext {
            enums: &self.structs.enums,
            names: &mut self.constants,
            constexpr_names: &self.constexpr_names,
            check_parametric_inputs: self.resolver.has_imports()
                || self.decls.has_value_templates
                || self.decls.has_block_value_parametrics,
            statements: &self.statements,
            budgets,
            charge_values,
            functions,
            imports: self.resolver,
            temporary_bindings: self.assertion_cache.as_mut(),
            deferred_callback_declaration: Some(&mut self.deferred_callback_declaration),
        }
    }

    /// Record a constant if speculative folding has work remaining.
    fn fold_constant(
        &mut self,
        value: &TypedExpr,
        constexpr_inputs: bool,
    ) -> Option<ConstantBinding> {
        let assertion_inputs = constexpr_inputs
            && (!self.preserve_assert_inputs || !value.needs_dslx_inputs(&self.constants));
        // A block may later use this let in a register's constant initializer.
        let may_initialize_register = self.kind == BodyKind::Block;
        let preserve_assert_inputs = self.preserve_assert_inputs;
        let mut ctx = self.constant_context(/* register_reset= */ false);
        let parametric_ready = constexpr_inputs || !ctx.check_parametric_inputs;
        let deferred = ConstantBinding::Deferred(ctx.statements.len());
        // A projected wide scalar owns its limbs in the speculative cache.
        // Avoid materializing it once the remaining allowance cannot retain it.
        if !ctx.charge_values
            && repr_bits(&value.ty).is_some_and(|(_, width)| {
                width > 64 && width.div_ceil(64) > ctx.budgets.speculative
            })
        {
            return Some(deferred);
        }
        match value.fold(
            ctx.names,
            &mut ctx.budgets.speculative,
            ctx.charge_values,
            ConstantUse::Bx,
            ConstantCallees {
                local: ctx.functions.as_deref_mut(),
                imports: None,
            },
            ctx.enums,
        ) {
            Ok(Some(result)) if !ctx.charge_values => {
                // Ordinary bodies retain the result without charging other
                // straight-line intermediate values computed by the evaluator.
                if let Some(remaining) = ctx
                    .budgets
                    .speculative
                    .checked_sub(literal_copy_work(&result.value))
                {
                    ctx.budgets.speculative = remaining;
                    Some(ConstantBinding::folded(
                        result.value,
                        ctx.statements.len(),
                        parametric_ready,
                        assertion_inputs && !result.needs_dslx_replay,
                    ))
                } else {
                    Some(deferred)
                }
            }
            Ok(result) => result.map(|v| {
                ConstantBinding::folded(
                    v.value,
                    ctx.statements.len(),
                    parametric_ready,
                    assertion_inputs && !v.needs_dslx_replay,
                )
            }),
            Err(ConstantFailure::NeedsFunctions) => {
                (ctx.check_parametric_inputs || may_initialize_register || preserve_assert_inputs)
                    .then_some(ConstantBinding::DeferredCall {
                        definition: ctx.statements.len(),
                        parametric_inputs: ctx.check_parametric_inputs,
                    })
            }
            Err(_) => Some(deferred),
        }
    }

    /// Evaluate an ordinary BX compile-time value, such as a register reset.
    fn checked_constant(&mut self, value: &TypedExpr) -> Result<Option<IrValue>, String> {
        self.checked_constant_for(value, ConstantUse::Bx)
    }

    fn checked_constant_for(
        &mut self,
        value: &TypedExpr,
        usage: ConstantUse,
    ) -> Result<Option<IrValue>, String> {
        loop {
            let mut requested = None;
            let value = Self::fold_required_constant(
                self.constant_context(/* register_reset= */ false),
                value,
                usage,
                &mut requested,
            )?;
            let Some(index) = requested else {
                return Ok(value);
            };
            self.materialize_pending_function(index)?;
        }
    }

    /// Evaluate a reset with its block's pure-call cache while preserving the
    /// ordinary constant bindings used to check subsequent runtime expressions.
    fn checked_reset_constant(&mut self, value: &TypedExpr) -> Result<Option<IrValue>, String> {
        // A reset can combine several individually bounded constants. Check the
        // full value before folding it and emitting its literal in the block.
        let shape = self.structs.type_shape(&value.ty, MAX_ELABORATION_DEPTH)?;
        check_materialization_work(&value.ty, shape.value_work)?;
        let mut saved = TemporaryConstantBindings::new(self.statements.len());
        let temporary_helpers = self.constant_functions.is_none();
        let mut ctx = self.constant_context(/* register_reset= */ true);
        saved.start = if temporary_helpers {
            SaveBindingReplays::AfterHelperCall(ctx.functions.as_ref().map_or(0, |f| f.calls))
        } else {
            SaveBindingReplays::AfterResetOnlyBinding
        };
        ctx.temporary_bindings = Some(&mut saved);
        let result =
            Self::fold_required_constant(ctx, value, ConstantUse::RegisterReset, &mut None);
        saved.restore(&mut self.constants);
        result
    }

    /// Replay required lets on an explicit stack and cache which uses the
    /// evaluated definition satisfies.
    fn fold_required_constant(
        mut ctx: ConstantContext<'_>,
        value: &TypedExpr,
        value_use: ConstantUse,
        requested: &mut Option<usize>,
    ) -> Result<Option<IrValue>, String> {
        let usage = value_use.binding_use();
        let first_local = ctx
            .temporary_bindings
            .as_ref()
            .map_or(ctx.statements.len(), |scope| scope.first_local);
        let mut charge_values = ctx.charge_values;
        let mut pending: Vec<usize> = Vec::new();
        loop {
            let definition = pending.last().copied();
            let (expr, name) = if let Some(index) = definition {
                let CheckedStmtKind::Let { name, value } = &ctx.statements[index].kind else {
                    unreachable!("deferred constant refers to a checked let")
                };
                if ctx
                    .names
                    .get(name)
                    .and_then(|b| b.deferred_definition(usage, ctx.functions.is_some()))
                    != Some(index)
                {
                    pending.pop();
                    continue;
                }
                (value, Some(name))
            } else {
                (value, None)
            };
            // Scope preparation lifts subject-local initializers, including
            // tuple-pattern prerequisites, into checked lets. They still
            // execute inside the subject's bytecode. Only a reference to an
            // enclosing lexical definition crosses the bytecode boundary.
            let expr_use = if definition.is_some_and(|index| index < first_local) {
                usage
            } else {
                value_use
            };
            match expr.fold(
                ctx.names,
                &mut ctx.budgets.required,
                charge_values,
                expr_use,
                ConstantCallees {
                    local: ctx.functions.as_deref_mut(),
                    imports: Some(&mut |id, args| ctx.imports.evaluate_constant_call(id, args)),
                },
                ctx.enums,
            ) {
                Ok(result) => {
                    let Some(name) = name else {
                        return Ok(result.map(|r| r.value));
                    };
                    if let Some(result) = result {
                        let definition = definition.expect("replayed let");
                        let binding = match usage {
                            ConstantUse::Declaration | ConstantUse::MatchSubject => {
                                ConstantBinding::Known(result.value)
                            }
                            ConstantUse::Dslx => ConstantBinding::folded(
                                result.value,
                                definition,
                                true,
                                !result.needs_dslx_replay && !expr.needs_dslx_inputs(ctx.names),
                            ),
                            ConstantUse::Bx | ConstantUse::RegisterReset => {
                                ConstantBinding::folded(
                                    result.value,
                                    definition,
                                    !ctx.check_parametric_inputs
                                        || ctx.constexpr_names.contains(name),
                                    !result.needs_dslx_replay
                                        && ctx.constexpr_names.contains(name)
                                        && !expr.needs_dslx_inputs(ctx.names),
                                )
                            }
                        };
                        ctx.cache_replay(name, definition, Some(binding));
                    } else if !usage.is_bx() {
                        // The ordinary BX constant may still have a value.
                        return Ok(None);
                    } else {
                        ctx.cache_replay(name, definition.expect("replayed let"), None);
                    }
                    pending.pop();
                }
                Err(ConstantFailure::Deferred(mut earlier)) => {
                    charge_values = true;
                    expr.deferred_inputs(ctx.names, &mut earlier, usage, ctx.functions.is_some());
                    debug_assert!(
                        earlier
                            .last()
                            .is_some_and(|i| *i < definition.unwrap_or(ctx.statements.len()))
                    );
                    pending.extend(earlier.into_iter().rev());
                }
                // A later constexpr actual may replay the same definition
                // with its callees available.
                Err(ConstantFailure::NeedsFunctions) => {
                    // A speculative pass may have exhausted its budget before
                    // reaching this helper. Remember the requirement for later
                    // runtime uses of the same definition.
                    if ctx.functions.is_none()
                        && let (Some(index), Some(name)) = (definition, name)
                    {
                        ctx.cache_replay(
                            name,
                            index,
                            Some(ConstantBinding::DeferredCall {
                                definition: index,
                                // This code path replayed a previously
                                // unrestricted deferred let. Its other
                                // consumers can still replay it.
                                parametric_inputs: true,
                            }),
                        );
                    }
                    return Ok(None);
                }
                Err(ConstantFailure::PendingFunction(index)) => {
                    *requested = Some(index);
                    return Ok(None);
                }
                Err(ConstantFailure::ImportedCall(error)) => return Err(error),
                Err(ConstantFailure::NeedsImport) => unreachable!("required folds provide imports"),
                Err(ConstantFailure::InvalidEnumCast(name)) => {
                    return Err(format!(
                        "constant cast to enum '{name}' requires bits of its declared width encoding a member"
                    ));
                }
                Err(ConstantFailure::UnboundCallback) if usage != ConstantUse::Declaration => {
                    return Ok(None);
                }
                Err(ConstantFailure::UnboundCallback | ConstantFailure::DeferredCallbackValue) => {
                    if usage == ConstantUse::Declaration
                        && let (Some(index), Some(name)) = (definition, name)
                    {
                        // Replay the enclosing expression with this let marked
                        // as callback-dependent so its other eager operands
                        // still receive their constexpr checks.
                        ctx.cache_replay(name, index, Some(ConstantBinding::CallbackDependent));
                        pending.pop();
                        continue;
                    }
                    if let Some(deferred) = ctx.deferred_callback_declaration {
                        *deferred = true;
                        return Err("declaration requires a specialized callback".into());
                    }
                    return Ok(None);
                }
                Err(ConstantFailure::WorkLimit) => {
                    return Err(format!(
                        "constant evaluation exceeds the work limit of {MAX_TYPE_SIZE}"
                    ));
                }
            }
        }
    }

    /// Start an independent lexical and elaboration scope for a function or
    /// block.
    fn new(
        decls: &'a Declarations<'m>,
        resolver: &'a mut ImportResolver,
        structs: &'a mut StructTable<'m>,
        kind: BodyKind,
    ) -> Self {
        Self {
            binding_types: None,
            decls,
            structs,
            resolver,
            enclosing_type_locals: None,
            signature_parameters: None,
            kind,
            has_block_only_behavior: Cell::new(false),
            clockless_block: None,
            source_kind: kind,
            specializations: None,
            specialization: None,
            function_registry: None,
            function_spec: None,
            pending_functions: Vec::new(),
            function_type_bindings: None,
            source_template: None,
            deferred_callback_declaration: false,
            template_name_depth: None,
            dslx_value_context: false,
            preserve_assert_inputs: decls.needs_constexpr_operands,
            dslx_constant_use: ConstantUse::Dslx,
            assertion_cache: None,
            assert_operands: None,
            in_erased_operand: false,
            in_match_bytecode: false,
            parametric_argument_context: false,
            checking_callback_inputs: false,
            function_position: None,
            warning_owner: None,
            zero_binding: "zero!".into(),
            block_position: None,
            local_callees: BTreeSet::new(),
            locals: LocalBindings::default(),
            open_constant_types: BTreeMap::new(),
            in_struct_definition: false,
            probing_constructor_types: false,
            test_harness: false,
            constants: BTreeMap::new(),
            constant_functions: None,
            reset_functions: None,
            constexpr_names: BTreeSet::new(),
            regs: BTreeMap::new(),
            writes: BTreeSet::new(),
            wires: BTreeMap::new(),
            origin: None,
            statement_span: None,
            function_body_spans: None,
            function_origins: None,
            specialization_error: None,
            statements: Vec::new(),
            next_instance: 0,
            scope_alias_names: Vec::new(),
            prepared_loop_iterables: BTreeMap::new(),
            prepared_map_lanes: BTreeMap::new(),
            in_counted_body: false,
            assertion_guards: Default::default(),
            map_scope: None,
            next_map: 1,
            next_counted_loop: 0,
            iteration_path: Vec::new(),
            expansion_budget: ExpansionBudget::new(match kind {
                BodyKind::Block => "block",
                BodyKind::Function => "function",
            }),
            reference_copy_work: Cell::new(0),
            constant_budgets: ConstantBudgets::default(),
            unroll_binding_count: 0,
        }
    }

    /// Retain the callee's location if its error propagated to this body.
    /// Speculative inference may have discarded an earlier callee error.
    fn body_failure(&mut self, owner: &str, message: String) -> CheckFailure {
        if let Some(mut nested) = self.specialization_error.take()
            && message.ends_with(&nested.message)
        {
            nested.message = message;
            return *nested;
        }
        CheckFailure::in_body(owner, self.statement_span, message)
    }

    /// Make a formal's type available to later annotations and the body.
    /// Signature checking uses the input's type even when the argument is a
    /// literal.
    fn bind_data_parameter(&mut self, name: &str, ty: &Type) {
        if name != "_" {
            self.locals
                .insert(name.to_owned(), LocalBinding::data(ty.clone()));
        }
    }

    /// Resolve a data parameter in a specialized signature. The name shadows
    /// outer bindings in its own annotation and gains its type afterwards.
    fn resolve_data_parameter(
        &mut self,
        formal: &Param,
        resolve: impl FnOnce(&mut Self, &Type) -> Result<Type, String>,
    ) -> Result<Param, String> {
        if let Some(name) = formal.binding_name() {
            self.locals.reserve(name);
        }
        let ty = resolve(self, &formal.ty)?;
        self.bind_data_parameter(&formal.name, &ty);
        Ok(Param {
            location: formal.location.clone(),
            name: formal.name.clone(),
            ty,
        })
    }

    /// Bind the receiver's nominal type before any parameter or local can
    /// shadow its source name.
    fn bind_self_type(&mut self, record: &str) {
        self.locals.insert(
            "Self".into(),
            LocalBinding::alias(scope::LocalTypeAlias {
                ty: Type::Named(record.to_owned()),
                can_construct: true,
                constructor: Some(Rc::from(record)),
            }),
        );
    }

    /// Check ordered let bindings and a return expression in a pure scope.
    fn check_function(&mut self, function: &'m Function) -> Result<CheckedFunction, String> {
        self.warning_owner = Some(&function.name);
        self.zero_binding = self.decls.zero_binding(&function.name);
        self.function_position = self.decls.positions.get(function.name.as_str()).copied();
        let bound = self
            .function_spec
            .and_then(|spec| spec.value_signature.as_deref());
        let interface = match bound {
            Some(bound) => &bound.interface,
            None => &self.decls.functions[function.name.as_str()],
        };
        if let Some(bound) = bound {
            if !function.type_params.is_empty() {
                self.function_type_bindings = Some(bound.type_bindings.clone());
            }
            // Width slices and counted ranges may call earlier pure functions
            // with this specialization's compile-time values.
            self.enable_constant_functions();
            for (binding, value) in function.value_parametrics.iter().zip(&bound.values) {
                self.bind_parametric_value(&binding.name, value);
            }
        }
        self.source_template = (!interface.callback_params.is_empty()).then_some(interface);
        for (index, callback) in interface.callback_params.iter().enumerate() {
            self.locals.insert(
                callback.signature.name.clone(),
                LocalBinding::callback(Some(index)),
            );
        }
        if self.function_spec.is_some() {
            for ty in interface
                .params
                .iter()
                .map(|p| &p.ty)
                .chain([&interface.result])
            {
                let nodes = self.structs.type_shape(ty, MAX_ELABORATION_DEPTH)?.ir_nodes;
                self.charge_expansion("function signature", nodes)?;
            }
        }
        for p in &interface.params {
            self.bind_data_parameter(&p.name, &p.ty);
        }
        if let Some(record) = function.receiver_type() {
            self.bind_self_type(record);
        }
        self.check_function_body(
            function,
            &interface.params,
            &interface.result,
            /* is_test= */ false,
        )
    }

    /// Infer local bindings and check the whole lexical body against its
    /// declared result, including the implicit unit result of a test.
    fn check_function_body(
        &mut self,
        function: &'m Function,
        params: &[Param],
        result: &Type,
        is_test: bool,
    ) -> Result<CheckedFunction, String> {
        self.prepare_assertion_guards(vec![SourceNode::Expression(&function.body)]);
        let output = self.with_body_calls(|checker| {
            // Binding inference can already instantiate a struct and call
            // helpers to resolve its field types.
            let body = checker
                .infer_expression_bindings(&function.body, BindingContext::Body(Some(result)))?;
            if function.callback_params.is_empty() || checker.function_spec.is_some() {
                checker.begin_binding_types(params);
            }
            let spans = checker
                .decls
                .body_spans
                .and_then(|all| all.get(&function.name));
            checker.statement_span = spans.map(|s| s.output);
            // With no outer statements, a scope here belongs to the output
            // expression and its statements share the enclosing output span.
            checker.function_origins = function
                .source
                .as_ref()
                .map(|(_, s)| s)
                .filter(|s| !s.statements.is_empty());
            checker.function_body_spans = spans.filter(|s| !s.statements.is_empty());
            checker.origin = function.source.as_ref().map(|(_, s)| s.output);
            checker
                .scoped_result(&body, Some(result), false)
                .map_err(|e| {
                    if is_test {
                        // The test runner reports the position of the failing
                        // statement.
                        e
                    } else {
                        format!("result: {e}")
                    }
                })
        })?;
        self.finish_binding_types(&function.name);
        let mut bindings = self.take_pure_bindings(0);
        let has_assertions = function_assertions::order_assertions(&function.body, &mut bindings);
        Ok(CheckedFunction {
            has_assertions,
            source: function.source.as_ref().map(|(f, _)| f.clone()),
            output_origin: function.source.as_ref().map(|(_, s)| s.output),
            name: self
                .function_spec
                .map_or(&function.name, |s| &s.name)
                .clone(),
            public: self.function_spec.is_none() && function.public,
            params: params.to_vec(),
            result: result.clone(),
            bindings,
            output,
        })
    }

    /// Check dataflow and elaborate the hardware in one block body.
    fn check_block(
        decls: &'a Declarations<'m>,
        definition: BlockDefinition<'a, 'm>,
        resolver: &'a mut ImportResolver,
        structs: &'a mut StructTable<'m>,
        specializations: &'a mut BlockSpecializations<'m>,
        function_registry: &'a mut FunctionSpecializations<'m>,
    ) -> Result<BlockBody, CheckFailure> {
        let (block, interface, specialization, invariant) = match definition {
            BlockDefinition::Concrete(block, interface) => (block, interface, None, None),
            BlockDefinition::Invariant(property, interface) => {
                (&property.block, interface, None, Some(property))
            }
            BlockDefinition::Specialized(spec) => (spec.block, &spec.interface, Some(spec), None),
        };
        let stages = if specialization.is_some() {
            decls.templates[block.name.as_str()].stages.clone()
        } else {
            decls.module_dimensions(&block.name).block_stages(block)?
        };
        if let Some(OutputCycles::ByPort(expected)) = &stages.output {
            let mut remaining = if invariant.is_some() {
                BTreeSet::from(["out".to_owned()])
            } else {
                interface.outputs.iter().map(|p| p.name.clone()).collect()
            };
            for port in expected.keys() {
                if !remaining.remove(port) {
                    return Err(format!("unknown output port '{port}' in cycle annotation").into());
                }
            }
            if let Some(port) = remaining.first() {
                return Err(format!("missing cycle annotation for output port '{port}'").into());
            }
        }
        let mut c = Self::new(decls, resolver, structs, BodyKind::Block);
        c.zero_binding = decls.zero_binding(&block.name);
        c.warning_owner = Some(&block.name);
        c.block_position = decls.positions.get(block.name.as_str()).copied();
        c.specializations = Some(specializations);
        c.specialization = specialization;
        if let Some(spec) = specialization {
            for (index, callback) in spec.callbacks.iter().enumerate() {
                c.locals.insert(
                    callback.signature.name.clone(),
                    LocalBinding::callback(Some(index)),
                );
            }
        }
        c.function_registry = Some(function_registry);
        if let Some(spec) = specialization
            && !spec.parametric_values.is_empty()
        {
            // Structural bounds can call a local pure helper on the bound
            // values.
            c.enable_constant_functions();
            for (formal, value) in block
                .value_parametrics
                .iter()
                .zip(spec.parametric_values.iter())
            {
                c.bind_parametric_value(&formal.name, value);
            }
        }
        if let Some(clock) = &block.clock {
            c.locals.declare(clock)?;
        } else {
            c.clockless_block = Some(block);
        }
        if let Some(rst) = &block.reset {
            c.bind_data_parameter(rst, &Type::Bool);
        }
        for p in &interface.params {
            c.bind_data_parameter(&p.name, &p.ty);
        }
        // An invariant returns one Boolean before the prover's lemma tuple is
        // built.
        let result = if invariant.is_some() {
            &interface.outputs[0].ty
        } else {
            &interface.result
        };
        if decls.has_asserting_helpers {
            let mut roots = vec![SourceNode::Expression(&block.output)];
            roots.extend(block.statements.iter().map(SourceNode::Statement));
            c.prepare_assertion_guards(roots);
        }
        let body = c
            .infer_block_bindings(block, result)
            .map_err(|e| c.body_failure(&block.name, e))?;
        c.begin_binding_types(&interface.params);
        let origins = block
            .source
            .as_ref()
            .and_then(|source| source.origins.as_ref());
        c.body(
            block,
            &body.statements,
            false,
            origins.map_or(&[], |o| o.statements.as_slice()),
        )
        .map_err(|e| c.body_failure(&block.name, e))?;
        let undriven = |name: &str, message: String| {
            let span = decls
                .body_spans
                .and_then(|all| all.get(&block.name))
                .and_then(|spans| {
                    block
                        .statements
                        .iter()
                        .zip(&spans.statements)
                        .find_map(|(stmt, span)| {
                            let declared = match stmt {
                                Stmt::Wire { name: binding, .. } => &binding.name,
                                Stmt::Reg { name, .. } => name,
                                _ => return None,
                            };
                            (declared == name).then_some(*span)
                        })
                });
            CheckFailure::in_body(&block.name, span, message)
        };
        for (name, driven) in &c.wires {
            if !driven {
                return Err(undriven(name, format!("wire '{name}' has no driver")));
            }
        }
        for reg in c.regs.keys() {
            if !c.writes.contains(reg) {
                return Err(undriven(reg, format!("register '{reg}' has no update")));
            }
        }
        c.statement_span = decls
            .body_spans
            .and_then(|all| all.get(&block.name))
            .map(|s| s.output)
            .or_else(|| block.source.as_ref().map(|source| source.output));
        c.origin = origins.map(|o| o.output);
        let main = c
            .scoped_result(&body.output, Some(result), true)
            .map_err(|e| c.body_failure(&block.name, format!("result: {e}")))?;
        let output = if let Some(property) = invariant {
            // Field 0 is the returned predicate. Each #[lemma] gets the next
            // field in declaration order so the prover can sample it by index.
            let mut observations = vec![main];
            for index in 0..property.lemmas.len() {
                let value = Expr::Name(InvariantLemma::observation_name(index));
                observations.push(c.expr(&value, Some(&Type::Bool))?);
            }
            TypedExpr {
                ty: interface.result.clone(),
                kind: K::Tuple(observations),
            }
        } else {
            main
        };
        c.finish_binding_types(&block.name);
        let has_block_only_behavior = c.has_block_only_behavior.get();
        let block = CheckedBlock {
            param_origins: origins.map_or_else(Vec::new, |o| o.params.clone()),
            output_origin: origins.map(|o| o.output),
            name: specialization.map_or(&block.name, |s| &s.name).clone(),
            source_name: block.name.clone(),
            source: block.source.as_ref().map(|source| source.file.clone()),
            public: specialization.is_none() && block.public,
            clock: block.clock.clone(),
            reset: block.reset.clone(),
            params: interface.params.clone(),
            input_cycles: stages.inputs,
            result: interface.result.clone(),
            output_ports: interface.outputs.clone(),
            output_cycles: stages.output,
            validity: validity::check(block, interface, &c.regs, c.structs)?,
            is_invariant: invariant.is_some(),
            sampled_checks: BTreeMap::new(),
            statements: c.statements,
            output,
        };
        Ok(BlockBody {
            block,
            has_block_only_behavior,
        })
    }

    /// Inferred type arguments in the current block or pure function.
    fn type_bindings(&self) -> Option<&Bindings> {
        self.function_type_bindings
            .as_ref()
            .or_else(|| self.specialization.map(|s| &s.bindings))
    }

    /// Resolve a source annotation and register its concrete fields.
    fn source_type(&mut self, source: &Type) -> Result<Type, String> {
        self.source_type_with_shape(source).map(|(ty, _)| ty)
    }

    /// Retain the validated layout when a specialization needs to budget its
    /// concrete type.
    fn source_type_with_shape(&mut self, source: &Type) -> Result<(Type, TypeShape), String> {
        self.decls
            .check_type_visibility(source, self.function_position, |name| {
                self.locals.alias(name).is_some()
                    || self.type_bindings().is_some_and(|b| b.declares(name))
            })?;
        let ty = self.concrete_annotation(source)?;
        self.structs.update_imports(self.resolver)?;
        let shape = self.structs.type_shape(&ty, MAX_ELABORATION_DEPTH)?;
        Ok((ty, shape))
    }

    /// Instantiate a type from a resolved block signature at a call site.
    fn bound_block_type(
        &mut self,
        owner: &str,
        ty: &Type,
        bindings: &Bindings,
    ) -> Result<Type, String> {
        let ty = bindings.concrete_type(ty)?;
        self.with_type_resolver(|types, dimensions, _| {
            types.materialize_type_applications(
                ty,
                Some(bindings),
                dimensions.decls.module_dimensions(owner),
                MAX_ELABORATION_DEPTH,
            )
        })
    }

    /// Borrow the module type resolver alongside this body's lexical scope and
    /// bindings.
    fn with_type_resolver(
        &mut self,
        resolve: impl FnOnce(
            &mut TypeResolver<'_, 'm>,
            ModuleDimensions<'_, 'm>,
            Option<&Bindings>,
        ) -> Result<Type, String>,
    ) -> Result<Type, String> {
        let dimensions = self.decls.dimensions_at(
            self.function_position.or(self.block_position),
            &self.zero_binding,
            self.warning_owner,
        );
        let bindings = self
            .function_type_bindings
            .as_ref()
            .or_else(|| self.specialization.map(|s| &s.bindings));
        let mut types = TypeResolver {
            resolver: self.resolver,
            structs: self.structs,
            functions: self.function_registry.as_deref_mut(),
        };
        resolve(&mut types, dimensions, bindings)
    }

    /// Elaborate a call to static hardware, then assemble its outputs into a BX
    /// value.
    fn block_call(
        &mut self,
        source_name: Option<&str>,
        target: &str,
        parametrics: &[Expr],
        args: &[Expr],
        expected: Option<&Type>,
    ) -> Result<TypedExpr, String> {
        let positions = self.check_block_call_signature(
            target,
            &parametrics
                .iter()
                .map(|p| self.is_type_actual(p))
                .collect::<Vec<_>>(),
        )?;
        let name = if let Some(explicit) = source_name {
            let mut name = explicit.to_owned();
            for ordinal in &self.iteration_path {
                name.push_str(&format!("_{ordinal}"));
            }
            name
        } else if self.test_harness {
            // Generic input checking can emit lets, so take the call's
            // original statement index before checking its arguments.
            format!("bx_inst_{}", self.statements.len())
        } else {
            // Use the local declaration name before specialization or linking.
            library_item(target)
                .map_or(target, |(_, member)| member)
                .to_owned()
        };
        let mut prepared = None;
        let spec;
        let template = self.decls.templates.get(target);
        let (symbol, child) = if let Some(template) = template {
            let call = self.generic_inputs(template, args, parametrics, &positions, expected)?;
            spec = call.specialization;
            prepared = Some(call.inputs.into_iter());
            (spec.name.as_str(), &spec.interface)
        } else {
            (target, &self.decls.blocks[target])
        };
        // Charge for each instance's ports, including calls that use defaults.
        if self.replaying_body()
            || template.is_some_and(|t| !t.value_types.is_empty() || !t.callback_params.is_empty())
        {
            self.charge_expansion("child block wiring", child.port_type_nodes)?;
        }
        self.has_block_only_behavior.set(true);
        if let Some(ty) = expected
            && !compatible(ty, &child.result)
        {
            return Err(format!("expected {ty}, got {}", child.result));
        }
        if args.len() != child.params.len() {
            return Err(format!(
                "block '{target}' expects {} data arguments, got {}",
                child.params.len(),
                args.len()
            ));
        }
        let instance = self.next_instance;
        self.next_instance += 1;
        self.push_statement(CheckedStmtKind::Inst {
            name,
            source_name: source_name.map(str::to_owned),
            source_replica_index: (source_name.is_some() && !self.iteration_path.is_empty())
                .then(|| self.iteration_path.clone()),
            block: symbol.to_owned(),
        });
        for (arg, param) in args.iter().zip(&child.params) {
            let value = match &mut prepared {
                Some(values) => values.next().expect("one checked value per generic input"),
                None => {
                    let value = if self.dslx_value_context {
                        self.dslx_argument(arg, &param.ty)
                    } else {
                        self.expr(arg, Some(&param.ty))
                    };
                    value.map_err(|e| {
                        format!("input '{}', call to block '{target}': {e}", param.name)
                    })?
                }
            };
            self.push_statement(CheckedStmtKind::Connect {
                instance,
                port: param.name.clone(),
                value,
                span: self.statement_span,
            });
        }
        let mut outputs = child.outputs.iter().map(|port| TypedExpr {
            ty: port.ty.clone(),
            kind: K::InstanceOutput {
                instance,
                port: port.name.clone(),
            },
        });
        match child.result {
            Type::ParametricBits { .. }
            | Type::ParametricArray { .. }
            | Type::TypeApplied { .. }
            | Type::MixedApplied { .. } => Err("unresolved block result dimension".into()),
            Type::Tuple(_)
            | Type::Named(_)
            | Type::Applied { .. }
            | Type::ParametricStruct { .. } => Ok(TypedExpr {
                ty: child.result.clone(),
                kind: K::Tuple(outputs.collect()),
            }),
            Type::Bool | Type::Bits { .. } | Type::Enum { .. } | Type::Array { .. } => Ok(outputs
                .next()
                .expect("scalar and array interfaces have one output")),
        }
    }

    /// Validate the child's clock and parametric arguments, including when a
    /// skipped structural loop only checks names.
    fn check_block_call_signature(
        &self,
        target: &str,
        type_actuals: &[bool],
    ) -> Result<Vec<Option<usize>>, String> {
        if let Some(parent) = self.clockless_block
            && matches!(
                self.decls.bindings.get(target),
                Some(ModuleBinding::Block { clocked: true })
            )
        {
            return Err(self.clock_error(
                parent,
                format!("clockless block cannot call clocked block '{target}'; add `clk` to the parent signature"),
            ));
        }
        if let Some(template) = self.decls.templates.get(target) {
            return template.actual_positions(type_actuals);
        } else if !type_actuals.is_empty() {
            return Err(format!(
                "block '{target}' expects 0 callable arguments, got {}",
                type_actuals.len()
            ));
        }
        Ok(Vec::new())
    }

    /// Point to the BX statement that needs a clock when source spans are
    /// available.
    fn clock_error(&self, block: &Block, message: String) -> String {
        if let Some(source) = &block.source
            && let Some(span) = self.statement_span
            && source.file.text.is_char_boundary(span.start)
        {
            let diagnostic = crate::parser::diagnostic(&source.file.text, span.start, &message);
            if let Some(path) = &source.file.path {
                return format!("{}:{diagnostic}", path.display());
            }
            return diagnostic;
        }
        message
    }

    /// A type binder shadows a module member or import in callee position.
    fn reject_type_parameter_value(&self, name: &str) -> Result<(), String> {
        self.type_bindings()
            .map_or(Ok(()), |bindings| bindings.reject_value(name))
    }

    /// A child call may emit an instance, connections and a binding. Each
    /// carries the current initializer's source span when it is emitted.
    fn push_statement(&mut self, kind: CheckedStmtKind) {
        self.statements.push(CheckedStmt {
            origin: self.origin,
            kind,
        });
    }

    /// Check the driver against the wire type, retaining its source spelling
    /// even when unrolling gives the connection a distinct internal name.
    fn wire_driver(
        &mut self,
        name: String,
        source_name: &str,
        ty: &Type,
        value: &Expr,
    ) -> Result<CheckedStmtKind, String> {
        let value = self
            .expr(value, Some(ty))
            .map_err(|e| format!("driver of wire '{source_name}': {e}"))?;
        Ok(CheckedStmtKind::DriveWire {
            name,
            source_name: source_name.to_owned(),
            value,
            span: self.statement_span,
        })
    }

    /// Check statements in lexical order, preserving a single expression per
    /// guard.
    fn body(
        &mut self,
        block: &Block,
        statements: &[Stmt],
        conditional: bool,
        origins: &[StatementOrigin],
    ) -> Result<(), String> {
        let mut locals = Vec::new();
        let lexical_bindings = self.locals.mark();
        let enclosing_origin = self.origin;
        for (index, stmt) in statements.iter().enumerate() {
            let origin = origins.get(index);
            let span = origin.map(|o| o.location);
            self.origin = span;
            if !conditional {
                self.statement_span = self
                    .decls
                    .body_spans
                    .and_then(|all| all.get(&block.name))
                    .and_then(|s| s.statements.get(index))
                    .copied()
                    .or_else(|| {
                        block
                            .source
                            .as_ref()
                            .and_then(|source| source.statements.get(index))
                            .copied()
                    });
            }
            let checked = match stmt {
                Stmt::Assert {
                    predicate,
                    label,
                    position,
                } => {
                    let predicate = self.expr(predicate, Some(&Type::Bool)).map_err(|err| {
                        format!(
                            "{}:{}: assert! predicate: {err}",
                            position.line, position.column
                        )
                    })?;
                    self.has_block_only_behavior.set(true);
                    CheckedStmtKind::Assert {
                        predicate,
                        position: *position,
                        label: label.clone(),
                    }
                }
                Stmt::ConstAssert(assertion) => {
                    if conditional {
                        return Err(format!(
                            "{}:{}: const_assert! requires the top level of a block body",
                            assertion.position.line, assertion.position.column
                        ));
                    }
                    self.check_const_assert(assertion, /* module_scope= */ false)?;
                    continue;
                }
                Stmt::Reg { name, ty, reset } => {
                    self.has_block_only_behavior.set(true);
                    if block.clock.is_none() {
                        return Err(self.clock_error(block, format!(
                            "clockless block cannot declare register '{name}'; add `clk` to the block signature"
                        )));
                    }
                    if conditional {
                        return Err(format!("conditional declaration of register '{name}'"));
                    }
                    let ty = self.source_type(ty)?;
                    self.locals.declare(name)?;
                    let reset = match reset {
                        None => None,
                        Some(expr) => {
                            let prior_callees = self.callee_specialization_count();
                            let value = self
                                .without_runtime_assertions(|c| c.expr(expr, Some(&ty)))
                                .map_err(|e| format!("reset of register '{name}': {e}"))?;
                            if self.callee_specialization_count() > prior_callees {
                                self.decls.constexpr_instantiated_callee.set(true);
                            }
                            // A reset may call a pure BX factory specialized
                            // while checking this initializer.
                            Some(self.checked_reset_constant(&value)?.ok_or_else(|| {
                                format!(
                                    "reset of register '{name}' must be a compile-time constant"
                                )
                            })?)
                        }
                    };
                    self.regs.insert(name.clone(), ty.clone());
                    self.locals
                        .insert(name.clone(), LocalBinding::data(ty.clone()));
                    CheckedStmtKind::Reg {
                        name: name.clone(),
                        ir_name: None,
                        ty: ty.clone(),
                        reset,
                    }
                }
                Stmt::Wire { name: binding, ty } => {
                    let name = &binding.name;
                    if conditional {
                        return Err(format!("conditional declaration of wire '{name}'"));
                    }
                    let ty = self.source_type(ty)?;
                    self.locals.declare(name)?;
                    self.locals
                        .insert(name.clone(), LocalBinding::data(ty.clone()));
                    self.record_binding(binding, &ty);
                    self.wires.insert(name.clone(), false);
                    CheckedStmtKind::Wire {
                        name: name.clone(),
                        ty,
                    }
                }
                Stmt::DriveWire { name, value } => {
                    if conditional {
                        return Err(format!("conditional driver for wire '{name}'"));
                    }
                    record_wire_driver(&mut self.wires, name)?;
                    let ty = self
                        .locals
                        .get(name)
                        .and_then(LocalBinding::data_type)
                        .expect("wire type")
                        .clone();
                    self.wire_driver(name.clone(), name, &ty, value)?
                }
                Stmt::Let {
                    name: binding,
                    ty,
                    value: initializer,
                    instance_name,
                } => {
                    let name = &binding.name;
                    // A callback has no prior data producer, so an
                    // unconditional let can introduce one. A conditional shadow
                    // must still restore the callback when the branch ends.
                    if self
                        .locals
                        .get(name)
                        .is_some_and(|b| conditional || !b.is_callback())
                    {
                        if self.is_fixed_block_name(block, name) {
                            return Err(format!("duplicate name '{name}'"));
                        }
                        let init = self
                            .block_initializer(
                                ty.as_ref(),
                                initializer,
                                !conditional,
                                instance_name.as_deref(),
                            )
                            .map_err(|e| format!("let '{name}': {e}"))?;
                        let value = self.share_scoped_value(init.value);
                        self.bind_scoped_let(binding, value, init.widths);
                        if !conditional {
                            self.locals.commit(lexical_bindings);
                        }
                        continue;
                    }
                    if conditional {
                        locals.push(name);
                    }
                    self.check_let(
                        binding,
                        ty.as_ref(),
                        initializer,
                        !conditional,
                        instance_name.as_deref(),
                    )?
                }
                Stmt::LetPattern(binding) => {
                    let init = self.pattern_initializer(binding, !conditional)?;
                    let mut collision = None;
                    binding.pattern.visit_names(&mut |name| {
                        if self.is_fixed_block_name(block, name) {
                            collision = Some(name.to_owned());
                        }
                    });
                    if let Some(name) = collision {
                        return Err(format!("duplicate name '{name}'"));
                    }
                    self.bind_pattern(&binding.pattern, init.value, init.widths)?;
                    if !conditional {
                        // A top-level rebinding stays visible in the block
                        // result.
                        self.locals.commit(lexical_bindings);
                    }
                    continue;
                }
                Stmt::Write { name, value } => {
                    if self.wires.contains_key(name) {
                        return Err(format!("wire '{name}' must be driven with '='"));
                    }
                    let ty = self
                        .regs
                        .get(name)
                        .ok_or_else(|| format!("'{name}' is not a declared register"))?
                        .clone();
                    let value = self
                        .expr(value, Some(&ty))
                        .map_err(|e| format!("update of '{name}': {e}"))?;
                    if !self.writes.insert(name.clone()) {
                        return Err(format!("multiple updates to register '{name}'"));
                    }
                    CheckedStmtKind::Write {
                        name: name.clone(),
                        value,
                    }
                }
                Stmt::If { condition, body } => {
                    let condition = self
                        .expr(condition, Some(&Type::Bool))
                        .map_err(|e| format!("write guard: {e}"))?;
                    let start = self.statements.len();
                    self.body(block, body, true, origin.map_or(&[], |o| o.body.as_slice()))?;
                    CheckedStmtKind::If {
                        condition,
                        body: self.statements.split_off(start),
                    }
                }
            };
            self.push_statement(checked);
        }
        self.origin = enclosing_origin;
        self.locals.restore(lexical_bindings);
        for name in locals {
            self.locals.remove(name);
            self.constants.remove(name);
            self.constexpr_names.remove(name);
        }
        Ok(())
    }

    /// Clock, reset, register, and deferred-wire names denote hardware in the
    /// block.
    fn is_fixed_block_name(&self, block: &Block, name: &str) -> bool {
        block.clock.as_deref() == Some(name)
            || block.reset.as_deref() == Some(name)
            || self.regs.contains_key(name)
            || self.wires.contains_key(name)
    }

    /// Resolve an initializer against the previous scope before installing
    /// its type, inferred widths, and any compile-time value.
    fn check_let(
        &mut self,
        binding: &BindingName,
        annotation: Option<&Type>,
        initializer: &Expr,
        structural: bool,
        instance_name: Option<&str>,
    ) -> Result<CheckedStmtKind, String> {
        let name = binding.name.as_str();
        let scope::BindingInitializer { value, widths } = self
            .block_initializer(annotation, initializer, structural, instance_name)
            .map_err(|e| format!("let '{name}': {e}"))?;
        let constexpr = value.has_constant_inputs(&self.constexpr_names);
        let constant = self.fold_constant(&value, constexpr);
        self.locals.declare(name)?;
        self.record_binding(binding, &value.ty);
        let mut local = LocalBinding::data(value.ty.clone());
        if constexpr {
            self.constexpr_names.insert(name.to_owned());
        }
        if let Some(v) = constant {
            self.constants.insert(name.to_owned(), v);
        }
        if let Some(mut widths) = widths {
            widths.bind_in_scope(self.width_scope());
            local.widths = Some(widths);
        }
        self.locals.insert(name.to_owned(), local);
        Ok(CheckedStmtKind::Let {
            name: name.to_owned(),
            value,
        })
    }

    /// Elaborate a destructured statement's initializer before installing any
    /// of its names. An unconditional direct block call creates one instance.
    fn pattern_initializer(
        &mut self,
        binding: &LetBinding,
        structural: bool,
    ) -> Result<scope::BindingInitializer, String> {
        self.with_let_initializer(&binding.value, structural, |checker, expr, structural| {
            checker.let_binding_initializer(
                binding,
                expr,
                structural,
                None,
                |checker, expr, ty, structural| {
                    checker.let_value(expr, ty, structural, binding.instance_name.as_deref())
                },
            )
        })
    }

    /// Check a block or unrolled let before entering its source names.
    fn block_initializer(
        &mut self,
        annotation: Option<&Type>,
        initializer: &Expr,
        structural: bool,
        instance_name: Option<&str>,
    ) -> Result<scope::BindingInitializer, String> {
        self.with_let_initializer(initializer, structural, |checker, expr, structural| {
            checker.annotated_binding_initializer(expr, annotation, |checker, expr, ty| {
                checker.let_value(expr, ty, structural, instance_name)
            })
        })
    }

    /// Select direct child calls before value preparation removes lexical
    /// scopes.
    fn with_let_initializer<T>(
        &mut self,
        initializer: &Expr,
        structural: bool,
        check: impl FnOnce(&mut Self, &Expr, bool) -> Result<T, String>,
    ) -> Result<T, String> {
        if !structural {
            return check(self, initializer, false);
        }
        let value = self.selected_const_if_value(initializer)?;
        if let Expr::ConstMatch { subject, arms } = value {
            return self
                .with_scope_aliases(|checker| checker.with_structural_match(subject, arms, check));
        }
        let structural = match value {
            Expr::Scope { .. } => false,
            // Child-producing loops must themselves occupy a structural site.
            Expr::UnrollFor(_) => matches!(initializer, Expr::UnrollFor(_)),
            Expr::UnrollMap(_) => matches!(initializer, Expr::UnrollMap(_)),
            _ => true,
        };
        check(self, value, structural)
    }

    /// Keep pattern bindings alive through child specialization or value
    /// checking.
    fn with_structural_match<T>(
        &mut self,
        subject: &Expr,
        arms: &[MatchArm],
        check: impl FnOnce(&mut Self, &Expr, bool) -> Result<T, String>,
    ) -> Result<T, String> {
        let arm = self.const_match_arm(subject, arms)?;
        let value = self.selected_const_if_value(&arm)?;
        if let Expr::ConstMatch { subject, arms } = value {
            return stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
                self.with_structural_match(subject, arms, check)
            });
        }
        if self.direct_block_call(value).is_some() {
            return self.with_dslx_value_context(|checker| check(checker, value, true));
        }
        // A value arm retains DSLX literal inference. It cannot introduce a
        // child hidden by an ordinary scope, aggregate, or loop.
        let value = Expr::SelectedMatchArm(Box::new(value.clone()));
        check(self, &value, false)
    }

    /// Propagate expected types to literals, aggregate members, and pure call
    /// arguments.
    fn expr(&mut self, expr: &Expr, expected: Option<&Type>) -> Result<TypedExpr, String> {
        if expected.is_some() {
            return self.expr_in_group(expr, expected);
        }
        if crate::infer_literal::has_scalar_match_result(expr) {
            // Check the inferred group while arm-local aliases still retain
            // their literal widths, including in block initializers.
            return self.with_dslx_value_context(|checker| {
                checker.with_prepared_value(expr, Self::inferred_group_result)
            });
        }
        self.inferred_group_result(expr)
    }

    /// Validate a self-determined result after elaborating its concrete type.
    fn inferred_group_result(&mut self, expr: &Expr) -> Result<TypedExpr, String> {
        let value = self.expr_in_group(expr, None)?;
        check_result_width(&[expr], &value.ty, self.dslx_widths(), &|| {
            self.zero_calls_function()
        })?;
        Ok(value)
    }

    /// Preserve an effectful call even if its enclosing value is discarded
    /// or folds to a constant.
    fn generated_expr(&mut self, value: TypedExpr) -> Result<TypedExpr, String> {
        self.charge_generated_layout(&value)?;
        if self.assertion_guards.enabled() && value.kind.has_assertions() {
            return Ok(self.share_scoped_value(value));
        }
        Ok(value)
    }

    /// Account for the IR layout generated in each unrolled iteration.
    /// Existing wires share their descriptors.
    fn charge_generated_layout(&mut self, value: &TypedExpr) -> Result<(), String> {
        if self.iteration_path.is_empty() || repr_bits(&value.ty).is_some() {
            return Ok(());
        }
        let select_inputs = match &value.kind {
            K::Name(_) | K::InstanceOutput { .. } | K::Sequence { .. } | K::Literal(_) => {
                // Names forward wires, sequences forward their checked result,
                // and literal materialization already charges concrete values.
                return Ok(());
            }
            // The call's elaboration charge includes its return type.
            K::Call { .. } | K::AssertCall(_) | K::ImportedCall { .. } => return Ok(()),
            K::If {
                then_value,
                else_value,
                ..
            } => Some(unrolled_select_inputs(
                [then_value.as_ref(), else_value.as_ref()].into_iter(),
            )),
            K::Match { arms, .. } => Some(unrolled_select_inputs(
                arms.iter()
                    .filter(|arm| !arm.patterns.is_empty())
                    .map(|arm| &arm.value),
            )),
            K::For(fold) if fold.trip_count == 0 => return Ok(()),
            _ => None,
        };
        if select_inputs == Some(0) {
            // Lowering forwards the default when every case is the same wire.
            return Ok(());
        }
        let shape = self.structs.type_shape(&value.ty, MAX_ELABORATION_DEPTH)?;
        let projections = select_inputs.map_or(0, |count| {
            // Each input arm projects its tuple fields. Each recursively
            // selected field also owns its result type.
            shape
                .projected_type_nodes
                .saturating_mul(count.saturating_add(1))
        });
        self.expansion_budget().charge(
            ExpansionCost::RetainedLayout,
            shape.ir_nodes.saturating_add(projections),
            "unrolled expression exceeds",
        )
    }

    /// Check one member of a group of expressions that share their result
    /// type. The enclosing group checks its complete prefix of unsized
    /// literals.
    fn expr_in_group(&mut self, expr: &Expr, expected: Option<&Type>) -> Result<TypedExpr, String> {
        // Guard checking can already occupy much of the caller's stack when
        // the expression starts. Check available space on each descent.
        stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
            self.with_assert_operands(|checker| {
                // A projection may use the widths of lexical aliases in
                // its subject until the final result-type check.
                if expected.is_some() && matches!(expr, Expr::Index { .. } | Expr::Field { .. }) {
                    checker.with_prepared_value(expr, |checker, expr| {
                        checker.check_group_member(expr, expected)
                    })
                } else {
                    checker.check_group_member(expr, expected)
                }
            })
        })
    }

    /// Dispatch an expression once its recursive frame has sufficient stack
    /// space.
    fn check_group_member(
        &mut self,
        expr: &Expr,
        expected: Option<&Type>,
    ) -> Result<TypedExpr, String> {
        // Keep the recursive dispatch frame small for expressions at the depth
        // limit.
        let (ty, kind) = match expr {
            Expr::Scope { statements, result } => {
                return self.value_scope(statements, result, expected);
            }
            Expr::UnrollFor(fold) => {
                return self.unroll(fold, CarryContext::Expected(expected), false);
            }
            Expr::UnrollMap(map) => return self.unroll_map(map, expected, false),
            Expr::SelectedOperand(value) => return self.scoped_result(value, expected, false),
            Expr::SelectedMatchArm(value) => {
                return self.with_dslx_value_context(|checker| {
                    checker.scoped_result(value, expected, false)
                });
            }
            Expr::For(fold) => {
                return self.with_dslx_value_context(|checker| {
                    checker.counted_for(fold, CarryContext::Expected(expected))
                });
            }
            Expr::Map(map) => self.with_dslx_value_context(|checker| checker.map_lambda(map)),
            Expr::NamedMap {
                target,
                iterable,
                callback,
                parametrics,
                ..
            } => self.with_dslx_value_context(|checker| {
                checker.named_range_map(expr, target, iterable, callback, parametrics)
            }),
            Expr::Name(name) => self.named_value(name),
            Expr::Bool(value) => Ok((Type::Bool, K::Literal(IrValue::bool(*value)))),
            Expr::ByteString(bytes) => builtin_types::byte_string(bytes),
            Expr::TypeBuiltin { name, types, args } => self.type_builtin(name, types, args),
            Expr::TypeArgument(ty) => return Err(format!("expected a value, got type '{ty}'")),
            Expr::Zero { ty, .. } => self.zero_value(expr, ty),
            Expr::Literal { ty, text } => self.bit_literal(ty.as_ref(), text, expected),
            Expr::Tuple(items) => self.tuple_literal(items, expected),
            Expr::Range {
                start,
                limit,
                inclusive,
            } => {
                let array = match expected {
                    Some(Type::Array { element, size }) => {
                        self.range_value(start, limit, *inclusive, Some(element), Some(*size))?
                    }
                    None => self.range_value(start, limit, *inclusive, None, None)?,
                    Some(other) => return Err(format!("expected {other}, got an array")),
                };
                Ok((array.ty, array.kind))
            }
            Expr::Array(items) => self.array_literal(items, expected, false),
            Expr::ArrayLiteral {
                annotation,
                members,
                has_ellipsis,
            } => {
                let ty = annotation
                    .as_ref()
                    .map(|ty| self.source_type(ty))
                    .transpose()?;
                let (inferred, kind) =
                    self.array_literal(members, ty.as_ref().or(expected), *has_ellipsis)?;
                Ok((ty.unwrap_or(inferred), kind))
            }
            Expr::Index { value, index } => self.array_index(value, index),
            Expr::StaticSlice {
                value,
                start,
                limit,
            } => self.static_slice(value, start.as_deref(), limit.as_deref()),
            Expr::WidthSlice {
                value,
                start,
                width,
            } => self.width_slice(value, start, width),
            Expr::Struct { .. }
            | Expr::AppliedStruct { .. }
            | Expr::ParametricStruct { .. }
            | Expr::TypeAppliedStruct { .. }
            | Expr::MixedAppliedStruct { .. } => {
                let literal = expr.struct_literal().expect("struct literal");
                let args;
                let application = if matches!(literal.args, StructLiteralArgs::Omitted) {
                    StructApplication::Named(literal.name)
                } else {
                    args = self.struct_prefix(literal.name, literal.args)?;
                    StructApplication::Applied(literal.name, &args)
                };
                self.with_prepared_value(expr, |checker, expr| {
                    let literal = expr.struct_literal().expect("prepared struct constructor");
                    checker.struct_literal(application, literal.fields, literal.base, expected)
                })
            }
            Expr::Field { value, name } => self.project_field(value, name),
            Expr::MethodCall { name, args, .. } => self.method_call(name, args),
            Expr::Call { name, args, .. }
            | Expr::ParametricCall { name, args, .. }
            | Expr::MapBeforeUse { name, args, .. } => {
                self.function_call(expr, name, args, expected)
            }
            Expr::Match { subject, arms } if arms.iter().any(MatchArm::has_bindings) => {
                return self.with_dslx_value_context(|checker| {
                    checker.with_scope_aliases(|checker| {
                        let value = checker.prepare_bound_match(subject, arms)?;
                        checker.expr_in_group(&value, expected)
                    })
                });
            }
            Expr::Match { subject, arms } => self.with_dslx_value_context(|checker| {
                let mut selector = checker.match_selector(subject, arms)?;
                checker.guard_match(&mut selector, arms);
                let results: Vec<_> = arms.iter().map(|arm| &arm.value).collect();
                let values = checker
                    .with_match_bytecode(|checker| checker.check_results(&results, expected))?;
                checker.assertion_guards.leave(expr);
                let value = selector.with_values(&mut values.into_iter());
                Ok((value.ty, value.kind))
            }),
            Expr::Cast { value, ty } => self.cast(value, ty),
            Expr::ConstMatch { subject, arms } => {
                return self.with_dslx_value_context(|checker| {
                    checker.with_scope_aliases(|checker| {
                        let arm = checker.const_match_arm(subject, arms)?;
                        checker.scoped_result(&arm, expected, false)
                    })
                });
            }
            Expr::ConstIf {
                condition,
                then_value,
                else_value,
            } => {
                let arm = self.const_if_arm(condition, then_value, else_value)?;
                return self.scoped_result(arm, expected, false);
            }
            Expr::If { .. } => return self.conditional(expr, expected),
            Expr::Unary { op, value } => self.unary(*op, value, expected),
            Expr::Binary { op, left, right } => self.binary(*op, left, right, expected),
        }?;
        self.finish_expr(expr, expected, ty, kind)
    }

    /// Look up a lexical value before consulting the block interface.
    fn has_local_name(&self, name: &str) -> bool {
        self.locals
            .get(name)
            .is_some_and(|local| local.callback_index().is_none())
            || self.enclosing_type_locals.is_some_and(|contains| {
                contains(name.split_once("::").map_or(name, |(head, _)| head))
            })
    }

    fn named_value(&mut self, name: &str) -> Result<(Type, K), String> {
        if self.locals.alias(name).is_some() {
            return Err(format!("'{name}' names a local type, expected a value"));
        }
        if let Some(value) = self.lexical_value(name) {
            if let Some(calls) = self.locals.get(name).and_then(|b| b.default_calls) {
                self.decls.record_signature_use(Some(calls));
            }
            let literal = match &value.kind {
                K::Literal(literal) => Some(literal),
                _ => None,
            };
            let work = source_type_nodes(&value.ty) - 1 + literal.map_or(0, literal_copy_work);
            self.charge_reference_copy(work)?;
            return Ok((value.ty.clone(), value.kind.clone()));
        }
        if let Some(ty) = self.local_value_type(name) {
            let work = source_type_nodes(ty) - 1;
            self.charge_reference_copy(work)?;
            return Ok((ty.clone(), K::Name(name.to_owned())));
        }
        if self.callback_index(name).is_some() {
            return Err(format!(
                "callable parameter '{name}' may only be used as a callee"
            ));
        }
        self.reject_type_parameter_value(name)?;
        if !self.has_local_name(name)
            && let Some(value) = self.module_constant(name)
        {
            return self.constant_literal(value);
        }
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        if !self.has_local_name(head)
            && self.callback_index(head).is_none()
            && self
                .decls
                .visible(name, self.function_position.or(self.block_position))
            && let Some(value) = self.resolver.resolve_constant(name)?
        {
            self.structs.update_imports(self.resolver)?;
            return self.constant_literal(&value);
        }
        if let Some((ty, value)) = self.type_member(name)? {
            return Ok((ty, K::Literal(IrValue::Bits(value))));
        }
        Err(format!("unknown value '{name}'"))
    }

    /// Preserve a module constant's source type and account for its literal
    /// storage.
    fn constant_literal(&self, value: &CheckedConstant) -> Result<(Type, K), String> {
        let work = source_type_nodes(&value.ty) - 1 + literal_copy_work(&value.value);
        self.charge_reference_copy(work)?;
        Ok((value.ty.clone(), K::Literal(value.value.clone())))
    }

    /// Bound owned type nodes and literal storage copied by checked references.
    /// Generated bodies charge their shared specialization registry. Keeping
    /// this allowance separate preserves the structural unroll budget.
    fn charge_reference_copy(&self, work: usize) -> Result<(), String> {
        if work == 0 {
            return Ok(());
        }
        let total = match (
            &self.function_registry,
            self.function_spec,
            &self.specializations,
            self.specialization,
        ) {
            (Some(registry), spec, _, _) if spec.is_some() || registry.checking_definition() => {
                &registry.reference_copy_work
            }
            (_, _, Some(registry), Some(_)) => &registry.reference_copy_work,
            _ => &self.reference_copy_work,
        };
        let updated = total.get().saturating_add(work);
        if updated > MAX_TYPE_SIZE {
            return Err(format!(
                "value reference exceeds the expansion limit of {MAX_TYPE_SIZE}"
            ));
        }
        total.set(updated);
        Ok(())
    }

    fn lexical_value(&self, name: &str) -> Option<&TypedExpr> {
        self.locals.get(name)?.expression()
    }

    /// Look up a typed local or an earlier data parameter in a signature.
    fn local_value_type(&self, name: &str) -> Option<&Type> {
        self.locals
            .get(name)
            .and_then(LocalBinding::data_type)
            .or_else(|| {
                self.signature_parameters
                    .and_then(|parameters| parameters.data_type(name))
            })
    }

    fn module_constant(&self, name: &str) -> Option<&CheckedConstant> {
        self.decls.constants.get(name).filter(|_| {
            self.decls
                .visible(name, self.function_position.or(self.block_position))
        })
    }

    /// Recognize constant patterns without evaluating skipped loop iterations.
    fn is_constant_pattern(&self, name: &str) -> Result<bool, String> {
        Ok(self.module_constant(name).is_some()
            || self
                .decls
                .visible(name, self.function_position.or(self.block_position))
                && self.resolver.constant_binding(name).is_some()
            || self.is_type_member_name(name)?)
    }

    /// Resolve zero! to its local function or construct the intrinsic zero
    /// value.
    fn zero_value(&mut self, expr: &Expr, ty: &Type) -> Result<(Type, K), String> {
        let ty = self.source_type(ty)?;
        if self.zero_calls_function()? {
            self.function_call(expr, &self.zero_binding.clone(), &[], Some(&ty))
        } else {
            let zero = self.intrinsic_zero(&ty)?;
            Ok((ty, zero))
        }
    }

    /// Construct a zero of a concrete BX type, including enum membership
    /// checks.
    fn intrinsic_zero(&self, ty: &Type) -> Result<K, String> {
        self.structs.check_zero_members(ty)?;
        let layout = crate::layout::Layouts::new(&self.structs.definitions)
            .lower(ty)
            .map_err(|e| e.to_string())?;
        crate::typed::check_value_materialization(&layout)?;
        Ok(K::Literal(zero_ir_value_for_type(&layout)))
    }

    /// Check a bit literal at its annotated or inferred width.
    fn bit_literal(
        &mut self,
        annotation: Option<&Type>,
        text: &str,
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let resolved;
        let annotation = if let Some(
            ty @ (Type::Named(_)
            | Type::Applied { .. }
            | Type::ParametricStruct { .. }
            | Type::TypeApplied { .. }
            | Type::MixedApplied { .. }
            | Type::ParametricBits { .. }),
        ) = annotation
        {
            resolved = self.source_type(ty)?;
            Some(&resolved)
        } else {
            annotation
        };
        let ty = annotation
            .or(expected)
            .ok_or_else(|| format!("literal '{text}' requires a concrete bit type"))?;
        let normalized;
        let text = if text.starts_with('\'') || matches!(text, "true" | "false") {
            normalized = character_or_bool_digits(text, ty)?;
            normalized.as_str()
        } else {
            text
        };
        // An explicitly typed DSLX negative literal negates a
        // width-checked magnitude. For example, s3:-5 represents 3.
        let magnitude = if annotation.is_some() && self.dslx_widths().is_some() {
            text.strip_prefix('-')
        } else {
            None
        };
        let (signed, width) =
            bits(ty).ok_or_else(|| format!("integer literal cannot have type {ty}"))?;
        self.structs.validate_type(ty)?;
        if !signed && text.starts_with('-') {
            return Err(format!("negative literal '{text}' has unsigned type {ty}"));
        }
        let digits = magnitude.unwrap_or(text);
        let value = IrValue::parse_typed(&format!("bits[{width}]:{digits}"))
            .map_err(|e| format!("invalid literal '{ty}:{text}': {e}"))?;
        let value = if magnitude.is_some() {
            IrValue::Bits(value.to_bits().map_err(|e| e.to_string())?.negate())
        } else {
            value
        };
        // Like DSLX, hexadecimal and binary literals can spell a signed
        // bit pattern directly, e.g. s8:0xff represents -1.
        if signed
            && !text.starts_with('-')
            && !text.starts_with("0x")
            && !text.starts_with("0b")
            && value.as_bits().map_err(|e| e.to_string())?.is_negative()
        {
            return Err(format!("literal '{text}' does not fit in {ty}"));
        }
        Ok((ty.clone(), K::Literal(value)))
    }

    /// Check tuple fields against their respective contextual types.
    fn tuple_literal(
        &mut self,
        items: &[Expr],
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let hints = match expected {
            Some(Type::Tuple(ts)) if ts.len() == items.len() => Some(ts),
            _ => None,
        };
        let values = items
            .iter()
            .enumerate()
            .map(|(i, value)| match hints {
                Some(types) => self.expr(value, Some(&types[i])),
                None => self.inferred_expr(value),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((
            Type::Tuple(values.iter().map(|v| v.ty.clone()).collect()),
            K::Tuple(values),
        ))
    }

    /// Validate the explicit prefix and budget the implicit IR operands.
    fn check_array_length(
        &mut self,
        written: usize,
        length: usize,
        fill: bool,
        charged_fill: usize,
    ) -> Result<(), String> {
        if written > length || (!fill && written != length) {
            return Err(format!("expected array length {length}, got {written}"));
        }
        if fill {
            if written == 0 {
                return Err("array ellipsis requires an element to repeat".into());
            }
            self.charge_expansion(
                "array ellipsis",
                (length - written).saturating_sub(charged_fill),
            )?;
        }
        Ok(())
    }

    /// Infer a common element type and preserve the type of an empty array.
    fn array_literal(
        &mut self,
        items: &[Expr],
        expected: Option<&Type>,
        has_ellipsis: bool,
    ) -> Result<(Type, K), String> {
        let (hint, length) = match expected {
            Some(Type::Array { element, size }) => (Some(element.as_ref()), *size),
            Some(other) => return Err(format!("expected {other}, got an array")),
            None if has_ellipsis => {
                return Err("array ellipsis requires a known array length".into());
            }
            None => (None, items.len()),
        };
        self.check_array_length(items.len(), length, has_ellipsis, 0)?;
        Ok(if !items.is_empty() {
            let values = match hint {
                Some(element) => items
                    .iter()
                    .map(|item| self.expr(item, Some(element)))
                    .collect::<Result<Vec<_>, _>>()?,
                None => self.unify_values(&items.iter().collect::<Vec<_>>())?,
            };
            (Type::array(values[0].ty.clone(), length), K::Array(values))
        } else {
            let element =
                hint.ok_or_else(|| "empty array literal requires an array type".to_owned())?;
            let mut layouts = crate::layout::Layouts::new(&self.structs.definitions);
            let element_ir = layouts.lower(element).map_err(|e| e.to_string())?;
            let empty = IrValue::make_array_typed(element_ir, &[]).map_err(|e| e.to_string())?;
            (Type::array(element.clone(), 0), K::Literal(empty))
        })
    }

    /// Check the index against the array type and any compile-time bounds.
    fn array_index(&mut self, value: &Expr, index: &Expr) -> Result<(Type, K), String> {
        let array = self.expr(value, None)?;
        let Type::Array { element, size } = &array.ty else {
            return Err(format!("indexing requires an array, got {}", array.ty));
        };
        if *size == 0 {
            return Err("cannot index an empty array".into());
        }
        let index = self.unsigned_index(index, Some(32))?;
        let constant_index = index.has_constant_inputs(&self.constexpr_names);
        if constant_index {
            let mut ctx = self.constant_context(false);
            // Bounds can be checked after specialization while the array's
            // element type is already available to the abstract callback body.
            ctx.deferred_callback_declaration = None;
            if let Some(value) =
                Self::fold_required_constant(ctx, &index, ConstantUse::Bx, &mut None)?
                && ir_bits_to_usize(value.as_bits().map_err(|e| e.to_string())?)
                    .is_none_or(|i| i >= *size)
            {
                return Err(format!(
                    "constant index {value} out of bounds for {}",
                    array.ty
                ));
            }
        }
        Ok((
            element.as_ref().clone(),
            K::Index {
                value: Box::new(array),
                index: Box::new(index),
                constant_index,
            },
        ))
    }

    /// Resolve a DSLX static slice to an unsigned result and a fixed IR offset.
    fn static_slice(
        &mut self,
        value: &Expr,
        start: Option<&Expr>,
        limit: Option<&Expr>,
    ) -> Result<(Type, K), String> {
        let value = self.inferred_expr(value)?;
        let Some((false, width)) = bits(&value.ty) else {
            return Err(format!(
                "static slice requires an unsigned bit value, got {}",
                value.ty
            ));
        };
        let range = self.static_slice_bounds(width, start, limit)?;
        Ok((
            Type::unsigned(range.len()),
            K::StaticSlice {
                value: Box::new(value),
                start: range.start,
            },
        ))
    }

    /// Infer the written bounds together. Omitted endpoints don't constrain
    /// their type: e.g. the implicit limit of an 8-bit value needn't fit s3.
    fn static_slice_bounds(
        &mut self,
        width: usize,
        start: Option<&Expr>,
        limit: Option<&Expr>,
    ) -> Result<std::ops::Range<usize>, String> {
        if start.is_none() && limit.is_none() {
            return Ok(0..width);
        }
        self.with_erased_declaration(|checker| {
            checker.with_scope_aliases(|checker| {
                // A branch may introduce its own constants. Keep their
                // aliases alive through both type inference and evaluation.
                let prepared = start
                    .into_iter()
                    .chain(limit)
                    .map(|expr| checker.prepare_value(expr))
                    .collect::<Result<Vec<_>, _>>()?;
                let bounds: Vec<_> = prepared.iter().map(|expr| expr.as_ref()).collect();
                let typed = checker
                    .with_parametric_context(|checker| checker.static_slice_operands(&bounds))?;
                let mut index = |i: usize| checker.static_slice_index(&typed[i], width);
                let start = if start.is_some() { index(0)? } else { 0 };
                let limit = if limit.is_some() {
                    index(bounds.len() - 1)?
                } else {
                    width
                };
                Ok(start.min(limit)..limit)
            })
        })
    }

    /// Find the concrete operand that supplies the signed index type.
    /// Looking through arithmetic and branches leaves their other operands
    /// free to use their stored constexpr widths in `dimension_expr`.
    fn slice_witness<'e>(&mut self, mut expr: &'e Expr) -> Result<&'e Expr, String> {
        loop {
            let siblings = match expr {
                Expr::Unary { value, .. }
                | Expr::Binary {
                    op: BinaryOp::Shl | BinaryOp::Shr,
                    left: value,
                    ..
                } => {
                    expr = value;
                    continue;
                }
                Expr::Binary { op, left, right } if has_common_bit_type(*op) => {
                    vec![left.as_ref(), right.as_ref()]
                }
                Expr::If {
                    then_value,
                    else_value,
                    ..
                } => {
                    vec![then_value.as_ref(), else_value.as_ref()]
                }
                Expr::Match { arms, .. } if !arms.iter().any(MatchArm::has_bindings) => {
                    arms.iter().map(|arm| &arm.value).collect()
                }
                _ => return Ok(expr),
            };
            let CommonTypeHint::FromExpr(i) = self.common_hint(&siblings)? else {
                return Ok(expr);
            };
            expr = siblings[i];
        }
    }

    /// DSLX first constrains an unsized start to s32. A later explicit
    /// limit can size an inline literal, but cannot resize a stored name:
    /// with `#[allow(local_let_as_const)]` and `let A = 4`, `x[A:s2:-1]`
    /// uses +4 rather than truncating it.
    fn static_slice_operands(&mut self, bounds: &[&Expr]) -> Result<Vec<TypedExpr>, String> {
        let default = Type::Bits {
            signed: true,
            width: 32,
        };
        let hint = self.common_hint(bounds)?;
        let mut context = match hint {
            CommonTypeHint::Inferred(_) => SliceContext {
                ty: default.clone(),
                witness: None,
            },
            CommonTypeHint::FromExpr(i) => {
                let expr = self.slice_witness(bounds[i])?;
                let value = self.expr(expr, None)?;
                if !matches!(bits(&value.ty), Some((true, _))) {
                    return Err(format!(
                        "static slice bounds must be signed integers, got {}",
                        value.ty
                    ));
                }
                SliceContext {
                    ty: value.ty.clone(),
                    witness: Some((expr, value)),
                }
            }
        };
        let mut result = Vec::with_capacity(bounds.len());
        for (i, &expr) in bounds.iter().enumerate() {
            if i == 0 && matches!(hint, CommonTypeHint::FromExpr(1)) {
                self.check_dslx_argument_widths(expr, &default)?;
                if let Expr::Literal { ty: None, text } = expr {
                    let (ty, kind) = self.bit_literal(Some(&context.ty), text, None)?;
                    result.push(TypedExpr { ty, kind });
                    continue;
                }
                if let Expr::Name(_) = expr {
                    result.push(self.expr(expr, None)?);
                    continue;
                }
            }
            self.check_dslx_argument_widths(expr, &context.ty)?;
            result.push(self.dimension_expr(expr, &mut context)?);
        }
        Ok(result)
    }

    /// DSLX converts each bound to a signed 64-bit value before clipping,
    /// even when the expression has a wider signed type.
    fn static_slice_index(&mut self, bound: &TypedExpr, width: usize) -> Result<usize, String> {
        let value = self
            .checked_constant_for(bound, ConstantUse::Declaration)?
            .ok_or("static slice bounds must be compile-time constants")?;
        let index = if matches!(bits(&bound.ty), Some((false, _))) {
            // DSLX interprets an unsigned stored value as u64 before
            // converting the offset to its signed 64-bit representation.
            value.to_u64().map(|v| v as i64)
        } else {
            value.to_i64()
        }
        .map_err(|_| "static slice bounds must fit in a signed 64-bit integer")?;
        let magnitude = usize::try_from(index.unsigned_abs())
            .unwrap_or(width)
            .min(width);
        Ok(if index < 0 {
            width - magnitude
        } else {
            magnitude
        })
    }

    /// Check the bit slice and resolve its signedness and width.
    fn width_slice(
        &mut self,
        value: &Expr,
        start: &Expr,
        width: &WidthSliceType,
    ) -> Result<(Type, K), String> {
        let value = self.inferred_expr(value)?;
        let Some((false, source_width)) = bits(&value.ty) else {
            return Err(format!(
                "width slice requires an unsigned bit value, got {}",
                value.ty
            ));
        };
        let ty = self.slice_result_type(width)?;
        let Some((_, result_width)) = bits(&ty) else {
            return Err(format!("width slice requires a bit result type, got {ty}"));
        };
        if result_width > source_width {
            return Err(format!(
                "slice width {result_width} exceeds input width {source_width}"
            ));
        }
        let start = self.unsigned_index(start, Some(source_width))?;
        Ok((
            ty,
            K::WidthSlice {
                value: Box::new(value),
                start: Box::new(start),
            },
        ))
    }

    /// Discard lets emitted while checking a compile-time or deferred value.
    fn discard_temporary_statements(&mut self, first: usize) {
        for stmt in self.statements.drain(first..) {
            if let CheckedStmtKind::Let { name, .. } = stmt.kind {
                self.constants.remove(&name);
                self.constexpr_names.remove(&name);
            }
        }
    }

    /// Resolve the struct and check its fields in declaration order.
    fn struct_literal(
        &mut self,
        source: StructApplication<'_>,
        fields: &[(String, Expr)],
        base: Option<&StructSplat>,
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let base = base
            .map(|splat| {
                self.struct_splat_base(source, &splat.value, expected)
                    .map(|value| (splat, value))
            })
            .transpose()?;
        self.check_struct_literal(source, fields, base, expected)
            .map_err(struct_parametrics::StructLiteralError::into_message)
    }

    /// Check a constructor while distinguishing incomplete type inference
    /// from invalid fields or types.
    fn check_struct_literal(
        &mut self,
        source: StructApplication<'_>,
        fields: &[(String, Expr)],
        base: Option<(&StructSplat, TypedExpr)>,
        expected: Option<&Type>,
    ) -> Result<(Type, K), struct_parametrics::StructLiteralError> {
        let mut supplied = struct_parametrics::struct_field_map(source, fields)?;
        let (ty, mut inputs, base) = if let Some((splat, base)) = base {
            self.check_struct_splat_type(source, &base.ty)?;
            if let Some(owner) = self.warning_owner
                && let Type::Named(name) = &base.ty
                && self.structs.definition(name)?.fields.len() == supplied.len()
            {
                self.decls
                    .observations
                    .borrow_mut()
                    .warnings
                    .record_useless_splat(owner, splat.position);
            }
            if supplied.is_empty() {
                return Ok((base.ty, base.kind));
            }
            let ty = base.ty.clone();
            let work = self
                .structs
                .type_shape(&ty, MAX_ELABORATION_DEPTH)?
                .ir_nodes;
            self.charge_expansion("struct splat", work)?;
            (
                ty,
                BTreeMap::new(),
                Some(scope::ProjectionInput::from_shared(
                    self.share_scoped_value(base),
                )),
            )
        } else {
            let (ty, inputs) = self.struct_literal_type(source, &supplied, expected)?;
            (ty, inputs, None)
        };
        let Type::Named(canonical) = &ty else {
            return Err(format!("'{source}' is not a struct").into());
        };
        let members = self.structs.definition(canonical)?.fields.clone();
        let mut values = Vec::new();
        for (index, p) in members.iter().enumerate() {
            if let Some(v) = supplied.remove(p.name.as_str()) {
                let value = if let Some(input) = inputs.remove(&p.name) {
                    self.finish_input(input, &p.ty)
                } else {
                    self.expr(v, Some(&p.ty))
                };
                values.push(value.map_err(|e| format!("field '{source}.{}': {e}", p.name))?);
            } else if let Some(base) = &base {
                let kind = match &base.value.kind {
                    K::Name(name) => K::BindingTupleIndex {
                        name: name.clone(),
                        index,
                    },
                    K::Literal(value) => {
                        let member = value.get_element(index).map_err(|e| e.to_string())?;
                        self.charge_expansion("struct splat", literal_copy_work(&member))?;
                        K::Literal(member)
                    }
                    _ => unreachable!("the splat base is shared by its field projections"),
                };
                values.push(TypedExpr {
                    ty: p.ty.clone(),
                    kind,
                });
            } else {
                return Err(format!("missing field '{source}.{}'", p.name).into());
            }
        }
        if let Some(field) = supplied.keys().next() {
            return Err(format!("unknown field '{source}.{field}'").into());
        }
        let mut result = TypedExpr {
            ty,
            kind: K::Tuple(values),
        };
        if let Some(base) = base {
            let mut operands = base.operands;
            if self.preserve_assert_inputs
                && fields.len() == members.len()
                && !matches!(base.value.kind, K::Literal(_))
            {
                // A fully overridden splat still requires its base for DSLX
                // constexpr evaluation.
                operands.push(base.value);
            }
            if !operands.is_empty() {
                // finish_expr sees the sequence as a forwarded result. Charge
                // its freshly assembled tuple before wrapping it.
                result = scope::sequence(operands, self.generated_expr(result)?);
            }
        }
        Ok((result.ty, result.kind))
    }

    /// Project a tuple element or named struct field from a value.
    fn project_field(&mut self, value: &Expr, selector: &LocatedName) -> Result<(Type, K), String> {
        let v = self.expr(value, None)?;
        let FieldProjection {
            index,
            ty,
            declaration,
        } = self.structs.field(&v.ty, &selector.name)?;
        if let Some(types) = &mut self.binding_types
            && let Type::Named(owner) = &v.ty
            && let Some(declaration) = declaration
        {
            types.record_member(&selector.location, library_subject(owner), declaration, ty);
        }
        Ok((
            ty.clone(),
            K::TupleIndex {
                value: Box::new(v),
                index,
            },
        ))
    }

    /// Check scalar casts and equal-width casts between bits and a flat array.
    fn cast(&mut self, value: &Expr, ty: &Type) -> Result<(Type, K), String> {
        let ty = self.source_type(ty)?;
        let v = self.inferred_expr(value)?;
        match (&v.ty, &ty) {
            (Type::Array { element, size }, scalar) | (scalar, Type::Array { element, size }) => {
                let (Some((_, element_width)), Some((_, scalar_width))) =
                    (bits(element), bits(scalar))
                else {
                    return Err(format!(
                        "cast from {} to {ty} requires a bit type and a one-dimensional array of bits",
                        v.ty
                    ));
                };
                // The type checker verifies that packed widths fit in usize.
                let array_width = element_width * size;
                if array_width != scalar_width {
                    return Err(format!(
                        "cast from {} to {ty} requires equal total widths: array has {array_width} bits, scalar has {scalar_width}",
                        v.ty
                    ));
                }
                // Unpacking slices each element. Packing indexes each element
                // with a literal before concatenating the pieces.
                let element_work = if matches!(v.ty, Type::Array { .. }) {
                    if scalar_width == 0 { 0 } else { 2 * size }
                } else {
                    *size
                };
                self.charge_expansion("array cast", element_work.saturating_add(1))?;
            }
            (Type::Enum { .. }, Type::Enum { .. }) if v.ty != ty => {
                return Err(format!(
                    "cannot cast between distinct enum types {} and {ty}",
                    v.ty
                ));
            }
            (from, to) if repr_bits(from).is_none() || repr_bits(to).is_none() => {
                return Err(format!("cast from {from} to {to} requires bit types"));
            }
            _ => { /* Scalar casts can change width and signedness. */ }
        }
        Ok((ty, K::Cast { value: Box::new(v) }))
    }

    /// Check a boolean condition and infer its branch results together.
    fn conditional(&mut self, expr: &Expr, expected: Option<&Type>) -> Result<TypedExpr, String> {
        let Expr::If {
            condition,
            then_value,
            else_value,
        } = expr
        else {
            unreachable!("if expression")
        };
        let cond = self.expr(condition, Some(&Type::Bool))?;
        // Folding here is speculative. An enclosing expression may discard
        // this predicate, so a failed fold leaves ordinary checking in place.
        let pending_then = self.constructor_binding_pending(SourceNode::Expression(then_value));
        let pending_else = self.constructor_binding_pending(SourceNode::Expression(else_value));
        if (pending_then || pending_else)
            && let Ok(Some(predicate)) = self.checked_constant_for(&cond, self.dslx_constant_use)
            && let Ok(take_then) = predicate.to_bool()
        {
            let (selected, skipped, pending_skipped) = if take_then {
                (then_value, else_value, pending_else)
            } else {
                (else_value, then_value, pending_then)
            };
            if pending_skipped {
                if expected.is_some() {
                    return self.expr_in_group(selected, expected);
                }
                return self.with_prepared_value(selected, |checker, selected| {
                    // Inspect the selected operand with any scoped lets in
                    // place. A literal or inferred let can still need the
                    // skipped arm's type. A cast supplies its target without
                    // reading its input.
                    if checker.has_concrete_element_type(selected)? {
                        checker.expr_in_group(selected, None)
                    } else if let Some(ty) = Self::constructor_cast_target(skipped) {
                        let ty = checker.source_type(ty)?;
                        checker.expr_in_group(selected, Some(&ty))
                    } else {
                        let arms = if take_then {
                            [selected, skipped]
                        } else {
                            [skipped, selected]
                        };
                        checker.conditional_results(expr, cond, arms, None)
                    }
                });
            }
        }
        self.conditional_results(expr, cond, [then_value, else_value], expected)
    }

    /// Find a skipped arm's cast target that can be resolved in the enclosing
    /// scope.
    fn constructor_cast_target(arm: &Expr) -> Option<&Type> {
        let mut result = arm;
        while let Expr::Scope { result: inner, .. } = result {
            result = inner;
        }
        let Expr::Cast { ty, .. } = result else {
            return None;
        };
        // A primitive target needs no local bindings. A named target or a
        // computed width may refer to a declaration inside the skipped scope.
        (!matches!(arm, Expr::Scope { .. }) || bits(ty).is_some()).then_some(ty)
    }

    /// Check both arms in source order and retain their shared result type.
    fn conditional_results(
        &mut self,
        expr: &Expr,
        cond: TypedExpr,
        arms: [&Expr; 2],
        expected: Option<&Type>,
    ) -> Result<TypedExpr, String> {
        // A statically inactive unit arm has no result type to infer. Check
        // its source but leave its bindings and assertions out of the IR.
        if self.assertion_guards.enabled()
            && function_assertions::is_unit_conditional(expr)
            && let K::Literal(predicate) = &cond.runtime_result().kind
        {
            let active = usize::from(!predicate.to_bool().expect("boolean condition"));
            let mark = self.statements.len();
            let unit = Type::Tuple(Vec::new());
            self.expr_in_group(arms[1 - active], Some(&unit))?;
            self.discard_temporary_statements(mark);
            return self.expr_in_group(arms[active], expected);
        }
        let cond = self.guard_if(cond, arms);
        let [t, f] = self
            .check_results(&arms, expected)?
            .try_into()
            .expect("two checked branches");
        self.assertion_guards.leave(expr);
        self.finish_expr(
            expr,
            expected,
            t.ty.clone(),
            K::If {
                condition: Box::new(cond),
                then_value: Box::new(t),
                else_value: Box::new(f),
            },
        )
    }

    /// Check a unary bit operation in its operand context.
    fn unary(
        &mut self,
        op: UnaryOp,
        value: &Expr,
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let v = self.expr_in_group(value, expected)?;
        if bits(&v.ty).is_none() {
            return Err(format!("invalid unary '{op}' for {}", v.ty));
        }
        Ok((
            v.ty.clone(),
            K::Unary {
                op,
                value: Box::new(v),
            },
        ))
    }

    /// Check the result against its context after recursive operands return.
    fn finish_expr(
        &mut self,
        expr: &Expr,
        expected: Option<&Type>,
        ty: Type,
        kind: K,
    ) -> Result<TypedExpr, String> {
        self.finish_expr_with_witness(expr, expected, ty, kind, None)
    }

    /// Check the completed type even when inference already budgeted the
    /// retained layout of this constructor at its witness type.
    fn finish_expr_with_witness(
        &mut self,
        expr: &Expr,
        expected: Option<&Type>,
        ty: Type,
        kind: K,
        witness: Option<&Type>,
    ) -> Result<TypedExpr, String> {
        if let Some((_, width)) = repr_bits(&ty) {
            validate_bit_width(width)?;
        }
        let callback_block = self
            .specialization
            .is_some_and(|spec| !spec.callbacks.is_empty());
        if self.checking_callback_inputs
            || ((self.source_template.is_some()
                || self.function_type_bindings.is_some()
                || callback_block
                || self.map_scope.is_some())
                && self.replaying_body())
        {
            // Materialize checked IR types incrementally so neither a copied
            // body nor a long list of aggregate inputs can overrun the budget.
            let nodes = self
                .structs
                .type_shape(&ty, MAX_ELABORATION_DEPTH)?
                .ir_nodes;
            let literal_work = match &kind {
                K::Literal(value) => crate::typed::constant_work(value),
                _ => 0,
            };
            let body = if self.checking_callback_inputs {
                "callback block input"
            } else if self.map_scope.is_some() {
                "map lambda"
            } else if callback_block {
                "block body"
            } else {
                "function body"
            };
            self.charge_expansion(body, nodes.saturating_add(literal_work))?;
        } else if !self.iteration_path.is_empty()
            && matches!(kind, K::Call { .. } | K::ImportedCall { .. })
            && repr_bits(&ty).is_none()
        {
            // An ordinary unrolled invoke retains its result layout. Copied
            // generic bodies already charge that layout above.
            let nodes = self
                .structs
                .type_shape(&ty, MAX_ELABORATION_DEPTH)?
                .ir_nodes;
            self.charge_expansion("aggregate operand", nodes)?;
        }
        // A capture keeps its materialized width across a map boundary. Its
        // literal radix can still determine signedness at that width.
        let scoped_projection = match self.reference_type(expr) {
            Some((name, _)) => self
                .locals
                .widths(name)
                .is_some_and(|widths| widths.infers_at_use(expr)),
            None if matches!(expr, Expr::Index { .. } | Expr::Field { .. })
                && expected.is_some_and(|target| !compatible(&ty, target)) =>
            {
                crate::infer_literal::inline_projection_infers_at_use(expr, &ty, &self.locals)?
            }
            None => false,
        };
        let dslx_projection =
            (self.kind == BodyKind::Function || self.dslx_value_context || scoped_projection)
                && matches!(
                    expr,
                    Expr::Name(_) | Expr::Field { .. } | Expr::Index { .. }
                );
        let dslx_bindings =
            (self.kind == BodyKind::Function || self.dslx_value_context || scoped_projection)
                .then_some(&self.locals);
        if dslx_projection {
            // Each nested aggregate infers its fields before a typed sibling
            // or the enclosing expression supplies a signed result type.
            check_argument_widths(expr, expected.unwrap_or(&ty), dslx_bindings, None)?;
        }
        if let Some(expected) = expected
            && !compatible(&ty, expected)
        {
            if dslx_projection
                && projected_type_compatible(expr, &ty, expected, dslx_bindings, None)?
            {
                // Only signedness differs. Preserve the complete IR layout.
                return Ok(TypedExpr {
                    ty: expected.clone(),
                    kind,
                });
            }
            if scoped_projection
                && projected_type_compatible(
                    expr,
                    &ty,
                    expected,
                    dslx_bindings,
                    Some(self.width_scope()),
                )?
            {
                return self.widen_projection(TypedExpr { ty, kind }, expected);
            }
            // DSLX retains the minimum type at the binder and can give a
            // reference to that value a wider concrete type.
            let widths = if self.parametric_argument_context {
                self.common_widths()
            } else {
                self.scoped_widths()
            };
            if let Some(locals) = widths
                && locals.can_widen_reference(expr, self.width_scope())?
                && let (Some((signed, width)), Some((target_signed, target_width))) =
                    (bits(&ty), bits(expected))
                && (!signed || target_signed)
                && target_width >= width + usize::from(!signed && target_signed)
            {
                return Ok(TypedExpr {
                    ty: expected.clone(),
                    kind: K::Cast {
                        value: Box::new(TypedExpr { ty, kind }),
                    },
                });
            }
            return Err(format!("expected {expected}, got {ty}"));
        }
        if matches!(
            expr,
            Expr::Tuple(_) | Expr::Array(_) | Expr::ArrayLiteral { .. }
        ) {
            self.structs.validate_type(&ty)?;
        }
        let kind = self.guard_call(expr, kind)?;
        let value = TypedExpr { ty, kind };
        if !self.iteration_path.is_empty()
            && matches!(
                value.kind,
                K::ArrayUpdate { .. }
                    | K::Builtin { .. }
                    | K::Array(_)
                    | K::Tuple(_)
                    | K::Literal(_)
            )
            && value.has_constant_inputs(&self.constexpr_names)
        {
            // Rebuilding a constant array each iteration can take quadratic
            // work. Charge its size in machine words when elaborating the fold.
            let work = self
                .structs
                .type_shape(&value.ty, MAX_ELABORATION_DEPTH)?
                .value_work;
            self.charge_expansion("unroll_for!", work)?;
            return Ok(value);
        }
        if witness.is_some_and(|ty| compatible(ty, &value.ty)) && !value.kind.has_assertions() {
            return Ok(value);
        }
        self.generated_expr(value)
    }

    /// Local function expressions and their arguments can use an unannotated
    /// binding's literal minimum to find the first concrete operand.
    fn dslx_widths(&self) -> Option<WidthLookup<'_>> {
        (self.kind == BodyKind::Function || self.dslx_value_context)
            .then_some(WidthLookup::DslxLiterals(Some(&self.locals)))
    }

    fn common_widths(&self) -> Option<WidthLookup<'_>> {
        self.dslx_widths().or_else(|| self.scoped_widths())
    }

    /// Find the stored type and binding behind a reference without evaluating
    /// its index or copying the aggregate value.
    fn reference_type<'e>(&'e self, expr: &'e Expr) -> Option<(&'e str, &'e Type)> {
        match expr {
            Expr::Name(name) => {
                let ty = self
                    .lexical_value(name)
                    .map(|v| &v.ty)
                    .or_else(|| self.local_value_type(name))
                    .or_else(|| {
                        self.module_constant(name)
                            .filter(|_| !self.has_local_name(name))
                            .map(|constant| &constant.ty)
                    })?;
                Some((name, ty))
            }
            Expr::Field { value, name: field } => {
                let (binding, Type::Tuple(fields)) = self.reference_type(value)? else {
                    return None;
                };
                Some((binding, fields.get(field.name.parse::<usize>().ok()?)?))
            }
            Expr::Index { value, .. } => {
                let (binding, Type::Array { element, .. }) = self.reference_type(value)? else {
                    return None;
                };
                Some((binding, element))
            }
            _ => None,
        }
    }

    /// An inferred aggregate can receive a leaf's type or missing struct
    /// arguments from another operand.
    fn contains_inferred_aggregate(&self, expr: &Expr) -> bool {
        self.contains_inferred_aggregate_in_context(expr, self.dslx_widths().is_some())
    }

    /// A selected match arm can use a block binding's DSLX literal constraints
    /// even when the other operands see its concrete BX type.
    fn contains_inferred_aggregate_in_context(&self, expr: &Expr, dslx: bool) -> bool {
        let contains = |value| self.contains_inferred_aggregate_in_context(value, dslx);
        match expr {
            // The surrounding array type can supply the element type of an
            // empty map or of a body such as `zero!()`.
            Expr::UnrollMap(_) | Expr::Range { .. } => true,
            Expr::For(fold) if fold.takes_type_from_seed() => contains(&fold.seed),
            Expr::For(fold) if let Some(callback) = fold.callback() => {
                callback.accumulator_type.is_none() && callback.result_type.is_none()
            }
            value @ (Expr::Unary { .. } | Expr::Binary { .. }) => has_callback_fold_result(value),
            Expr::UnrollFor(fold) if fold.annotation.is_none() => contains(&fold.seed),
            Expr::Struct { .. }
            | Expr::AppliedStruct { .. }
            | Expr::ParametricStruct { .. }
            | Expr::MixedAppliedStruct { .. } => self.contextual_struct_constructor(expr).is_some(),
            Expr::Tuple(items) | Expr::Array(items) => items.iter().any(contains),
            Expr::ArrayLiteral {
                annotation: None, ..
            } => true,
            Expr::Scope { result, .. } => contains(result),
            Expr::SelectedMatchArm(result) => {
                has_aggregate_literal(result)
                    || self.contains_inferred_aggregate_in_context(result, true)
            }
            Expr::If {
                then_value,
                else_value,
                ..
            } => contains(then_value) || contains(else_value),
            Expr::Match { arms, .. } => arms.iter().any(|arm| contains(&arm.value)),
            _ => self.reference_type(expr).is_some_and(|(name, ty)| {
                matches!(ty, Type::Array { .. } | Type::Tuple(_))
                    && self.locals.widths(name).is_some_and(|widths| {
                        dslx || self.locals.function_value(name).is_some()
                            || widths.infers_at_use(expr)
                    })
            }),
        }
    }

    /// Defer an invocation only when its result needs contextual evidence.
    fn call_needs_result(&self, name: &str, actuals: &[Expr]) -> Result<bool, String> {
        Ok(match self.callee_binding(name) {
            CalleeBinding::Declaration(_, ModuleBinding::Builtin("zero!")) => true,
            CalleeBinding::Declaration(name, ModuleBinding::Function) => self
                .decls
                .function_needs_result(name, actuals, |arg| self.is_type_actual(arg)),
            _ => false,
        })
    }

    fn has_concrete_element_type(&mut self, expr: &Expr) -> Result<bool, String> {
        self.concrete_element_type(expr, WitnessWidths::Enclosing)
    }

    /// Check whether a map, range, or fold supplies an independent result type.
    /// Other operands continue through their ordinary literal-width rules.
    fn iteration_type_witness(
        &mut self,
        expr: &Expr,
        context: IterationWitnessContext,
    ) -> Result<Option<bool>, String> {
        let check_iterable = match context {
            IterationWitnessContext::Sibling => {
                matches!(expr, Expr::UnrollMap(_) | Expr::Range { .. })
            }
            IterationWitnessContext::ParametricArgument => self.prepared_map_count(expr).is_some(),
        };
        if check_iterable || has_callback_fold_result(expr) {
            self.has_concrete_element_type(expr).map(Some)
        } else {
            Ok(None)
        }
    }

    /// Walk the result edges that can supply a common element type. For a map,
    /// inspect its first result with the actual iteration bindings in scope.
    fn concrete_element_type(
        &mut self,
        expr: &Expr,
        widths: WitnessWidths,
    ) -> Result<bool, String> {
        let expr = expr.width_operand();
        if let Some(seed) = expr.unannotated_loop_seed() {
            return self.concrete_element_type(seed, WitnessWidths::None);
        }
        match expr {
            Expr::UnrollMap(map) => self.map_element_type_witness(map),
            Expr::For(fold) if let Some(callback) = fold.callback() => {
                Ok(callback.accumulator_type.is_some()
                    || callback.result_type.is_some()
                    || self.fold_result_has_type(expr)?)
            }
            value @ (Expr::Unary { .. } | Expr::Binary { .. })
                if has_callback_fold_result(value) =>
            {
                self.fold_result_has_type(value)
            }
            Expr::Range { start, limit, .. } => Ok(self.concrete_element_type(start, widths)?
                || self.concrete_element_type(limit, widths)?),
            Expr::SelectedOperand(value) => self.concrete_element_type(value, widths),
            Expr::SelectedMatchArm(value) => {
                self.with_dslx_value_context(|checker| checker.concrete_element_type(value, widths))
            }
            Expr::Scope { result, .. } => self.concrete_element_type(
                result,
                match widths {
                    WitnessWidths::Enclosing => WitnessWidths::WithoutNames,
                    other => other,
                },
            ),
            Expr::If {
                then_value,
                else_value,
                ..
            } => Ok(self.concrete_element_type(then_value, widths)?
                || self.concrete_element_type(else_value, widths)?),
            Expr::Match { arms, .. } => {
                for arm in arms {
                    if self.concrete_element_type(&arm.value, widths)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Expr::Tuple(fields) => {
                for field in fields {
                    if !self.concrete_element_type(field, widths)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Expr::Array(elements) => {
                for element in elements {
                    if self.concrete_element_type(element, widths)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Expr::ArrayLiteral { annotation, .. } => Ok(annotation.is_some()),
            _ => {
                let locals = match widths {
                    WitnessWidths::Enclosing => self.common_widths(),
                    WitnessWidths::WithoutNames => {
                        self.common_widths().and_then(WidthLookup::without_names)
                    }
                    WitnessWidths::None => None,
                };
                has_concrete_leaf_type(expr, locals, &|name, explicit| {
                    self.call_needs_result(name, explicit)
                })
            }
        }
    }

    /// A map's prepared iterable supplies its result length before the body
    /// receives an element type from a sibling or callee.
    fn prepared_map_count(&self, expr: &Expr) -> Option<usize> {
        if let Expr::UnrollMap(map) = expr
            && let ForIterable::Array(Expr::Name(name)) = &map.iterable
        {
            self.prepared_loop_iterables
                .get(name)
                .map(|input| input.count)
                .or_else(|| self.prepared_map_lanes.get(name).map(|lane| lane.count()))
        } else {
            None
        }
    }

    fn common_hint(&mut self, items: &[&Expr]) -> Result<CommonTypeHint, String> {
        self.common_hint_with_prefix(items, None)
    }

    /// A partially specialized struct update can constrain the type shared by
    /// folds and other branches of its base expression.
    fn common_hint_with_prefix(
        &mut self,
        items: &[&Expr],
        prefix: Option<(&str, &[struct_parametrics::BoundStructArgument])>,
    ) -> Result<CommonTypeHint, String> {
        if items
            .iter()
            .any(|item| self.contains_inferred_aggregate(item))
        {
            for (i, item) in items.iter().enumerate() {
                if !self.contains_inferred_aggregate(item)
                    && self.has_concrete_element_type(item)?
                {
                    return Ok(CommonTypeHint::FromExpr(i));
                }
            }
            for (i, item) in items.iter().enumerate() {
                if self.iteration_type_witness(item, IterationWitnessContext::Sibling)?
                    == Some(true)
                {
                    return Ok(CommonTypeHint::FromExpr(i));
                }
            }
            if items.len() > 1
                && items.iter().any(|item| has_callback_fold_result(item))
                && let Some(ty) = self.fold_result_type_with_prefix(items, prefix)?
            {
                return Ok(CommonTypeHint::Inferred(ty));
            }
        }
        let widths = self
            .common_widths()
            .unwrap_or(WidthLookup::SelectedArmOnly(&self.locals));
        common_type_hint(items, Some(widths), &|name, explicit| {
            self.call_needs_result(name, explicit)
        })
    }

    /// Infer corresponding signed leaves across already evaluated aggregate
    /// references. Different tuple fields may get their concrete signed type
    /// from different operands. Each operand is subsequently checked against
    /// the result, including the original literal constraint at each leaf.
    fn bound_aggregate_hint(&self, items: &[&Expr]) -> Result<Option<Type>, String> {
        fn merge(ty: &mut Type, other: &Type) -> bool {
            if let (Some((a, width)), Some((b, other_width))) = (bits(ty), bits(other)) {
                if other_width != width || b && !a {
                    *ty = Type::Bits {
                        signed: a || b,
                        width: width.max(other_width),
                    };
                }
                return true;
            }
            match (ty, other) {
                (Type::Tuple(a), Type::Tuple(b)) => {
                    a.len() == b.len() && a.iter_mut().zip(b).all(|(a, b)| merge(a, b))
                }
                (
                    Type::Array {
                        element: a,
                        size: n,
                    },
                    Type::Array {
                        element: b,
                        size: m,
                    },
                ) => n == m && merge(a, b),
                (a, b) => a == b,
            }
        }
        fn operand(checker: &BodyChecker<'_, '_>, expr: &Expr) -> Result<Option<Type>, String> {
            match expr {
                Expr::SelectedMatchArm(value) => operand(checker, value),
                Expr::Tuple(fields) => {
                    let mut types = Vec::with_capacity(fields.len());
                    for field in fields {
                        let Some(ty) = operand(checker, field)? else {
                            return Ok(None);
                        };
                        types.push(ty);
                    }
                    Ok(Some(Type::Tuple(types)))
                }
                Expr::Array(items) => Ok(merged_operands(checker, items.iter())?
                    .map(|element| Type::array(element, items.len()))),
                Expr::If {
                    then_value,
                    else_value,
                    ..
                } => merged_operands(
                    checker,
                    [then_value.as_ref(), else_value.as_ref()].into_iter(),
                ),
                Expr::Match { arms, .. } => {
                    merged_operands(checker, arms.iter().map(|arm| &arm.value))
                }
                Expr::Bool(_) => Ok(Some(Type::Bool)),
                Expr::Literal { ty: Some(ty), .. } => {
                    let ty = match (ty, checker.type_bindings()) {
                        (Type::Named(name), Some(bindings)) => bindings.get(name),
                        _ => Some(ty),
                    };
                    Ok(ty.filter(|ty| bits(ty).is_some()).cloned())
                }
                _ => {
                    if let Some((_, ty)) = checker.reference_type(expr) {
                        Ok(Some(ty.clone()))
                    } else {
                        minimum_operand_type(expr, checker.common_widths())
                    }
                }
            }
        }
        fn merged_operands<'e>(
            checker: &BodyChecker<'_, '_>,
            mut items: impl Iterator<Item = &'e Expr>,
        ) -> Result<Option<Type>, String> {
            let Some(first) = items.next() else {
                return Ok(None);
            };
            let Some(mut ty) = operand(checker, first)? else {
                return Ok(None);
            };
            for item in items {
                if !operand(checker, item)?.is_some_and(|other| merge(&mut ty, &other)) {
                    return Ok(None);
                }
            }
            Ok(Some(ty))
        }
        if !items
            .iter()
            .any(|item| self.contains_inferred_aggregate(item))
        {
            return Ok(None);
        }
        let Some(mut ty) = merged_operands(self, items.iter().copied())? else {
            return Ok(None);
        };
        unify_inferred_members(&mut ty, items, &self.locals)?;
        Ok(Some(ty))
    }

    /// Check values against a common type, including the corresponding
    /// members of nested aggregate literals. Keep the resulting values in
    /// source order and reuse the expression that supplied a concrete type.
    fn unify_values(&mut self, items: &[&Expr]) -> Result<Vec<TypedExpr>, String> {
        // Matches and aggregate loop seeds put the whole group in DSLX value
        // context. Keep their result arms and seeds visible to sibling operands
        // when a compile-time match selected them in a block.
        if items.iter().any(|expr| {
            matches!(expr, Expr::SelectedMatchArm(inner)
            if matches!(inner.as_ref(), Expr::Match { .. })
                || inner.unannotated_loop_seed().is_some_and(has_aggregate_literal))
        }) {
            let items: Vec<_> = items
                .iter()
                .map(|expr| match expr {
                    Expr::SelectedMatchArm(inner) => inner.as_ref(),
                    _ => *expr,
                })
                .collect();
            return self.with_dslx_value_context(|checker| checker.unify_values(&items));
        }
        if items.iter().any(|expr| {
            expr.unannotated_loop_seed()
                .is_some_and(has_aggregate_literal)
        }) {
            return self.with_dslx_value_context(|checker| checker.unify_loop_seeds(items));
        }
        if self.dslx_widths().is_none()
            && items.iter().any(|item| matches!(item, Expr::Match { .. }))
        {
            return self.with_dslx_value_context(|checker| checker.unify_values(items));
        }
        if items.iter().any(|e| e.needs_scope_preparation()) {
            return self.with_scoped_results(items, Self::unify_values);
        }
        if (items.len() > 1 && items.iter().any(|e| matches!(e, Expr::Range { .. })))
            || (items.iter().any(|e| self.contains_inferred_aggregate(e))
                && items.iter().any(|e| has_aggregate_literal(e)))
        {
            return self.with_aggregate_operands(items, Self::unify_prepared_values);
        }
        self.unify_prepared_values(items)
    }

    /// Use a complete sibling row for the length and any written element for
    /// type inference, e.g. `[[x, ...], [1, 2]]` with `x: u8`.
    fn check_array_rows(
        &mut self,
        items: &[&Expr],
        rows: Vec<(&[Expr], bool)>,
        check_elements: impl FnOnce(&mut Self, &[&Expr]) -> Result<Option<Vec<TypedExpr>>, String>,
    ) -> Result<Option<Vec<TypedExpr>>, String> {
        let Some(length) = rows
            .iter()
            .find_map(|(row, fill)| (!fill).then_some(row.len()))
        else {
            // A caller may still obtain the complete array type from another
            // argument.
            return Ok(None);
        };
        let fields: Vec<_> = rows.iter().flat_map(|(row, _)| row.iter()).collect();
        let Some(fields) = check_elements(self, &fields)? else {
            return Ok(None);
        };
        let ty = Type::array(fields[0].ty.clone(), length);
        self.structs.validate_type(&ty)?;
        let mut fields = fields.into_iter();
        items
            .iter()
            .zip(rows)
            .map(|(expr, (row, fill))| {
                self.check_array_length(row.len(), length, fill, 0)?;
                self.finish_expr(
                    expr,
                    None,
                    ty.clone(),
                    K::Array(fields.by_ref().take(row.len()).collect()),
                )
            })
            .collect::<Result<_, _>>()
            .map(Some)
    }

    /// Elaborate operands while any concrete anchors and lexical scope aliases
    /// from preparation are still available.
    fn unify_prepared_values(&mut self, items: &[&Expr]) -> Result<Vec<TypedExpr>, String> {
        if let Some(ty) = self.bound_aggregate_hint(items)? {
            return items
                .iter()
                .map(|item| self.expr(item, Some(&ty)))
                .collect();
        }
        let first_has_type = !self.contains_inferred_aggregate(items[0])
            && self.has_concrete_element_type(items[0])?;
        if !first_has_type
            && items
                .iter()
                .any(|item| matches!(item, Expr::If { .. } | Expr::Match { .. }))
        {
            return self.check_result_branches(items, Self::unify_values);
        }
        if !first_has_type
            && let Expr::Tuple(first) = items[0]
            && let Some(tuples) = items
                .iter()
                .map(|item| match item {
                    Expr::Tuple(fields) if fields.len() == first.len() => Some(fields.as_slice()),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()
        {
            return self
                .check_tuple_results(&tuples, |checker, _, fields| checker.unify_values(fields));
        }
        if !first_has_type
            && let Some(rows) = items
                .iter()
                .map(|item| item.unannotated_array())
                .collect::<Option<Vec<_>>>()
            && let Some(arrays) = self.check_array_rows(items, rows, |checker, fields| {
                if fields.is_empty() {
                    return Err("empty array literal requires an array type".into());
                }
                checker.unify_values(fields).map(Some)
            })?
        {
            return Ok(arrays);
        }
        let hint = if first_has_type {
            CommonTypeHint::FromExpr(0)
        } else {
            if let Some(values) = self.infer_struct_siblings(items, None)? {
                return Ok(values);
            }
            self.common_hint(items)?
        };
        match hint {
            CommonTypeHint::Inferred(ty) => items
                .iter()
                .map(|item| self.expr(item, Some(&ty)))
                .collect(),
            CommonTypeHint::FromExpr(i) => {
                let anchor = self.expr(items[i], None)?;
                if let Some(widths) = self.dslx_widths() {
                    check_result_width(items, &anchor.ty, Some(widths), &|| {
                        self.zero_calls_function()
                    })?;
                }
                self.check_siblings(items, i, anchor)
            }
        }
    }

    /// Check all branch results together, then rebuild their typed selectors.
    fn check_result_branches(
        &mut self,
        items: &[&Expr],
        check: impl FnOnce(&mut Self, &[&Expr]) -> Result<Vec<TypedExpr>, String>,
    ) -> Result<Vec<TypedExpr>, String> {
        let (selectors, branches) = self.result_branches(items)?;
        let values = check(self, &branches)?;
        self.rebuild_branch_results(items, selectors, values)
    }

    /// Separate branch selectors from their results so all results can share
    /// the same type evidence.
    fn result_branches<'e>(
        &mut self,
        items: &[&'e Expr],
    ) -> Result<(Vec<BranchSelector>, Vec<&'e Expr>), String> {
        let mut branches = Vec::new();
        let mut selectors = Vec::new();
        for item in items {
            match item {
                Expr::If {
                    condition,
                    then_value,
                    else_value,
                } => {
                    let cond = self.expr(condition, Some(&Type::Bool))?;
                    selectors.push(BranchSelector::If(
                        self.guard_if(cond, [then_value, else_value]),
                    ));
                    branches.extend([then_value.as_ref(), else_value.as_ref()]);
                }
                Expr::Match { subject, arms } => {
                    let mut selector = self.match_selector(subject, arms)?;
                    self.guard_match(&mut selector, arms);
                    selectors.push(BranchSelector::Match(selector));
                    branches.extend(arms.iter().map(|arm| &arm.value));
                }
                _ => {
                    selectors.push(BranchSelector::Value);
                    branches.push(*item);
                }
            }
        }
        Ok((selectors, branches))
    }

    /// Attach checked results to the original branch selectors.
    fn rebuild_branch_results(
        &mut self,
        items: &[&Expr],
        selectors: Vec<BranchSelector>,
        values: Vec<TypedExpr>,
    ) -> Result<Vec<TypedExpr>, String> {
        let mut branches = values.into_iter();
        selectors
            .into_iter()
            .zip(items)
            .map(|(selector, expr)| {
                let value = match selector {
                    BranchSelector::Value => {
                        return Ok(branches.next().expect("one value per item"));
                    }
                    BranchSelector::Match(selector) => selector.with_values(&mut branches),
                    BranchSelector::If(condition) => {
                        let then_value = branches.next().expect("then branch");
                        let else_value = branches.next().expect("else branch");
                        TypedExpr {
                            ty: then_value.ty.clone(),
                            kind: K::If {
                                condition: Box::new(condition),
                                then_value: Box::new(then_value),
                                else_value: Box::new(else_value),
                            },
                        }
                    }
                };
                self.assertion_guards.leave(expr);
                self.generated_expr(value)
            })
            .collect()
    }

    /// Check each column of same-arity tuple constructors as one type group.
    fn check_tuple_results(
        &mut self,
        tuples: &[&[Expr]],
        mut check: impl FnMut(&mut Self, usize, &[&Expr]) -> Result<Vec<TypedExpr>, String>,
    ) -> Result<Vec<TypedExpr>, String> {
        let arity = tuples[0].len();
        let mut values: Vec<_> = tuples.iter().map(|_| Vec::with_capacity(arity)).collect();
        let mut types = Vec::with_capacity(arity);
        for i in 0..arity {
            let fields: Vec<_> = tuples.iter().map(|tuple| &tuple[i]).collect();
            let fields = check(self, i, &fields)?;
            types.push(fields[0].ty.clone());
            for (tuple, field) in values.iter_mut().zip(fields) {
                tuple.push(field);
            }
        }
        let ty = Type::Tuple(types);
        values
            .into_iter()
            .map(|fields| {
                self.generated_expr(TypedExpr {
                    ty: ty.clone(),
                    kind: K::Tuple(fields),
                })
            })
            .collect()
    }

    /// An aggregate carry may obtain different field types from different
    /// siblings. Unify its seed once and use the resulting value for the loop.
    fn unify_loop_seeds(&mut self, items: &[&Expr]) -> Result<Vec<TypedExpr>, String> {
        let (seeds, loops): (Vec<_>, Vec<_>) = items
            .iter()
            .map(|expr| match expr.unannotated_loop_seed() {
                Some(seed) if has_aggregate_literal(seed) => (seed, Some(*expr)),
                _ => (*expr, None),
            })
            .unzip();
        let values = self.unify_values(&seeds)?;
        loops
            .into_iter()
            .zip(values)
            .map(|(expr, value)| match expr {
                Some(Expr::For(fold)) => self.counted_for(fold, CarryContext::Prepared(value)),
                Some(Expr::UnrollFor(fold)) => {
                    self.unroll(fold, CarryContext::Prepared(value), false)
                }
                Some(_) => unreachable!("only loop expressions have accumulator seeds"),
                None => Ok(value),
            })
            .collect()
    }

    /// Check the other expressions against the anchor, returning each checked
    /// value in source order without evaluating the anchor a second time.
    fn check_siblings(
        &mut self,
        items: &[&Expr],
        index: usize,
        anchor: TypedExpr,
    ) -> Result<Vec<TypedExpr>, String> {
        let ty = anchor.ty.clone();
        let mut values = Vec::with_capacity(items.len());
        for item in &items[..index] {
            values.push(self.expr_in_group(item, Some(&ty))?);
        }
        values.push(anchor);
        for item in &items[index + 1..] {
            values.push(self.expr_in_group(item, Some(&ty))?);
        }
        Ok(values)
    }

    /// Use DSLX inference for new value expressions in either kind of body.
    fn with_dslx_value_context<T>(
        &mut self,
        check: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let outer = std::mem::replace(&mut self.dslx_value_context, true);
        let result = check(self);
        self.dslx_value_context = outer;
        result
    }

    /// Resolve the spelling shared by the zero intrinsic and a function.
    fn zero_calls_function(&self) -> Result<bool, String> {
        self.callee_binding("zero!").check_typed_zero()?;
        match self.kind {
            _ if self.has_local_name("zero!") => Err("'zero!' names a local value here".into()),
            _ if self.structs.enums.contains_key(&self.zero_binding)
                || self
                    .decls
                    .type_aliases
                    .contains_key(self.zero_binding.as_str())
                || self
                    .resolver
                    .lookup_enum_prefix(&self.zero_binding)?
                    .is_some_and(|(module, name)| {
                        self.resolver.is_enum_or_alias(&module, &name)
                    }) =>
            {
                if self.decls.visible(
                    &self.zero_binding,
                    self.function_position.or(self.block_position),
                ) {
                    Err("type 'zero!' cannot be called as a function".into())
                } else {
                    Ok(false)
                }
            }
            BodyKind::Function => Ok(self
                .decls
                .visible(&self.zero_binding, self.function_position)
                && (self.decls.declares_function(&self.zero_binding)
                    || self.resolver.lookup(&self.zero_binding)?.is_some())),
            // Only a local function can override zero! in a BX block.
            BodyKind::Block => Ok(self
                .decls
                .function_templates
                .contains_key(self.zero_binding.as_str())
                || self
                    .decls
                    .functions
                    .get(self.zero_binding.as_str())
                    .is_some_and(|f| f.local)),
        }
    }

    /// The subject and literal patterns share one type. An explicitly typed
    /// endpoint can supply the width for an otherwise untyped subject.
    fn match_selector(
        &mut self,
        subject: &Expr,
        arms: &[MatchArm],
    ) -> Result<MatchSelector, String> {
        self.with_match_bytecode(|checker| {
            checker.with_prepared_value(subject, |checker, subject| {
                checker.check_match_selector(subject, arms, MatchKind::Runtime)
            })
        })
    }

    /// Infer a prepared subject and check all of its patterns before checking
    /// any arm results.
    fn check_match_selector(
        &mut self,
        subject: &Expr,
        arms: &[MatchArm],
        kind: MatchKind,
    ) -> Result<MatchSelector, String> {
        let operands = match_operands(subject, arms, |name| {
            let head = name.split_once("::").map_or(name, |(head, _)| head);
            if self.has_local_name(head) {
                if let Some(TypedExpr {
                    kind: K::Call { name: target, .. },
                    ..
                }) = self.lexical_value(name)
                    && target == crate::typed::DEFERRED_CALLBACK_VALUE
                {
                    self.deferred_callback_declaration = true;
                    return Err("match pattern requires a specialized callback".into());
                }
                return Ok(self.locals.is_constant(name)
                    || (head != name
                        && self.locals.alias(head).is_some()
                        && self.is_type_member_name(name)?));
            }
            Ok(self.callback_index(head).is_none() && self.is_constant_pattern(name)?)
        })?;
        if arms
            .iter()
            .flat_map(|arm| &arm.patterns)
            .any(|p| matches!(p, MatchPattern::Tuple(_)))
        {
            let subject = self.tuple_match_subject(subject, arms)?;
            return self.finish_aggregate_match(subject, arms, kind);
        }
        let mut values = self.check_match_values(&operands)?;
        let subject = values.next().expect("subject is the first operand");
        let patterns = match &subject.ty {
            Type::Enum { name, .. } => {
                let def = self
                    .structs
                    .enums
                    .get(name)
                    .ok_or_else(|| format!("unknown enum '{name}'"))?;
                match_patterns::check_enum_patterns(def, &subject.ty, arms, values, kind)?
            }
            Type::Tuple(_) | Type::Array { .. } | Type::Named(_) => {
                return self.finish_aggregate_match(subject, arms, kind);
            }
            _ => match_patterns::check_patterns(&subject.ty, arms, values, kind)?,
        };
        Ok(MatchSelector { subject, patterns })
    }

    /// A scalar subject and its literal patterns share a type group, including
    /// the signed width constraints preceding a deferred call.
    fn check_match_values(
        &mut self,
        operands: &[&Expr],
    ) -> Result<std::vec::IntoIter<TypedExpr>, String> {
        let values = self.check_results(operands, None)?;
        check_match_operand_width(operands, &values[0].ty, self.dslx_widths(), &|| {
            self.zero_calls_function()
        })?;
        Ok(values.into_iter())
    }

    /// Check the alternatives of a value-producing expression as one result
    /// group. Aggregate literals can obtain their member types from later arms.
    /// The enclosing expression must include all arms when checking the
    /// inferred width of a prefix of signed and unsigned literals.
    fn check_results(
        &mut self,
        items: &[&Expr],
        expected: Option<&Type>,
    ) -> Result<Vec<TypedExpr>, String> {
        if expected.is_none() && items.iter().any(|e| e.needs_scope_preparation()) {
            return self.with_scoped_results(items, |checker, items| {
                checker.check_results(items, expected)
            });
        }
        if expected.is_none()
            && (items.iter().any(|e| has_aggregate_literal(e))
                || items
                    .iter()
                    .any(|e| matches!(e, Expr::If { .. } | Expr::Match { .. }))
                    && items.iter().any(|e| self.contains_inferred_aggregate(e)))
        {
            return self.unify_values(items);
        }
        if expected.is_none()
            && let Some(values) = self.infer_struct_siblings(items, None)?
        {
            return Ok(values);
        }
        let (index, anchor) = self.result_anchor(items, expected)?;
        self.check_siblings(items, index, anchor)
    }

    /// Start at the first result with a concrete type, or check the final
    /// result against the group's minimum if all results are implicit.
    fn result_anchor(
        &mut self,
        items: &[&Expr],
        expected: Option<&Type>,
    ) -> Result<(usize, TypedExpr), String> {
        let first = items
            .first()
            .ok_or("expected at least one result expression")?;
        if let Some(ty) = expected {
            return Ok((0, self.expr_in_group(first, Some(ty))?));
        }
        if let Some(ty) = self.bound_aggregate_hint(items)? {
            return Ok((0, self.expr_in_group(first, Some(&ty))?));
        }
        match self.common_hint(items)? {
            CommonTypeHint::FromExpr(i) => {
                let anchor = self.expr_in_group(items[i], None)?;
                if let Some(widths) = self.dslx_widths() {
                    check_result_width(items, &anchor.ty, Some(widths), &|| {
                        self.zero_calls_function()
                    })?;
                }
                Ok((i, anchor))
            }
            CommonTypeHint::Inferred(ty) => {
                let i = items.len() - 1;
                Ok((i, self.expr_in_group(items[i], Some(&ty))?))
            }
        }
    }

    /// Hardware instances require a structural binding in a block.
    fn block_in_value_error(&self, name: &str) -> String {
        if self.kind == BodyKind::Function {
            format!("pure function cannot call block '{name}'")
        } else {
            format!(
                "call to block '{name}' must directly initialize an unconditional top-level let or unrolled let, or supply a structural unroll_map! result, optionally through const if or const match"
            )
        }
    }

    /// Resolve a method on the concrete receiver, keeping the checked value
    /// so a chained call elaborates each receiver exactly once.
    fn method_call(&mut self, selector: &LocatedName, args: &[Expr]) -> Result<(Type, K), String> {
        let name = &selector.name;
        let (receiver, args) = args
            .split_first()
            .ok_or("method call requires a receiver")?;
        let receiver = self.expr(receiver, None)?;
        let Type::Named(record) = &receiver.ty else {
            return Err(format!(
                "method '{name}' requires a struct receiver, got {}",
                receiver.ty
            ));
        };
        let callee = Function::method_name(record, name);
        let caller = self.warning_owner.and_then(library_subject);
        let owner = library_subject(&callee);
        // A generic caller can receive a type from another module. Only
        // declarations in the same source file have a meaningful order.
        if owner == caller {
            let position = if self.decls.ordered_modules.contains(&caller) {
                self.function_position.or(self.block_position)
            } else {
                self.function_position
            };
            if !self.decls.visible(&callee, position) {
                return Err(format!("method '{callee}' is declared later in the module"));
            }
        }
        let f = self
            .decls
            .functions
            .get(callee.as_str())
            .filter(|f| f.params.first().is_some_and(|p| p.ty == receiver.ty))
            .ok_or_else(|| format!("struct '{record}' has no method '{name}'"))?;
        if !f.public && owner != caller {
            return Err(format!(
                "method '{name}' is private to module '{}'",
                owner.unwrap_or("<root>")
            ));
        }
        let (ty, call) = self.direct_function_call(&callee, f, args, Some(receiver))?;
        if let Some(types) = &mut self.binding_types {
            types.record_member(&selector.location, owner, &f.location, &ty);
        }
        Ok((ty, call))
    }

    /// Resolve a local or extern signature or infer an imported DSLX
    /// specialization.
    fn function_call(
        &mut self,
        expr: &Expr,
        name: &str,
        args: &[Expr],
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let parametrics = match expr {
            Expr::ParametricCall { parametrics, .. } => parametrics.as_slice(),
            _ => &[],
        };
        let callee = self.callee_binding(name);
        self.check_call_parametrics(name, callee, parametrics)?;
        match callee {
            CalleeBinding::Local(local) => {
                let head = local.split_once("::").map_or(local, |(head, _)| head);
                let source = scope::source_binding_name(head, &self.scope_alias_names);
                if head != local
                    && let Some(binding) = self.locals.get(head)
                {
                    if binding.is_callback() {
                        return Err(format!(
                            "callable parameter '{source}' may only be used as a callee"
                        ));
                    }
                    if binding.as_alias().is_some() {
                        return Err(format!("'{source}' names a local type here"));
                    }
                }
                if self.locals.is_loop_value(local) {
                    return Err(format!("'{source}' names a loop-local value"));
                }
                return Err(format!("'{source}' names a local value here"));
            }
            CalleeBinding::Callback(index) => return self.call_formal(index, args),
            CalleeBinding::TypeParameter(name) => {
                return Err(format!("'{name}' names a type parameter here"));
            }
            CalleeBinding::Declaration(_, ModuleBinding::Builtin("map")) => {
                let args = match expr {
                    Expr::MapBeforeUse { builtin_args, .. } => builtin_args
                        .as_deref()
                        .ok_or("invalid operand syntax for the built-in map")?,
                    _ => args,
                };
                return self.with_dslx_value_context(|checker| checker.named_array_map(expr, args));
            }
            CalleeBinding::Declaration(_, ModuleBinding::Builtin(builtin)) => {
                return self.builtin_call(builtin, args, expected);
            }
            CalleeBinding::Declaration(_, ModuleBinding::Block { .. }) => {
                if !parametrics.is_empty() {
                    let types = parametrics
                        .iter()
                        .map(|p| self.is_type_actual(p))
                        .collect::<Vec<_>>();
                    self.check_block_call_signature(name, &types)?;
                }
                return Err(self.block_in_value_error(name));
            }
            CalleeBinding::Unbound(_)
                if !self.decls.visible(name, self.function_position)
                    && (!parametrics.is_empty() || self.warning_owner != Some(name)) =>
            {
                return Err(format!("function '{name}' is declared later in the module"));
            }
            CalleeBinding::Declaration(
                _,
                ModuleBinding::Function | ModuleBinding::Import { .. },
            ) => {
                // Only these bindings can have a callable signature below.
            }
            _ if !parametrics.is_empty() => {
                return Err(format!(
                    "'{name}' is not a function with callable parameters"
                ));
            }
            _ => {
                return Err(callee
                    .type_call_error()
                    .unwrap_or_else(|| format!("unknown function '{name}'")));
            }
        }
        if let CalleeBinding::Declaration(_, ModuleBinding::Import { .. }) = callee
            && let Some((subject, function)) = self.resolver.lookup(name)?
        {
            if !parametrics.is_empty() {
                self.resolver.check_function_name(&subject, &function)?;
                if !self.resolver.function_has_parametrics(&subject, &function) {
                    return Err(callables::non_parametric(name));
                }
                let value = self.contextual_import_call(&subject, &function, parametrics, args)?;
                return Ok((value.ty, value.kind));
            }
            let spelling = module_bindings::spelling(name);
            if is_call_builtin(spelling) && self.resolver.has_public_type(&subject, &function) {
                let kind = if self.resolver.is_enum_type(&subject, &function) {
                    "enum"
                } else if self.resolver.is_struct_type(&subject, &function) {
                    "struct"
                } else {
                    "type"
                };
                return Err(format!(
                    "{kind} '{spelling}' cannot be called as a function"
                ));
            }
            // Only a standalone integer needs this extra context. A compound
            // argument like `1 + 2` can supply its own width to a generic.
            if args.iter().any(|arg| {
                matches!(arg, Expr::Literal { ty: None, .. }) || self.needs_contextual_import(arg)
            }) {
                let value = self.contextual_import_call(&subject, &function, &[], args)?;
                return Ok((value.ty, value.kind));
            }
            let args = args
                .iter()
                .enumerate()
                .map(|(i, arg)| {
                    self.expr(arg, None)
                        .map_err(|e| format!("argument {}, call to '{name}': {e}", i + 1))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let types = args.iter().map(|arg| arg.ty.clone()).collect();
            let (id, ty) = self.resolver.resolve(&subject, &function, types)?;
            self.structs.update_imports(self.resolver)?;
            self.structs.validate_type(&ty)?;
            return Ok((ty, K::ImportedCall { id, args }));
        }
        if !parametrics.is_empty()
            || self
                .decls
                .function_templates
                .get(name)
                .is_some_and(|f| f.has_inferred_parametrics())
        {
            return self.parametric_call(name, parametrics, args, expected);
        }
        let (&callee, f) = self
            .decls
            .functions
            .get_key_value(name)
            .ok_or_else(|| format!("unknown function '{name}'"))?;
        if !f.callback_params.is_empty() {
            return Err(format!(
                "'{name}' requires {} callable arguments",
                f.callback_params.len()
            ));
        }
        self.direct_function_call(callee, f, args, None)
    }

    /// Check the remaining operands of an ordinary function or method call.
    fn direct_function_call(
        &mut self,
        callee: &str,
        f: &FunctionInterface,
        args: &[Expr],
        receiver: Option<TypedExpr>,
    ) -> Result<(Type, K), String> {
        if f.local && self.kind == BodyKind::Function {
            self.local_callees.insert(callee.to_owned());
        }
        // BX block-to-extern calls use their declared port width as context.
        // Restore the outer argument's rules after checking a nested call.
        let dslx_arguments = f.local || self.kind == BodyKind::Function;
        let params = if receiver.is_some() {
            &f.params[1..]
        } else {
            &f.params
        };
        let mut args = self.call_arguments(
            callee,
            args,
            params.iter().map(|p| (p.binding_name(), &p.ty)),
            dslx_arguments,
        )?;
        if let Some(receiver) = receiver {
            args.insert(0, receiver);
        }
        Ok((
            f.result.clone(),
            K::Call {
                name: callee.to_owned(),
                args,
            },
        ))
    }

    /// Evaluate slice bounds and width-slice dimensions at their DSLX
    /// storage widths. With `#[allow(local_let_as_const)]` and `let N = 5`,
    /// `-N` wraps in u3.
    fn dimension_expr(
        &mut self,
        expr: &Expr,
        context: &mut SliceContext<'_>,
    ) -> Result<TypedExpr, String> {
        if let Some((_, value)) = context
            .witness
            .take_if(|(source, _)| std::ptr::eq(*source, expr))
        {
            return Ok(value);
        }
        let (signed, context_width) = bits(&context.ty).expect("bit context for a slice operand");
        match expr {
            Expr::SelectedMatchArm(value) => {
                self.with_dslx_value_context(|checker| checker.dimension_expr(value, context))
            }
            Expr::ConstMatch { subject, arms } => self.with_scope_aliases(|checker| {
                let arm = checker.const_match_arm(subject, arms)?;
                checker.with_dslx_value_context(|checker| checker.dimension_expr(&arm, context))
            }),
            Expr::ConstIf {
                condition,
                then_value,
                else_value,
            } => {
                let arm = self.const_if_arm(condition, then_value, else_value)?;
                self.dimension_expr(arm, context)
            }
            Expr::Match { subject, arms } => self.with_dslx_value_context(|checker| {
                if arms.iter().any(MatchArm::has_bindings) {
                    return checker.with_scope_aliases(|checker| {
                        let value = checker.prepare_bound_match(subject, arms)?;
                        checker.dimension_expr(&value, context)
                    });
                }
                let selector = checker.match_selector(subject, arms)?;
                let subject = checker
                    .checked_constant(&selector.subject)?
                    .ok_or("slice type dimension must be a compile-time constant")?;
                let selected = selector.selected_arm(&subject)?;
                let values = arms
                    .iter()
                    .map(|arm| checker.dimension_expr(&arm.value, context))
                    .collect::<Result<Vec<_>, _>>()?;
                let ty = values[selected].ty.clone();
                let mut value = selector.with_values(&mut values.into_iter());
                value.ty = ty;
                Ok(value)
            }),
            Expr::If {
                condition,
                then_value,
                else_value,
            } => {
                // The chosen branch's physical width is preserved when it
                // becomes an operand of further constexpr arithmetic.
                let condition = self.expr(condition, Some(&Type::Bool))?;
                let select_then = self
                    .checked_constant(&condition)?
                    .ok_or("slice type dimension must be a compile-time constant")?
                    .to_bool()
                    .map_err(|e| e.to_string())?;
                let then_value = self.dimension_expr(then_value, context)?;
                let else_value = self.dimension_expr(else_value, context)?;
                let ty = if select_then {
                    &then_value.ty
                } else {
                    &else_value.ty
                };
                Ok(TypedExpr {
                    ty: ty.clone(),
                    kind: K::If {
                        condition: Box::new(condition),
                        then_value: Box::new(then_value),
                        else_value: Box::new(else_value),
                    },
                })
            }
            Expr::Unary { op, value } => {
                let value = self.dimension_expr(value, context)?;
                Ok(TypedExpr {
                    ty: value.ty.clone(),
                    kind: K::Unary {
                        op: *op,
                        value: Box::new(value),
                    },
                })
            }
            Expr::Binary { op, left, right }
                if has_common_bit_type(*op) || matches!(op, BinaryOp::Shl | BinaryOp::Shr) =>
            {
                let left = self.dimension_expr(left, context)?;
                let right = if has_common_bit_type(*op) {
                    let right = self.dimension_expr(right, context)?;
                    if !compatible(&left.ty, &right.ty) {
                        return Err(format!(
                            "'{op}' in slice dimension requires matching operand types, got {} and {}",
                            left.ty, right.ty
                        ));
                    }
                    right
                } else {
                    // DSLX checks the shift against the dimension's required
                    // type, then evaluates it on the selected physical bits.
                    self.shift_distance(right, context_width)?
                };
                Ok(TypedExpr {
                    ty: left.ty.clone(),
                    kind: K::Binary {
                        op: *op,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                })
            }
            _ => {
                let bound = if signed {
                    // A slice gives an inferred name a signed type at the
                    // reference, but reads its original constexpr value.
                    matches!(expr, Expr::Name(name) if self.locals.widths(name).is_some())
                } else {
                    context_operands(expr, &self.locals, context_width)? == ContextOperands::Bound
                };
                self.expr(expr, (!bound).then_some(&context.ty))
            }
        }
    }

    /// Evaluate an unsigned DSLX type dimension under its required bit width.
    fn slice_dimension(&mut self, expr: &Expr, context_width: usize) -> Result<usize, String> {
        let dimension = self.without_runtime_assertions(|checker| {
            checker.dimension_expr(
                expr,
                &mut SliceContext {
                    ty: Type::unsigned(context_width),
                    witness: None,
                },
            )
        })?;
        if !dimension.has_constant_inputs(&self.constexpr_names) {
            return Err("slice type dimension must be a compile-time constant".into());
        }
        let value = self
            .checked_constant(&dimension)?
            .ok_or("slice type dimension must be a compile-time constant")?;
        ir_bits_to_usize(value.as_bits().map_err(|e| e.to_string())?)
            .ok_or("slice type dimension does not fit usize".into())
    }

    /// Resolve the bit type after `+:`, including constant width and signedness
    /// expressions.
    fn slice_result_type(&mut self, width: &WidthSliceType) -> Result<Type, String> {
        match width {
            WidthSliceType::Concrete(ty) => self.source_type(ty),
            WidthSliceType::Bits { signed, bit_count } => self.slice_bits_type(signed, bit_count),
        }
    }

    fn slice_bits_type(&mut self, signed: &Expr, bit_count: &Expr) -> Result<Type, String> {
        Ok(Type::Bits {
            signed: self.slice_dimension(signed, 1)? != 0,
            width: self.slice_dimension(bit_count, 32)?,
        })
    }

    /// In a self-determined expression, bare numbers take the smallest common
    /// type that fits.
    fn inferred_expr(&mut self, expr: &Expr) -> Result<TypedExpr, String> {
        let minimum = minimum_type(expr)?;
        self.expr(expr, minimum.as_ref())
    }

    /// Unify same-type operands using the result context, an explicit operand,
    /// or their minimum widths.
    fn pair(
        &mut self,
        left: &Expr,
        right: &Expr,
        expected: Option<&Type>,
    ) -> Result<(TypedExpr, TypedExpr), String> {
        if expected.is_none() && (has_aggregate_literal(left) || has_aggregate_literal(right)) {
            let [left, right] = self
                .unify_values(&[left, right])?
                .try_into()
                .expect("one typed expression per operand");
            return Ok((left, right));
        }
        let (index, anchor) = self.result_anchor(&[left, right], expected)?;
        if index == 0 {
            let r = self.expr_in_group(right, Some(&anchor.ty))?;
            Ok((anchor, r))
        } else {
            let l = self.expr_in_group(left, Some(&anchor.ty))?;
            Ok((l, anchor))
        }
    }

    /// Comparison operands infer their shared type independently of the
    /// boolean result. Keep any scoped bindings available to that inference.
    fn comparison_pair(
        &mut self,
        left: &Expr,
        right: &Expr,
    ) -> Result<(TypedExpr, TypedExpr), String> {
        self.with_prepared_pair(left, right, |checker, lhs, rhs| {
            let (l, r) = checker.pair(lhs, rhs, None)?;
            if checker.dslx_widths().is_none() {
                check_result_width(&[lhs, rhs], &l.ty, None, &|| checker.zero_calls_function())?;
            }
            Ok((l, r))
        })
    }

    /// Use the index context's standard width only when all its operands are
    /// unsized.
    fn unsigned_index(
        &mut self,
        expr: &Expr,
        standard_width: Option<usize>,
    ) -> Result<TypedExpr, String> {
        let v = self.with_prepared_value(expr, |checker, expr| {
            let hint = match standard_width {
                Some(width) => {
                    let operands = context_operands(expr, &checker.locals, width)?;
                    (operands == ContextOperands::Inline).then_some(Type::unsigned(width))
                }
                None => minimum_type(expr)?,
            };
            checker.expr(expr, hint.as_ref())
        })?;
        if !bits(&v.ty).is_some_and(|(s, _)| !s) {
            return Err(format!("expected unsigned index, got {}", v.ty));
        }
        Ok(v)
    }

    /// Check the independently typed shift distance against the left operand.
    fn shift_distance(&mut self, expr: &Expr, width: usize) -> Result<TypedExpr, String> {
        let right = self.unsigned_index(expr, None)?;
        if matches!(expr, Expr::Literal { .. } | Expr::Bool(_))
            && let K::Literal(value) = &right.kind
            && ir_bits_to_usize(value.as_bits().map_err(|e| e.to_string())?)
                .is_none_or(|shift| shift > width)
        {
            return Err(format!("literal shift amount exceeds input width {width}"));
        }
        Ok(right)
    }

    /// Select operator signatures before lowering erases signedness and nominal
    /// types.
    fn binary(
        &mut self,
        op: BinaryOp,
        left: &Expr,
        right: &Expr,
        expected: Option<&Type>,
    ) -> Result<(Type, K), String> {
        let (ty, l, r) = match op {
            BinaryOp::Shl | BinaryOp::Shr => {
                let l = self.expr_in_group(left, expected)?;
                let (_, width) =
                    bits(&l.ty).ok_or_else(|| format!("'{op}' requires a bit value"))?;
                let r = self.shift_distance(right, width)?;
                (l.ty.clone(), l, r)
            }
            BinaryOp::Concat => {
                // DSLX infers each operand independently, including array
                // literals. The result type does not size their elements.
                let l = self.inferred_expr(left)?;
                let r = self.inferred_expr(right)?;
                let ty = concat_type(&l.ty, &r.ty)?;
                self.structs.validate_type(&ty)?;
                (ty, l, r)
            }
            BinaryOp::Eq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge => {
                let (l, r) = self.comparison_pair(left, right)?;
                if !matches!(op, BinaryOp::Eq | BinaryOp::Ne) && bits(&l.ty).is_none() {
                    if matches!(l.ty, Type::Enum { .. }) {
                        return Err(format!(
                            "ordered comparison of enum values requires an explicit cast to bits before '{op}'"
                        ));
                    }
                    return Err(format!("comparison '{op}' requires bit operands"));
                }
                (Type::Bool, l, r)
            }
            BinaryOp::LogicalAnd | BinaryOp::LogicalOr => {
                let (l, r) = self.pair(left, right, Some(&Type::Bool))?;
                (Type::Bool, l, r)
            }
            BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::Mod
            | BinaryOp::And
            | BinaryOp::Or
            | BinaryOp::Xor => {
                let (l, r) = self.pair(left, right, expected)?;
                if bits(&l.ty).is_none() {
                    return Err(format!("'{op}' requires bit operands, got {}", l.ty));
                }
                (l.ty.clone(), l, r)
            }
        };
        Ok((
            ty,
            K::Binary {
                op,
                left: Box::new(l),
                right: Box::new(r),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Bindings, BlockParametricArguments, BlockSpecializations, BlockTemplate, BodyChecker,
        BodyKind, BoundParametricValue, CheckedModule, CheckedStmtKind, ConstantBinding,
        Declarations, ImportOptions, ImportResolver, MAX_ELABORATION_DEPTH, MAX_TYPE_SIZE,
        StructTable, TypeResolver, check_module,
    };
    use crate::ast::{BindingPattern, Expr, ScopeStatement, Stmt, Type};
    use crate::layout::Layouts;
    use crate::parser::parse_module;
    use crate::typed::{constant_work, value_layout_work};
    use crate::{ResetBehavior, compile, empty_package, lower_module};
    use std::rc::Rc;
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_value_utils::zero_ir_value_for_type;

    fn check_bx(source: &str) -> Result<CheckedModule, String> {
        check_module(&parse_module(source)?)
    }

    #[test]
    fn cached_block_specializations_charge_values_and_nominal_type_names() -> Result<(), String> {
        let module = parse_module(
            r#"
struct Config { count: u32, enabled: bool }
block stage<T, C: T>(x: T) -> bool { true }
"#,
        )?;
        let decls = Declarations::default();
        let mut resolver = ImportResolver::new(&[], &ImportOptions::default())?;
        let mut structs = StructTable {
            definitions: module.structs.clone(),
            ..Default::default()
        };
        structs.index(0)?;
        let mut types = TypeResolver {
            resolver: &mut resolver,
            structs: &mut structs,
            functions: None,
        };
        let record = IrValue::make_tuple(&[IrValue::u32(4), IrValue::bool(true)]);
        let record_type = Type::Named("Config".to_owned());
        let records =
            IrValue::make_array(&[record.clone(), record.clone()]).map_err(|e| e.to_string())?;
        let nested = IrValue::make_tuple(&[record.clone(), records]);
        let cases = [
            // The third lookup of the same record exceeds the budget.
            (
                record_type.clone(),
                record.clone(),
                record,
                "Config".len() + 3,
                "block value bindings exceed",
            ),
            // The type key contains two names. The value contains three
            // records.
            (
                Type::Tuple(vec![record_type.clone(), Type::array(record_type, 2)]),
                nested.clone(),
                nested,
                2 * "Config".len() + 10,
                "block value bindings exceed",
            ),
            // A scalar cache hit is free. Only a new scalar specialization
            // needs additional budget.
            (
                Type::unsigned(32),
                IrValue::u32(4),
                IrValue::u32(5),
                0,
                "block signature exceeds",
            ),
        ];
        let block = &module.blocks[0];
        let dimensions = decls.module_dimensions(&block.name);
        let template_types = Bindings::new(&block.type_params);
        let template = BlockTemplate::new(block, &template_types, dimensions, &mut types)?;
        for (ty, value, final_value, lookup_work, diagnostic) in cases {
            let mut bindings = template_types.clone();
            bindings.match_input(&block.params[0].ty, &ty, types.structs)?;
            let mut blocks = BlockSpecializations::new(Default::default());
            let args = |value| BlockParametricArguments {
                bindings: bindings.clone(),
                values: vec![BoundParametricValue {
                    ty: ty.clone(),
                    value,
                }],
                callbacks: Vec::new(),
            };
            let first =
                blocks.intern(&template, args(value.clone()), &[], dimensions, &mut types)?;
            blocks.expansion_budget.elaboration = MAX_TYPE_SIZE - lookup_work;
            let cached = blocks.intern(&template, args(value), &[], dimensions, &mut types)?;
            assert!(Rc::ptr_eq(&first, &cached));
            assert_eq!(blocks.expansion_budget.elaboration, MAX_TYPE_SIZE);
            assert_eq!(
                blocks
                    .intern(&template, args(final_value), &[], dimensions, &mut types)
                    .map(|_| ()),
                Err(format!(
                    "{diagnostic} the generic block specialization expansion limit of {MAX_TYPE_SIZE}"
                ))
            );
        }
        Ok(())
    }

    #[test]
    fn runtime_assertions_check_boolean_predicates_outside_the_timed_output_cone()
    -> Result<(), String> {
        let source = r#"block hold(clk, input: u8 @0, enable: bool @0) -> u8 @1 {
    reg saved: u8;
    saved := input;
    if enable {
        let old_matches = saved == input;
        assert!(old_matches, "value_changed");
    }
    saved
}"#;
        check_bx(source)?;
        let error = check_bx(&source.replace("assert!(old_matches", "assert!(saved")).unwrap_err();
        assert_eq!(
            error,
            "block 'hold': 6:9: assert! predicate: expected bool, got u8"
        );
        Ok(())
    }

    #[test]
    fn block_assertion_labels_share_the_hardware_namespace() -> Result<(), String> {
        let child = "block child(clk, x: bool) -> bool { x }";
        for (label, kind) in [
            ("clk", "port"),
            ("rst", "port"),
            ("x", "port"),
            ("out", "port"),
            ("q", "register"),
            ("u", "block instance"),
        ] {
            let check = format!(r#"if x {{ assert!(x, "{label}"); }}"#);
            let hardware = r#"reg q: bool; q := x; #[instance_name("u")] let u = child(q);"#;
            for (body, line) in [
                (format!("{check}\n{hardware}"), 4),
                (format!("{hardware}\n{check}"), 5),
            ] {
                let source = format!(
                    "#![allow(block_reset_signal)]\n{child}\nblock top(clk, rst, x: bool) -> bool {{\n{body}\nu }}"
                );
                assert_eq!(
                    check_bx(&source).unwrap_err(),
                    format!(
                        "block 'top': {line}:8: assertion label '{label}' collides with a {kind}"
                    )
                );
            }
        }
        let source = r#"block child(clk, x: bool) -> bool { assert!(x, "same"); x }
block top(clk, x: bool) -> bool {
    reg q: bool = false;
    q := x;
    let same = x;
    assert!(same, "same");
    if same { assert!(q, "rst"); }
    let out = child(x);
    assert!(out, "child");
    out
}"#;
        let checked = check_bx(source)?;
        let top = checked.blocks().iter().find(|b| b.name == "top").unwrap();
        assert_eq!(top.reset.as_deref(), Some("rst_1"));
        assert!(top.statements.iter().any(
            |stmt| matches!(&stmt.kind, CheckedStmtKind::Inst { name, .. } if name == "child__0")
        ));
        Ok(())
    }

    #[test]
    fn sibling_struct_constructors_supply_inferred_type_arguments() -> Result<(), String> {
        check_bx(
            r#"
struct Wrap<T> { value: T }
fn choose(c: bool, x: u8, w: Wrap<u8>) -> (u8, u8, u8, u8, u8, u8, u8, u8) {
    let inferred = [Wrap { value: 1 }, Wrap { value: x }];
    let reversed = [Wrap { value: x }, Wrap { value: 2 }];
    let explicit = [Wrap { value: 3 }, Wrap<u8> { value: x }];
    let reference = [Wrap { value: 4 }, w];
    let nested = [[Wrap { value: 5 }], [Wrap { value: x }]];
    let selected = if c { Wrap { value: 6 } } else { Wrap { value: x } };
    let scoped = if c { Wrap { value: 7 } } else {
        if c { let y = x; Wrap { value: y } } else { Wrap { value: 8 } }
    };
    let matched = match c { true => Wrap { value: 9 }, false => Wrap<u8> { value: x } };
    (inferred[u32:0].value, reversed[u32:1].value, explicit[u32:0].value,
     reference[u32:0].value, nested[u32:0][u32:0].value, selected.value,
     scoped.value, matched.value)
}

struct Output { result: u8 }
fn nested_scopes(c: bool, x: u8) -> Output {
    Output { result: (if c {
        if c { let _a = x; Wrap { value: 10 } } else { let _b = x; Wrap { value: 11 } }
    } else { Wrap { value: x } }).value }
}
"#,
        )?;
        Ok(())
    }

    /// Run timing checks without making unrelated warnings fatal.
    fn check_timing(source: &str) -> Result<(), String> {
        lower_module(
            &check_bx(source)?,
            empty_package("timing"),
            ResetBehavior::default(),
        )?;
        Ok(())
    }

    const TAP_PORTS: &str = "Ports { live: x, saved: q }";

    /// Common two-port pipeline used to check result annotations.
    fn check_tap(annotation: &str, result: &str) -> Result<(), String> {
        check_timing(&format!(
            r#"
struct Ports {{ saved: u8, live: u8 }}
block tap(clk, x: u8) -> Ports {annotation} {{
    reg q: u8;
    q := x;
    {result}
}}
"#
        ))
    }

    #[test]
    fn array_casts_share_the_function_expansion_budget() -> Result<(), String> {
        let unpack = "fn unpack(x: uN[400000]) -> bool[400000] { x as bool[400000] }";
        check_module(&parse_module(unpack)?)?;
        let round_trip = "fn f(x: uN[400000]) -> uN[400000] { (x as bool[400000]) as uN[400000] }";
        let error = check_module(&parse_module(round_trip)?).unwrap_err();
        assert!(
            error.contains("array cast exceeds the function expansion limit"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn implicit_array_elements_share_the_function_expansion_budget() -> Result<(), String> {
        let fill = "bool[600000]:[x, ...]";
        check_bx(&format!("fn fill(x: bool) -> bool[600000] {{ {fill} }}"))?;
        let error = check_bx(&format!(
            "fn compare(x: bool) -> bool {{ {fill} == {fill} }}"
        ))
        .unwrap_err();
        assert_eq!(
            error,
            "fn 'compare': result: array ellipsis exceeds the function expansion limit of 1048576"
        );
        Ok(())
    }

    #[test]
    fn inferred_generic_array_inputs_charge_each_fill_once() -> Result<(), String> {
        let declarations = r#"
fn first<T>(a: T[550000]) -> T { a[0] }
fn id<T>(a: T) -> T { a }
"#;
        for body in [
            "first(if c { [x, ...] } else { y })",
            "id(if c { [x, ...] } else { y })[0]",
            "id(if c { ([x, ...],) } else { (y,) }).0[0]",
            "id(if c { for (_, a) in u32:0..u32:1 { a }([x, ...]) } else { y })[0]",
        ] {
            check_bx(&format!(
                "{declarations}\nfn f(x: bool, c: bool, y: bool[550000]) -> bool {{ {body} }}"
            ))?;
        }
        // Two distinct prefixes each still contribute 549999 implicit operands.
        let error = check_bx(&format!(
            "{declarations}\nfn f(x: bool, c: bool, y: bool[550000]) -> bool {{
                first(if c {{ [x, ...] }} else {{ y }}) == first(if c {{ [x, ...] }} else {{ y }})
            }}"
        ))
        .unwrap_err();
        assert!(
            error.contains("array ellipsis exceeds the function expansion limit"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn typed_array_literals_supply_generic_arguments() -> Result<(), String> {
        check_bx(
            r#"
fn first<T, N: u32>(xs: T[N]) -> T { xs[0] }
fn repeat<T, N: u32>(x: T) -> T[N] { T[N]:[x, ...] }
fn sample(x: u8) -> (u8, u8[4]) { (first(u8[3]:[x, ...]), repeat<4>(x)) }
"#,
        )?;
        Ok(())
    }

    #[test]
    fn speculative_fold_preserves_work_when_a_wide_enum_will_not_fit() -> Result<(), String> {
        let source = r#"
enum Mode:uN[65] { Idle=0 }
fn wide()->Mode { for (_, state) in u32:0..u32:1 { state }(Mode::Idle) }
"#;
        let module = check_module(&parse_module(source)?)?;
        let decls = Declarations::default();
        let mut resolver = ImportResolver::new(&[], &ImportOptions::default())?;
        let mut structs = StructTable::default();
        let mut checker = BodyChecker::new(&decls, &mut resolver, &mut structs, BodyKind::Function);
        checker.constant_budgets.speculative = 1;
        assert!(matches!(
            checker.fold_constant(&module.functions()[0].output, true),
            Some(ConstantBinding::Deferred(0))
        ));
        assert_eq!(checker.constant_budgets.speculative, 1);
        Ok(())
    }

    #[test]
    fn function_unrolls_resolve_calls_without_elaborating_hardware() {
        let fold = r#"
fn step(x: u8) -> u8 { x + u8:1 }
fn fold(x: u8) -> u8 {
    unroll_for! (_, acc) in u32:0..u32:3 {
        let next = step(acc);
        next
    }(x)
}
"#;
        let checked = check_module(&parse_module(fold).unwrap()).unwrap();
        assert_eq!(
            checked
                .functions()
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>(),
            ["step", "fold"],
        );
        let recursive = fold.replace("step(acc)", "fold(acc)");
        assert!(check_module(&parse_module(&recursive).unwrap()).is_err());
        let empty = recursive.replace("u32:3", "u32:0");
        check_module(&parse_module(&empty).unwrap()).unwrap();

        let clocked = fold.replace("fn step(x: u8)", "block step(clk, x: u8)");
        for source in [clocked.replace("u32:3", "u32:0"), clocked] {
            assert!(check_module(&parse_module(&source).unwrap()).is_err());
        }
    }

    #[test]
    fn function_unroll_charges_lexical_bindings_and_projections() {
        // The range consumes all but one unit. The let and its selected
        // tuple field must exhaust the budget during the first iteration.
        let source = r#"
fn fold(seed: (u8, u8)) -> (u8, u8) {
    unroll_for! (_, acc) in u32:0..u32:1048575 {
        let (x, _) = acc;
        acc
    }(seed)
}"#;
        let error = check_module(&parse_module(source).unwrap()).unwrap_err();
        assert!(
            error.contains("iteration 0") && error.contains("function expansion limit"),
            "{error}"
        );
    }

    #[test]
    fn declared_output_cycle_must_match_the_inferred_cycle() {
        let check_delay = |cycle| {
            let source = format!("block b(clk, x: u8) -> u8 @{cycle} {{ reg q: u8; q := x; q }}");
            check_timing(&source)
        };
        check_delay(1).unwrap();
        assert_eq!(
            check_delay(0).unwrap_err(),
            "block 'b': expected cycle 0, got cycle 1"
        );
    }

    #[test]
    fn uniform_output_cycle_applies_to_each_field() {
        check_tap("@1", "Ports { saved: q, live: q }").unwrap();
        assert_eq!(
            check_tap("@1", TAP_PORTS).unwrap_err(),
            "block 'tap': output 'live': expected cycle 1, got cycle 0"
        );
    }

    #[test]
    fn uniform_output_cycle_can_check_an_aggregate_input_as_a_whole() {
        let source = r#"
struct Ports { saved: u8, live: u8 }
block pass(clk, p: Ports @1) -> Ports @1 { p }
"#;
        check_timing(source).unwrap();
    }

    #[test]
    fn field_projection_inherits_the_aggregate_cycle() {
        let check_pick = |cycle| {
            let source = format!(
                r#"
struct Ports {{ saved: u8, live: u8 }}
block pick(clk, p: Ports @1) -> u8 @{cycle} {{ p.saved }}
"#
            );
            check_timing(&source)
        };
        check_pick(1).unwrap();
        assert_eq!(
            check_pick(0).unwrap_err(),
            "block 'pick': expected cycle 0, got cycle 1"
        );
    }

    #[test]
    fn field_projection_follows_the_selected_initializer() {
        let check_pick = |field, cycle| {
            let source = format!(
                r#"
struct Ports {{ saved: u8, live: u8 }}
struct Envelope {{ tag: u8, ports: Ports }}
block pick(clk, x: u8) -> u8 @{cycle} {{
    reg q: u8;
    q := x;
    let fields = Ports {{ saved: q, live: x }};
    let envelope = Envelope {{ tag: x, ports: fields }};
    let p = envelope;
    p.ports.{field}
}}
"#
            );
            check_timing(&source)
        };
        check_pick("saved", 1).unwrap();
        check_pick("live", 0).unwrap();
        assert_eq!(
            check_pick("live", 1).unwrap_err(),
            "block 'pick': expected cycle 1, got cycle 0"
        );
    }

    #[test]
    fn field_projection_adds_the_register_cycle() {
        let check_pick = |saved| {
            let source = format!(
                r#"
struct Ports {{ saved: u8, live: u8 }}
block pick(clk, x: u8) -> Ports @(saved: 2, live: 1) {{
    reg q: u8;
    reg p: Ports;
    q := x;
    p := Ports {{ saved: {saved}, live: x }};
    Ports {{ saved: p.saved, live: p.live }}
}}
"#
            );
            check_timing(&source)
        };
        check_pick("q").unwrap();
        // Feedback detection is at register granularity, even when only
        // one field depends on a different field from the previous cycle.
        for saved in ["p.saved", "p.live"] {
            assert_eq!(
                check_pick(saved).unwrap_err(),
                "block 'pick': feedback is unsupported in timed blocks"
            );
        }
    }

    #[test]
    fn declared_output_cycles_match_fields_by_port_name() {
        check_tap("@(live: 0, saved: 1)", TAP_PORTS).unwrap();
        assert_eq!(
            check_tap("@(live: 0, saved: 0)", TAP_PORTS).unwrap_err(),
            "block 'tap': output 'saved': expected cycle 0, got cycle 1"
        );
    }

    #[test]
    fn one_timed_field_is_enough_to_read_that_field() {
        let source = r#"
struct Pair { data: u8, tag: u8 }
block pick(clk, x: u8) -> u8 @1 {
    reg q: Pair;
    q := Pair { data: x, tag: u8:7 };
    q.data
}
"#;
        check_timing(source).unwrap();
        assert_eq!(
            check_timing(&source.replace("data: x", "data: u8:1")).unwrap_err(),
            "block 'pick': cannot infer capture cycle for register 'q'"
        );
    }

    #[test]
    fn forwarding_a_registered_struct_checks_the_same_fields_as_rebuilding_it() {
        for result in ["q", "Payload { data: q.data, tag: q.tag }"] {
            let source = format!(
                r#"
struct Payload {{ data: u8, tag: u8 }}
struct Bus {{ payload: Payload }}
block b(clk, x: u8) -> Bus @1 {{
    reg q: Payload;
    q := Payload {{ data: x, tag: u8:7 }};
    Bus {{ payload: {result} }}
}}
"#
            );
            assert_eq!(
                check_timing(&source).unwrap_err(),
                "block 'b': output 'payload': cannot infer output cycle for this expression"
            );
            check_timing(&source.replace("tag: u8:7", "tag: x")).unwrap();
        }
    }

    #[test]
    fn forwarding_a_registered_tuple_field_uses_its_write_enable() {
        let source = r#"
struct Bus { payload: (u8, u8) }
block b(clk, en: bool @2, x: u8 @2) -> Bus @3 {
    reg q: (u8, (u8, u8));
    if en { q := (x, (x, u8:7)); }
    Bus { payload: q.1 }
}
"#;
        check_timing(source).unwrap();
        assert_eq!(
            check_timing(&source.replace("if en", "if true")).unwrap_err(),
            "block 'b': output 'payload': cannot infer output cycle for this expression"
        );
    }

    #[test]
    fn long_timing_dependencies_are_independent_of_operand_order() {
        let mut aliases = String::from("let v0 = x;");
        let mut pipeline = String::from("reg q0: u8; q0 := x;");
        for i in 1..256 {
            let prev = i - 1;
            aliases.push_str(&format!("let v{i} = v{prev};"));
            pipeline.push_str(&format!("reg q{i}: u8; q{i} := q{prev} + u8:1;"));
        }
        for sum in ["v1 + v255", "v255 + v1"] {
            check_timing(&format!(
                "block b(clk, x: u8) -> u8 @0 {{ {aliases} {sum} }}"
            ))
            .unwrap();
        }
        let source = format!("block b(clk, x: u8) -> u8 @256 {{ {pipeline} q255 }}");
        check_timing(&source).unwrap();
        assert_eq!(
            check_timing(&source.replace("@256", "@255")).unwrap_err(),
            "block 'b': expected cycle 255, got cycle 256"
        );
    }

    #[test]
    fn per_port_timing_follows_aggregate_let_bindings() {
        let result = "let ports = Ports { saved: q, live: x }; let result = ports; result";
        check_tap("@(saved: 1, live: 0)", result).unwrap();
    }

    #[test]
    fn per_port_timing_projects_a_returned_register() {
        let result = r#"
    reg p: Ports;
    p := Ports { saved: q, live: x };
    p
"#;
        check_tap("@(live: 1, saved: 2)", result).unwrap();
        assert_eq!(
            check_tap("@(live: 1, saved: 1)", result).unwrap_err(),
            "block 'tap': output 'saved': expected cycle 1, got cycle 2"
        );
    }

    #[test]
    fn output_cycle_annotations_reject_unknown_ports() {
        assert_eq!(
            check_tap("@(svaed: 1)", TAP_PORTS).unwrap_err(),
            "block 'tap': unknown output port 'svaed' in cycle annotation"
        );
    }

    #[test]
    fn output_cycle_annotations_require_every_port() {
        assert_eq!(
            check_tap("@(saved: 1)", TAP_PORTS).unwrap_err(),
            "block 'tap': missing cycle annotation for output port 'live'"
        );
    }

    #[test]
    fn declared_input_cycles_seed_timing_inference() {
        let source = r#"
block b(clk, x: u8, y: u8 @1) -> u8 @1 {
    reg q: u8;
    q := x;
    q + y
}
"#;
        check_timing(source).unwrap();
    }

    #[test]
    fn stage_constants_resolve_before_child_stages_are_translated() -> Result<(), String> {
        let source = r#"
const INPUT = u32:2;
fn next_stage(x: u32) -> u32 { x + u32:1 }
const SAVED = next_stage(INPUT);
block tap<T>(clk, x: T @INPUT) -> (T, T) @(out_0: INPUT, out_1: SAVED) {
    reg q: T;
    q := x;
    (x, q)
}
block parent(clk, x: u8 @4) -> u8 @5 {
    let pair = tap(x);
    pair.1
}
"#;
        check_timing(source)?;
        assert_eq!(
            check_timing(&source.replace("-> u8 @5", "-> u8 @SAVED")).unwrap_err(),
            "block 'parent': expected cycle 3, got cycle 5"
        );
        Ok(())
    }

    #[test]
    fn bool_and_u1_constants_name_the_same_stage() -> Result<(), String> {
        for (declaration, expected) in [
            ("const W: u1 = true;", 1),
            ("const W: bool = u1:1;", 1),
            ("const W: u1 = false;", 0),
            ("const W: bool = u1:0;", 0),
        ] {
            check_timing(&format!(
                "{declaration} block b(clk, x: u8 @W) -> u8 @{expected} {{ x }}"
            ))?;
        }
        Ok(())
    }

    #[test]
    fn stage_constant_must_be_visible_unsigned_and_fit_u64() -> Result<(), String> {
        let block = "block b(clk, x: u8 @W) -> u8 @W { x }";
        check_timing(&format!("const W = uN[80]:0xffff_ffff_ffff_ffff; {block}"))?;
        for (declaration, diagnostic) in [
            ("", "unknown module constant 'W' in stage annotation"),
            (
                "const W = s32:-1;",
                "stage constant 'W' must be an unsigned integer, got s32",
            ),
            (
                "const W = [u8:1];",
                "stage constant 'W' must be an unsigned integer, got u8[1]",
            ),
            (
                "const W = uN[80]:0x1_0000_0000_0000_0000;",
                "stage constant 'W' does not fit in u64",
            ),
        ] {
            assert_eq!(
                check_timing(&format!("{declaration} {block}")).unwrap_err(),
                format!("block 'b': {diagnostic}")
            );
        }
        assert_eq!(
            check_timing(&format!("{block} const W = u32:0;")).unwrap_err(),
            "block 'b': stage constant 'W' is declared later in the module"
        );
        let prefix = "const W = u32:0; block b(clk, x: u8 @W, W: u8)";
        check_timing(&format!("{prefix} -> u8 @0 {{ x }}"))?;
        assert_eq!(
            check_timing(&format!("{prefix} -> u8 @W {{ x }}")).unwrap_err(),
            "block 'b': stage 'W' refers to a block parameter, expected a module constant"
        );
        Ok(())
    }

    #[test]
    fn let_binding_inherits_the_cycle_of_its_initializer() {
        let source = "block b(clk, x: u8) -> u8 @1 { reg q: u8; let saved = q; q := x; saved }";
        check_timing(source).unwrap();
    }

    #[test]
    fn binary_operands_must_agree_on_cycle() {
        let check_sum = |sum| {
            let source = format!("block b(clk, x: u8) -> u8 @1 {{ reg q: u8; q := x; {sum} }}");
            check_timing(&source)
        };
        check_sum("q + q").unwrap();
        check_sum("q + u8:1").unwrap();
        check_sum("u8:1 + q").unwrap();
        assert_eq!(
            check_sum("q + x").unwrap_err(),
            "block 'b': add combines cycle 1 with cycle 0"
        );
    }

    #[test]
    fn guarded_write_checks_enable_against_data_at_the_write_edge() {
        let check_capture = |enable_cycle| {
            let source = format!(
                r#"
block capture(clk, en: bool @{enable_cycle}, x: u8 @2, y: u8 @2) -> u8 @3 {{
    reg q: u8;
    if en {{ q := x + y; }}
    q
}}
"#
            );
            check_timing(&source)
        };
        assert_eq!(
            check_capture(1).unwrap_err(),
            "block 'capture': write to 'q' has guard at cycle 1 and data at cycle 2"
        );
        check_capture(2).unwrap();
    }

    #[test]
    fn held_register_keeps_its_stage_at_later_reads() {
        let source = r#"
block add_held(clk, en: bool, x: u8, r: u8 @1) -> u8 @1 {
    reg q: u8;
    if en { q := x; }
    q + r
}
"#;
        check_timing(source).unwrap();
        assert_eq!(
            check_timing(&source.replace("r: u8 @1", "r: u8 @0")).unwrap_err(),
            "block 'add_held': add combines cycle 1 with cycle 0"
        );
        let registered = source
            .replace("-> u8 @1", "-> u8 @2")
            .replace("    q + r", "    reg m: u8;\n    m := q + r;\n    m");
        check_timing(&registered).unwrap();
    }

    #[test]
    fn nested_guards_and_multiple_writes_resolve_local_bindings_in_scope() {
        let source = r#"
block b(clk, en: bool, x: u8, late_en: bool @1, y: u8 @1)
    -> (u8, u8, u8, u8) @(out_0: 1, out_1: 1, out_2: 2, out_3: 1) {
    reg a: u8;
    reg b0: u8;
    reg c: u8;
    if en {
        let local = x;
        let inner = local == u8:1;
        if inner { a := local; }
        b0 := local;
    }
    if late_en {
        let local = y;
        c := local;
    }
    let local = y;
    (a, b0, c, local)
}
"#;
        check_timing(source).unwrap();
        let bad = source.replace("if inner", "if late_en");
        assert_eq!(
            check_timing(&bad).unwrap_err(),
            "block 'b': and combines cycle 0 with cycle 1"
        );
    }

    #[test]
    fn guarded_constant_uses_the_enables_stage_and_checks_offset_overflow() {
        let source = "block b(clk, en: bool @2) -> u8 @3 { reg q: u8; if en { q := u8:7; } q }";
        check_timing(source).unwrap();
        let overflow = source.replace("en: bool @2", &format!("en: bool @{}", u64::MAX));
        assert_eq!(
            check_timing(&overflow).unwrap_err(),
            "block 'b': cycle offset overflow at 'q'"
        );
    }

    #[test]
    fn combinational_if_checks_the_select_and_both_data_inputs() {
        let source =
            "block b(clk, en: bool @1, x: u8 @1, y: u8 @1) -> u8 @1 { if en { x } else { y } }";
        check_timing(source).unwrap();
        assert_eq!(
            check_timing(&source.replace("en: bool @1", "en: bool @0")).unwrap_err(),
            "block 'b': sel combines cycle 0 with cycle 1"
        );
        assert_eq!(
            check_timing(&source.replace("y: u8 @1", "y: u8 @0")).unwrap_err(),
            "block 'b': sel combines cycle 1 with cycle 0"
        );
    }

    #[test]
    fn field_projection_checks_the_register_write_guard() {
        let source = r#"
struct Ports { saved: u8 }
block capture(clk, en: bool @1, x: u8 @2) -> u8 @3 {
    reg q: Ports;
    if en { q := Ports { saved: x }; }
    q.saved
}
"#;
        assert_eq!(
            check_timing(source).unwrap_err(),
            "block 'capture': write to 'q' has guard at cycle 1 and data at cycle 2"
        );
    }

    #[test]
    fn unary_and_cast_expressions_inherit_the_operand_cycle() {
        let source = "block b(clk, x: u8) -> u16 @1 { reg q: u8; q := x; (!q) as u16 }";
        check_timing(source).unwrap();
    }

    #[test]
    fn annotated_blocks_require_an_inferred_output_cycle() {
        check_timing("block b(clk, x: u8[2]) -> u8 { x[u1:0] }").unwrap();
        let timed = "block b(clk, x: u8[2]) -> u8 @0 { x[u1:0] }";
        assert_eq!(
            check_timing(timed).unwrap_err(),
            "block 'b': unsupported timing operation 'array_index'"
        );
    }

    #[test]
    fn two_instances_of_a_three_stage_tail_translate_independently() -> Result<(), String> {
        let source = r#"
block tail(clk, data: u8) -> u8 @3 {
    reg a: u8; reg b: u8; reg c: u8;
    a := data; b := a; c := b; c
}
block parent(clk, x: u8 @4) -> (u8, u8) @(out_0: 7, out_1: 10) {
    let first = tail(x);
    let second = tail(first);
    (first, second)
}
block outer(clk, x: u8) -> u8 @6 {
    let pair = parent(x);
    pair.1
}
"#;
        check_timing(source)?;
        assert_eq!(
            check_timing(&source.replace("out_0: 7", "out_0: 6")).unwrap_err(),
            "block 'parent': output 'out_0': expected cycle 6, got cycle 7"
        );
        Ok(())
    }

    #[test]
    fn all_child_inputs_must_agree_on_one_instance_offset() -> Result<(), String> {
        let source = r#"
block child(clk, x: u8 @0, r: u8 @1) -> u8 @1 {
    reg q: u8; q := x; q + r
}
block parent(clk, x: u8 @4, r: u8 @5) -> u8 @5 {
    let joined = child(x, r);
    joined
}
"#;
        check_timing(source)?;
        assert_eq!(
            check_timing(&source.replace("r: u8 @5", "r: u8 @4")).unwrap_err(),
            "block 'parent': instance 'child' input 'r': expected parent cycle 5, got 4"
        );
        check_timing(&source.replace("child(x, r)", "child(u8:7, r)"))?;
        assert_eq!(
            check_timing(&source.replace("child(x, r)", "child(u8:7, u8:7)")).unwrap_err(),
            "block 'parent': cannot infer output cycle for this expression"
        );
        Ok(())
    }

    #[test]
    fn child_call_translates_each_output_port_with_a_signed_offset() -> Result<(), String> {
        let source = r#"
struct Ports { live: u8, saved: u8 }
block tap(clk, x: u8 @3) -> Ports @(live: 3, saved: 4) {
    reg q: u8; q := x; Ports { live: x, saved: q }
}
block parent(clk, x: u8) -> Ports @(live: 0, saved: 1) {
    let lane = tap(x);
    Ports { live: x + lane.live, saved: lane.saved }
}
"#;
        check_timing(source)?;
        // The inferred reset is not a data input and must not set the offset.
        check_timing(&source.replace("reg q: u8;", "reg q: u8 = u8:0;"))?;
        assert_eq!(
            check_timing(&source.replace("live: 0, saved: 1", "live: 0, saved: 0")).unwrap_err(),
            "block 'parent': output 'saved': expected cycle 0, got cycle 1"
        );
        Ok(())
    }

    #[test]
    fn missing_child_timing_or_an_unknown_connection_stays_unknown() {
        for (child, argument) in [
            ("block child(clk, x: u8, r: u8) -> u8 { x + r }", "x"),
            ("block child(clk, x: u8 @0, r: u8 @0) -> u8 { x + r }", "x"),
            (
                "block child(clk, x: u8, r: u8) -> u8 @0 { x + r }",
                "arr[u1:0]",
            ),
        ] {
            let source = format!(
                "{child}\nblock parent(clk, x: u8, arr: u8[2]) -> u8 @0 {{ let y = child({argument}, x); y }}"
            );
            let error = check_timing(&source).unwrap_err();
            if argument == "x" {
                assert_eq!(
                    error,
                    "block 'parent': instance 'child' has no timing contract"
                );
            } else {
                assert_eq!(
                    error,
                    "block 'parent': unsupported timing operation 'array_index'"
                );
            }
        }
    }

    #[test]
    fn child_translation_checks_even_the_unused_second_output() {
        let source = r#"
struct Taps { live: u8, saved: u8 }
block tap(clk, x: u8) -> Taps @(live: 0, saved: 1) {
    reg q: u8; q := x; Taps { live: x, saved: q }
}
block parent(clk, x: u8 @18446744073709551615) -> u8 @18446744073709551615 {
    let lane = tap(x);
    lane.live
}
"#;
        assert_eq!(
            check_timing(source).unwrap_err(),
            "block 'parent': instance 'tap.saved': translated cycle 18446744073709551616 is out of range"
        );
    }

    #[test]
    fn timed_child_call_rejects_feedback() {
        let source = r#"
block delay(clk, x: u8) -> (u8, u8) @1 { reg q: u8; q := x; (q, q) }
block loopback(clk) -> u8 @0 {
    let feedback: u8;
    let lane = delay(feedback);
    feedback = lane.1;
    lane.0
}
"#;
        // Lowering validates the deferred wire before reporting timing errors.
        assert_eq!(
            compile(source, empty_package("feedback"), ResetBehavior::default()).unwrap_err(),
            "block 'loopback': feedback is unsupported in timed blocks"
        );
    }

    #[test]
    fn lowering_checks_the_child_before_using_its_contract() -> Result<(), String> {
        let checked = check_bx(
            r#"
block child(clk, x: u8) -> u8 @1 { let w: u8; w = x; w }
block parent(clk, x: u8) -> u8 @1 { let y = child(x); y }
"#,
        )?;
        assert_eq!(
            lower_module(&checked, empty_package("timing"), ResetBehavior::default()).unwrap_err(),
            "block 'child': expected cycle 1, got cycle 0"
        );
        Ok(())
    }

    #[test]
    fn output_cycle_inference_rejects_register_feedback() {
        for rhs in ["q", "q + x"] {
            let source = format!("block b(clk, x: u8) -> u8 {{ reg q: u8; q := {rhs}; q }}");
            check_timing(&source).unwrap();
            let timed = source.replace("-> u8", "-> u8 @1");
            assert_eq!(
                check_timing(&timed).unwrap_err(),
                "block 'b': feedback is unsupported in timed blocks"
            );
        }
    }

    #[test]
    fn qualified_extern_conflicts_only_with_its_bound_qualifier() {
        let decl = "extern fn math::id(x: u8) -> u8;";
        let body = "block b(clk, x: u8) -> u8 { math::id(x) }";
        let module = parse_module(&format!("use std; {decl} {body}")).unwrap();
        assert!(check_module(&module).unwrap().imported_calls().is_empty());
        for source in [
            format!("use vendor::math; {decl}"),
            format!("{decl} use vendor::math;"),
        ] {
            let module = parse_module(&source).unwrap();
            assert_eq!(
                check_module(&module).unwrap_err(),
                "extern fn 'math::id' conflicts with use binding 'math'"
            );
        }
    }

    #[test]
    fn checker_validates_use_bindings_on_programmatically_constructed_modules() {
        let mut module = parse_module("use std;").unwrap();
        module.uses.push(module.uses[0].clone());
        assert_eq!(
            check_module(&module).unwrap_err(),
            "duplicate use binding 'std'"
        );
        module.uses[1].components.clear();
        assert_eq!(check_module(&module).unwrap_err(), "empty DSLX use path");
    }

    #[test]
    fn programmatic_declarations_cannot_make_a_wildcard_readable() -> Result<(), String> {
        let mut module = parse_module("const K = u8:7; fn f() -> u8 { K }")?;
        module.constants[0].name = "_".into();
        module.declaration_order[0] = "_".into();
        module.functions[0].body = Expr::Name("_".into());
        assert_eq!(
            check_module(&module).unwrap_err(),
            "'_' cannot be used as a name"
        );
        Ok(())
    }

    #[test]
    fn programmatic_block_inputs_must_have_names() -> Result<(), String> {
        let mut module = parse_module("block b(clk, x: u8) -> u8 { u8:0 }")?;
        module.blocks[0].params[0].name = "_".into();
        assert_eq!(
            check_module(&module).unwrap_err(),
            "block 'b': '_' cannot be used as a name"
        );
        Ok(())
    }

    #[test]
    fn programmatic_wires_cannot_discard_their_name() -> Result<(), String> {
        let mut module = parse_module("block b(clk) -> u8 { let w: u8; w = u8:1; u8:0 }")?;
        let [
            Stmt::Wire { name, .. },
            Stmt::DriveWire { name: driver, .. },
        ] = &mut module.blocks[0].statements[..]
        else {
            panic!("expected a wire and its driver");
        };
        name.name = "_".into();
        *driver = "_".into();
        assert_eq!(
            check_module(&module).unwrap_err(),
            "'_' cannot be used as a name"
        );
        Ok(())
    }

    #[test]
    fn programmatic_unused_templates_require_register_names() -> Result<(), String> {
        let mut module = parse_module("block b<T>(clk, x: T) -> T { reg r: T; r := x; x }")?;
        let [Stmt::Reg { name, .. }, Stmt::Write { name: target, .. }] =
            &mut module.blocks[0].statements[..]
        else {
            panic!("expected a register and its update");
        };
        *name = "_".into();
        *target = "_".into();
        assert_eq!(
            check_module(&module).unwrap_err(),
            "'_' cannot be used as a name"
        );
        Ok(())
    }

    #[test]
    fn programmatic_method_names_cannot_end_in_a_wildcard() -> Result<(), String> {
        let mut module =
            parse_module("struct S { x: u8 } impl S { fn get(self) -> u8 { self.x } }")?;
        module.functions[0].name = "S._".into();
        module.declaration_order[1] = "S._".into();
        assert_eq!(
            check_module(&module).unwrap_err(),
            "'_' cannot be used as a name"
        );
        Ok(())
    }

    #[test]
    fn programmatic_callbacks_require_names_with_or_without_inference() -> Result<(), String> {
        for formals in ["F: fn(u8) -> u8", "N: u32, F: fn(u8) -> u8"] {
            let mut module = parse_module(&format!("fn apply<{formals}>(x: u8) -> u8 {{ x }}"))?;
            module.functions[0].callback_params[0].name = "_".into();
            assert_eq!(
                check_module(&module).unwrap_err(),
                "fn 'apply': '_' cannot be used as a name"
            );
        }
        Ok(())
    }

    #[test]
    fn programmatic_enum_members_cannot_be_wildcards() -> Result<(), String> {
        let mut module = parse_module("enum E: u8 { A = 1 }")?;
        module.enums[0].members[0].name = "_".into();
        assert_eq!(
            check_module(&module).unwrap_err(),
            "enum 'E': '_' cannot be used as a name"
        );
        Ok(())
    }

    #[test]
    fn checker_validates_programmatically_constructed_let_patterns() {
        let mut module =
            parse_module("fn probe(p: (u8, (u8, u8))) -> u8 { let (_, (.., _)) = p; u8:3 }")
                .unwrap();
        check_module(&module).unwrap();
        for (pattern, error) in [
            (
                BindingPattern::Tuple(vec![
                    BindingPattern::Name("x".into()),
                    BindingPattern::Tuple(vec![
                        BindingPattern::Rest,
                        BindingPattern::Name("x".into()),
                    ]),
                ]),
                "duplicate name 'x' in let pattern",
            ),
            (
                BindingPattern::Tuple(vec![
                    BindingPattern::Rest,
                    BindingPattern::Tuple(vec![BindingPattern::Rest, BindingPattern::Rest]),
                ]),
                "duplicate rest marker in tuple pattern",
            ),
            (BindingPattern::Rest, "rest marker requires a tuple pattern"),
        ] {
            let Expr::Scope { statements, .. } = &mut module.functions[0].body else {
                panic!("expected the parsed function's let scope");
            };
            let ScopeStatement::Let(binding) = &mut statements[0] else {
                panic!("expected the parsed let");
            };
            binding.pattern = pattern;
            assert_eq!(
                check_module(&module).unwrap_err(),
                format!("fn 'probe': result: {error}")
            );
        }
    }

    #[test]
    fn programmatic_loop_binders_reject_struct_patterns() -> Result<(), String> {
        for count in [0, 2] {
            let array = format!("u8[{count}]");
            for (result, body) in [
                ("u8", "for (_, acc) in xs { acc }(u8:0)"),
                ("u8", "unroll_for! (_, acc) in xs { acc }(u8:0)"),
                (array.as_str(), "unroll_map! _ in xs { u8:0 }"),
            ] {
                let mut module = parse_module(&format!(
                    "struct S {{ x: u8 }} fn probe(xs: S[{count}]) -> {result} {{ {body} }}"
                ))?;
                check_module(&module)?;
                let element = match &mut module.functions[0].body {
                    Expr::For(fold) => &mut fold.element,
                    Expr::UnrollFor(fold) => &mut fold.element,
                    Expr::UnrollMap(map) => &mut map.element,
                    _ => panic!("expected a loop"),
                };
                *element = BindingPattern::Struct {
                    ty: Type::Named("S".into()),
                    fields: vec![("x".into(), "x".into())],
                    rest: false,
                };
                assert_eq!(
                    check_module(&module).unwrap_err(),
                    "fn 'probe': result: struct pattern requires a top-level let binding",
                    "{count} elements: {body}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn programmatic_patterns_are_checked_in_empty_and_nonempty_folds() {
        for count in [0, 2] {
            let source = format!(
                r#"fn probe(p: (u8, u8)) -> u8 {{
                    unroll_for! (_, acc) in u32:0..u32:{count} {{
                        let (_, _) = p;
                        acc
                    }}(u8:0)
                }}"#
            );
            let mut module = parse_module(&source).unwrap();
            let Expr::UnrollFor(fold) = &mut module.functions[0].body else {
                panic!("expected the parsed fold");
            };
            let Expr::Scope { statements, .. } = &mut fold.result else {
                panic!("expected the fold's let scope");
            };
            let ScopeStatement::Let(binding) = &mut statements[0] else {
                panic!("expected the parsed let");
            };
            binding.pattern =
                BindingPattern::Tuple(vec![BindingPattern::Rest, BindingPattern::Rest]);
            let iteration = if count == 0 {
                ""
            } else {
                "unroll_for! iteration 0: "
            };
            assert_eq!(
                check_module(&module).unwrap_err(),
                format!("fn 'probe': result: {iteration}duplicate rest marker in tuple pattern")
            );
        }
    }

    #[test]
    fn grouped_operator_chains_obey_the_expression_tree_depth_limit() {
        let check = |expression: &str, result: &str| {
            let source = format!("block b(clk, x: u8) -> {result} {{ {expression} }}");
            let module = parse_module(&source)?;
            check_module(&module)
        };
        // Each group has only 16 operators; composed, the tree has 801 levels.
        let chain = format!(
            "{}x{}",
            "(".repeat(50),
            format!("{})", " + x".repeat(16)).repeat(50)
        );
        assert!(
            check(&chain, "u8")
                .unwrap_err()
                .contains("expression tree exceeds")
        );
        check(&format!("x{}", " + x".repeat(63)), "u8").unwrap();
        let wide = format!("[{}]", "x + x,".repeat(1000));
        check(&wide, "u8[1000]").unwrap();
    }

    #[test]
    fn bit_concatenation_requires_unsigned_operands_on_both_sides() {
        for (left, right) in [("s4", "u4"), ("u4", "s4"), ("s4", "s4")] {
            let source = format!("block join(clk, x: {left}, y: {right}) -> u8 {{ x ++ y }}");
            assert_eq!(
                check_module(&parse_module(&source).unwrap()).unwrap_err(),
                format!(
                    "block 'join': result: bit concatenation requires unsigned operands, got {left} and {right}"
                )
            );
        }
        let source = "block join(clk, x: s4, y: u4) -> u8 { (x as u4) ++ y }";
        check_module(&parse_module(source).unwrap()).unwrap();
    }

    #[test]
    fn value_storage_counts_agree_for_bx_shapes_ir_layouts_and_values() -> Result<(), String> {
        let checked = check_bx("struct Record { word: uN[129], flag: bool }")?;
        let mut structs = StructTable {
            definitions: checked.structs().to_vec(),
            ..Default::default()
        };
        structs.index(0)?;
        let mut layouts = Layouts::new(&structs.definitions);
        let record = Type::Named("Record".into());
        let cases = [
            (Type::unsigned(0), 1),
            (Type::unsigned(129), 3),
            (Type::Tuple(vec![]), 1),
            (record.clone(), 5),
            // Each empty row retains the three-node descriptor of Record.
            (Type::array(Type::array(record.clone(), 0), 2), 9),
            // The empty outer array retains one array node and the record's
            // three type nodes regardless of the inner length.
            (Type::array(Type::array(record, 1024), 0), 5),
        ];
        for (ty, expected) in cases {
            let shape = structs.type_shape(&ty, MAX_ELABORATION_DEPTH)?;
            let ir = layouts.lower(&ty).map_err(|e| e.to_string())?;
            let value = zero_ir_value_for_type(&ir);
            assert_eq!(shape.value_work, expected, "BX type {ty}");
            assert_eq!(value_layout_work(&ir), expected, "IR type {ir}");
            assert_eq!(constant_work(&value), expected, "value of type {ir}");
        }
        Ok(())
    }

    #[test]
    fn reset_materialization_counts_repeated_aggregate_constants() -> Result<(), String> {
        let module = parse_module(
            r#"
type Lane = uN[500000][68];
block b(clk) -> bool {
    let initial = zero!<Lane>();
    reg q: (Lane, Lane) = (initial, initial);
    q := q;
    true
}"#,
        )?;
        assert_eq!(
            check_module(&module).err().as_deref(),
            Some(
                "block 'b': value of type (uN[500000][68], uN[500000][68]) exceeds the materialization limit of 1048576"
            ),
        );
        Ok(())
    }

    #[test]
    fn empty_outer_array_costs_only_its_descriptor_in_unrolls_and_struct_bindings()
    -> Result<(), String> {
        let source = r#"
type Empty = u8[16777216][0];
const EMPTY: Empty = [];
struct Flag<Initial: Empty> { enabled: bool }
fn sample(flag: Flag<EMPTY>) -> bool {
    unroll_for! (_, acc) in u32:0..u32:2 {
        let empty = zero!<Empty>();
        acc && empty == EMPTY
    }(flag.enabled)
}
const RESULT = sample(Flag<EMPTY> { enabled: true });
"#;
        let checked = check_bx(source)?;
        assert_eq!(checked.constants()[1].value, IrValue::bool(true));
        Ok(())
    }

    #[test]
    fn constant_aggregate_resets_preserve_field_order_and_wide_signed_values() {
        let source = r#"
struct Payload { words: u8[2], wide: sN[130] }
block seeded(clk) -> Payload {
    let seed = u8:9 * u8:4;
    reg q: Payload = Payload { wide: sN[130]:-2, words: [seed, seed + 1] };
    q := q;
    q
}"#;
        let module = check_module(&parse_module(source).unwrap()).unwrap();
        let CheckedStmtKind::Reg { reset, .. } = &module.blocks()[0].statements[1].kind else {
            panic!("expected a register after seed");
        };
        assert_eq!(
            *reset,
            Some(IrValue::parse_typed("([bits[8]:36, bits[8]:37], bits[130]:-2)").unwrap())
        );
    }

    #[test]
    fn types_are_nominal_and_signed_until_linking() {
        for expression in ["x", "B { data: u8:1 }", "A { data: s8:1 }"] {
            let source = format!(
                r#"
struct A {{ data: u8 }}
struct B {{ data: u8 }}
block nominal(clk, x: B) -> A {{ {expression} }}"#
            );
            let module = parse_module(&source).unwrap();
            assert!(check_module(&module).is_err(), "{expression}");
        }
    }

    #[test]
    fn call_instance_names_avoid_parent_output_and_future_register_names() {
        let source = r#"
extern block out(clk) -> u8;
block wrap(clk) -> u8 {
    let value = out();
    reg out__0: u8;
    out__0 := value;
    out__0
}"#;
        let checked = check_module(&parse_module(source).unwrap()).unwrap();
        assert_eq!(checked.extern_blocks()[0].name, "out");
        let CheckedStmtKind::Inst { name, block, .. } = &checked.blocks()[0].statements[0].kind
        else {
            panic!("the call must declare an instance");
        };
        assert_eq!((name.as_str(), block.as_str()), ("out__1", "out"));
    }

    #[test]
    fn a_forward_reference_to_a_child_result_requires_a_deferred_binding() {
        let source = r#"
extern block leaf(clk, d: u8) -> u8;
block wrap(clk, x: u8) -> u8 {
    let pending: u8;
    let before = pending;
    let lane = leaf(x);
    pending = lane;
    before
}"#;
        check_module(&parse_module(source).unwrap()).unwrap();
        let undeclared = source.replace("let before = pending;", "let before = lane;");
        assert!(check_module(&parse_module(&undeclared).unwrap()).is_err());
    }

    #[test]
    fn clockless_unroll_checks_clocked_calls_even_in_skipped_iterations() -> Result<(), String> {
        let source = r#"block wrap<T>(x: T) -> T {
    unroll_for! (_, a) in u8:0..u8:0 {
        let y = child(a);
        y
    }(x)
}
block top(x: u8) -> u8 { let y = wrap(x); y }
block child<T>(clk, x: T) -> T { reg q: T; q := x; q }"#;
        assert_eq!(
            check_module(&parse_module(source)?).unwrap_err(),
            "block 'wrap' (wrap__0): result: 2:5: clockless block cannot call clocked block 'child'; add `clk` to the parent signature"
        );
        Ok(())
    }

    #[test]
    fn extern_block_names_and_physical_ports_are_unique() {
        for source in [
            "extern block a(clk, x: u8, x: u8) -> ();",
            "extern block a(clk, out: u8) -> u8;",
            "extern block a(clk) -> (); block a(clk) -> () { () }",
            "extern fn a() -> (); extern block a(clk) -> ();",
        ] {
            assert!(
                check_module(&parse_module(source).unwrap()).is_err(),
                "{source}"
            );
        }
    }

    #[test]
    fn block_let_initializer_errors_identify_fresh_and_shadowing_bindings() {
        for name in ["fresh", "x"] {
            let source = format!("block b(x: u8) -> u8 {{ let {name}: bool = x; x }}");
            assert_eq!(
                check_bx(&source).unwrap_err(),
                format!("block 'b': let '{name}': expected bool, got u8")
            );
        }
    }

    #[test]
    fn block_lets_reject_shadowing_hardware_names() {
        for name in ["clk", "rst", "q", "w"] {
            for binding in [format!("let {name} = w;"), format!("let ({name},) = (w,);")] {
                let source = format!(
                    r#"#![allow(block_reset_signal)]
block b(clk, rst) -> u8 {{ reg q: u8; let w: u8; w = u8:1; q := w; {binding} q }}"#
                );
                assert_eq!(
                    check_bx(&source).unwrap_err(),
                    format!("block 'b': duplicate name '{name}'")
                );
            }
        }
    }

    #[test]
    fn guards_have_lexical_scope_and_reset_is_a_logical_value() {
        let source = r#"#![allow(block_reset_signal)]
block stage(clk, rst, x: u8) -> u8 {
    reg q: u8;
    if !rst { let local = x; q := local; }
    q
}"#;
        check_module(&parse_module(source).unwrap()).unwrap();
        for bad in [
            source.replace("    q\n", "    local\n"),
            source.replace("!rst", "clk"),
        ] {
            assert!(check_module(&parse_module(&bad).unwrap()).is_err());
        }
    }

    #[test]
    fn ports_accept_large_aggregates_and_enforce_each_dslx_dimension_limit() -> Result<(), String> {
        for ty in ["uN[1000000]", "uN[0][2147483647]", "u16[65536]"] {
            let source = format!("block sized(clk, x: {ty}) -> bool {{ false }}");
            check_module(&parse_module(&source)?)?;
        }
        for (ty, diagnostic) in [
            (
                "uN[1000001]",
                "bit width 1000001 exceeds DSLX maximum of 1000000",
            ),
            (
                "uN[0][2147483648]",
                "array length 2147483648 exceeds BX maximum of 2147483647",
            ),
        ] {
            let source = format!("block sized(clk, x: {ty}) -> bool {{ false }}");
            let error = parse_module(&source)
                .and_then(|module| check_module(&module))
                .unwrap_err();
            assert!(error.contains(diagnostic), "{ty}: {error}");
        }
        Ok(())
    }

    #[test]
    fn array_alias_identity_obeys_the_high_bit_limit() -> Result<(), String> {
        let source = r#"
type A = u8[0x7fff_ffff];
fn id(x: A) -> A { x }
"#;
        check_bx(source)?;
        let error = check_bx(&source.replace("0x7fff_ffff", "0x8000_0000")).unwrap_err();
        assert!(
            error.contains("array length 2147483648 exceeds BX maximum of 2147483647"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn unused_parametric_declarations_check_independent_dimensions() -> Result<(), String> {
        let prefix = "const MAX = u32:2147483647; fn too_wide() -> u32 { 1000001 }";
        for (declaration, diagnostic) in [
            (
                "struct S<T> { rows: T[2147483648] }",
                "array length 2147483648",
            ),
            (
                "struct S<N:u32> { rows: uN[1000001][N] }",
                "bit width 1000001",
            ),
            (
                "fn f<N:u32>(a: u8[MAX + u32:1][N]) -> bool { true }",
                "array length 2147483648",
            ),
            (
                "fn f<S:bool>() -> xN[S][too_wide()] { 0 }",
                "bit width 1000001",
            ),
            (
                "fn f<T, U:type=T[2147483648]>() -> bool { true }",
                "array length 2147483648",
            ),
            (
                "block b<T, U:type=T[2147483648]>(clk) -> bool { true }",
                "array length 2147483648",
            ),
        ] {
            let error = check_bx(&format!("{prefix}\n{declaration}")).unwrap_err();
            assert!(error.contains(diagnostic), "{declaration}: {error}");
        }
        check_bx(
            r#"
const N = u32:2147483648;
struct Rows<N:u32> { items: u8[N] }
fn stage<N:u32>(x: uN[N]) -> uN[N] { x }
fn skipped<N:u32>() -> bool { let unused: u8[2147483648] = []; true }
"#,
        )?;
        Ok(())
    }

    #[test]
    fn hierarchy_and_expanded_type_depth_include_already_checked_dependencies() {
        for levels in [MAX_ELABORATION_DEPTH, MAX_ELABORATION_DEPTH + 1, 512] {
            let mut blocks = vec!["block b0(clk) -> () { () }".to_owned()];
            let mut structs = vec!["struct S0 { f: u1 }".to_owned()];
            for i in 1..levels {
                blocks.push(format!(
                    "block b{i}(clk) -> () {{ let child = b{}(); child }}",
                    i - 1
                ));
                structs.push(format!("struct S{i} {{ f: S{} }}", i - 1));
            }
            for declarations in [&mut blocks, &mut structs] {
                for _ in 0..2 {
                    let module = parse_module(&declarations.join("\n")).unwrap();
                    assert_eq!(
                        check_module(&module).is_ok(),
                        levels <= MAX_ELABORATION_DEPTH
                    );
                    declarations.reverse();
                }
            }
        }
    }

    #[test]
    fn type_resolution_bounds_deep_programmatic_ports_before_copying() {
        let mut module = parse_module("block probe(clk, x: u1) -> u1 { u1:0 }").unwrap();
        let input = &mut module.blocks[0].params[0].ty;
        for _ in 0..16_384 {
            *input = Type::Array {
                element: Box::new(std::mem::replace(input, Type::Bool)),
                size: 1,
            };
        }
        let result = check_module(&module);
        // Unwrap the synthetic deep tree iteratively on the test thread too.
        let input = &mut module.blocks[0].params[0].ty;
        while let Type::Array { element, .. } = std::mem::replace(input, Type::Bool) {
            *input = *element;
        }
        assert_eq!(
            result.unwrap_err(),
            "expanded type nesting exceeds 64 levels"
        );
    }

    #[test]
    fn expanded_types_count_arrays_and_tuples_between_named_structs() {
        let mut definitions = vec!["struct S0 { f: u1 }".to_owned()];
        for i in 1..=MAX_ELABORATION_DEPTH / 3 {
            definitions.push(format!("struct S{i} {{ f: (S{}[1],) }}", i - 1));
        }
        // Depth 1 + 3*21 = 64, so an additional aggregate exceeds the limit.
        let name = format!("S{}", MAX_ELABORATION_DEPTH / 3);
        let valid = definitions.join("\n");
        check_module(&parse_module(&valid).unwrap()).unwrap();
        let too_deep = format!("{valid}\nextern fn f(x: {name}[1]) -> bool;");
        assert!(check_module(&parse_module(&too_deep).unwrap()).is_err());
    }

    #[test]
    fn empty_arrays_account_for_their_expanded_element_types() {
        let mut definitions = vec!["struct S0 { f: u1 }".to_owned()];
        for i in 1..=20 {
            definitions.push(format!(
                "struct S{i} {{ a: S{}[0], b: S{}[0] }}",
                i - 1,
                i - 1
            ));
        }
        let module = parse_module(&definitions.join("\n")).unwrap();
        assert!(
            check_module(&module)
                .unwrap_err()
                .contains("expanded IR type exceeds the limit of 1048576 nodes")
        );
    }

    #[test]
    fn aggregate_equality_accepts_matching_arrays_and_tuples_in_block_ir() {
        let source = r#"
#[allow(combinational_block)]
block same(clk, a: (s8, u8[3]), b: (s8, u8[3])) -> bool { a == b }
"#;
        compile(
            source,
            empty_package("comparison"),
            ResetBehavior::default(),
        )
        .unwrap();
    }

    #[test]
    fn constant_array_index_and_zero_width_cast_in_register_reset() {
        let source = r#"
block constants(clk) -> (s8, u8) {
    let samples = [s8:0xff, s8:0b1000_0000];
    reg q: (s8, u8) = (samples[uN[100]:1], sN[0]:0 as u8);
    q := q;
    q
}"#;
        let checked = check_module(&parse_module(source).unwrap()).unwrap();
        let CheckedStmtKind::Reg { reset, .. } = &checked.blocks()[0].statements[1].kind else {
            panic!("expected a register after samples");
        };
        assert_eq!(
            *reset,
            Some(IrValue::parse_typed("(bits[8]:-128, bits[8]:0)").unwrap())
        );
        for expression in [
            "s8:128",
            "s8:-129",
            "u8:-1",
            "s8:1[u1:0]",
            "[s8:1,s8:2][uN[100]:0xffffffffffffffffffff]",
        ] {
            let source = format!("block invalid(clk) -> s8 {{ {expression} }}");
            assert!(
                check_module(&parse_module(&source).unwrap()).is_err(),
                "{expression}"
            );
        }
    }
}
