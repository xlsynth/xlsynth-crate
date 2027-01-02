// SPDX-License-Identifier: Apache-2.0

//! Evaluate checked BX expressions without initiating type inference.
//! If a fold needs a deferred binding or a pending specialization, it reports
//! that dependency to the checker, which supplies it and retries the fold.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use xlsynth_pir::{
    IrBits, IrValue,
    ir::Type as IrType,
    ir_value_utils::{ir_bits_to_usize, ir_bits_to_usize_in_range},
};

use crate::ast::{BinaryOp, Type, UnaryOp};
use crate::typed::{
    CaptureUse, CheckedBinding, CheckedEnum, CheckedFunction, DEFERRED_CALLBACK_VALUE,
    PENDING_FUNCTION_PREFIX, TupleWork, TypedExpr, TypedExprKind as K, TypedFor, TypedIterable,
    TypedMap, TypedMatchArm, TypedMatchPattern, UNBOUND_CALLBACK, array_value_work, bits,
    constant_work, repr_bits,
};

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
    /// The checker must specialize the callee before retrying this fold.
    PendingFunction(usize),
}

/// Execute an already resolved DSLX call by specialization ID and concrete
/// arguments, without giving the evaluator access to import resolution.
type ImportEvaluator<'a> = &'a mut dyn FnMut(usize, Vec<IrValue>) -> Result<IrValue, String>;

/// Helper implementations available for the current fold. Speculative folds
/// defer native execution until the enclosing expression demands its value.
#[derive(Default)]
pub(super) struct ConstantCallees<'a> {
    pub(super) local: Option<&'a mut ConstantFunctions>,
    pub(super) imports: Option<ImportEvaluator<'a>>,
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

impl TypedExpr {
    /// Evaluate a lexical constant. Module initializers may additionally
    /// invoke the checked local functions visible at their declaration.
    pub(super) fn fold<'a>(
        &self,
        names: &BTreeMap<String, ConstantBinding>,
        remaining: &'a mut usize,
        replaying: bool,
        usage: ConstantUse,
        callees: ConstantCallees<'a>,
        enums: &'a BTreeMap<String, CheckedEnum>,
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
}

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

    /// Return the checked let's statement index if this use requires the
    /// checker to evaluate its initializer again.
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
    imports: Option<ImportEvaluator<'a>>,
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
        let evaluate = self.imports.as_mut()?;
        match evaluate(id, args) {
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
            .filter_map(|(p, value)| Some((p.binding_name()?, value.clone())))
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

impl TypedFor {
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
            TypedIterable::Range { start } if self.uses_element() => {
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
            if self.uses_element() {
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

impl TypedMatchPattern {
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
            K::StaticSlice { value, start } => {
                let value = value.constant_with_budget(names, remaining)?;
                let width = bits(&self.ty)?.1;
                Some(IrValue::Bits(
                    value
                        .as_bits()
                        .ok()?
                        .width_slice(*start as i64, width as i64),
                ))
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
        ConstantBinding, ConstantCallees, ConstantFailure, ConstantFunctions, ConstantUse,
    };
    use crate::typed::{CheckedStmtKind, TypedExpr, TypedExprKind};
    use crate::{check_module, parse_module};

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
#[allow(local_let_as_const)]
block ordinary(clk) -> u32 {{ {} }}
#[allow(local_let_as_const)]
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
