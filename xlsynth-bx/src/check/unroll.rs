// SPDX-License-Identifier: Apache-2.0

//! Expand structural loops with a fresh lexical scope per iteration. Skipped
//! bodies still resolve names without instantiating hardware.

use super::callables::{CallbackSource, MapCallee};
use super::generic_blocks::callback_argument_name;
use super::struct_parametrics::StructWitness;
use super::*;
use crate::ast::{
    BindingPattern, CallParametricKind, CallParametricRef, ForIterable, ForSyntax, MapExpr,
    ScopeStatement, StructArgumentRef, StructParametricRef, UnrollFor, UnrollMap,
    align_call_parametrics,
};
use crate::infer_literal::{BindingWidths, decimal_bound};
use crate::typed::TypedIterable;
use std::borrow::Cow;
use std::cell::Cell;
use xlsynth_pir::IrBits;

/// The declaration that can supply formals without instantiating a skipped
/// call.
enum LexicalTemplate<'m> {
    Block(Option<&'m Block>),
    Function(&'m Function),
    Imported { module: String, member: String },
    None,
}

/// Static bounds for a fold. Keep the index in its source bit width and
/// convert only the distance between endpoints to a host iteration count.
pub(super) struct StaticRange {
    pub ty: Type,
    pub first: IrBits,
    pub count: usize,
    pub widths: Option<BindingWidths>,
    pub operands: Vec<TypedExpr>,
}

/// Advance a full-width range index or project an element from a shared array.
enum UnrollElements {
    Range { next: IrBits, step: IrBits },
    Array(TypedExpr),
}

/// One checked iterable shared by the source-ordered copies of an unrolled
/// body.
struct UnrollInput {
    element_type: Type,
    widths: Option<BindingWidths>,
    count: usize,
    elements: Option<UnrollElements>,
    operands: Vec<TypedExpr>,
}

/// The first lane of a nonempty pure map can supply a sibling's element
/// type. Retain its scoped result and the advanced input for elaboration.
pub(super) struct PreparedMapLane {
    input: UnrollInput,
    result: Rc<Expr>,
    concrete: bool,
    /// A deferred constructor can reuse this lane without rechecking its lets.
    binding_types: Option<BindingTypes>,
}

impl PreparedMapLane {
    pub(super) fn count(&self) -> usize {
        self.input.count
    }
}

impl UnrollElements {
    fn next(&mut self, ordinal: usize, element_type: &Type) -> Result<TypedExpr, String> {
        let kind = match self {
            Self::Range { next, step } => {
                let following = next.add(step);
                K::Literal(IrValue::Bits(std::mem::replace(next, following)))
            }
            Self::Array(array) => match &array.kind {
                K::Literal(value) => {
                    K::Literal(value.get_element(ordinal).map_err(|e| e.to_string())?)
                }
                _ => K::Index {
                    value: Box::new(array.clone()),
                    index: Box::new(TypedExpr {
                        ty: Type::unsigned(32),
                        kind: K::Literal(
                            IrValue::make_ubits(32, ordinal as u64).map_err(|e| e.to_string())?,
                        ),
                    }),
                    constant_index: true,
                },
            },
        };
        Ok(TypedExpr {
            ty: element_type.clone(),
            kind,
        })
    }
}

/// State hidden by a loop-local name. Restore it when leaving the iteration.
pub(super) struct Shadowed {
    pub(super) name: String,
    value: Option<TypedExpr>,
    type_alias: Option<super::scope::LocalTypeAlias>,
    /// A function-local binding in a map can shadow an enclosing loop value.
    outer_loop_value: Option<TypedExpr>,
    widths: Option<BindingWidths>,
    declared: bool,
    /// A nearer binding can hide an eligible constant match pattern.
    outer_constant_pattern: Option<String>,
    outer_default: Option<observations::SignatureCalls>,
}

impl BodyChecker<'_, '_> {
    /// Structural iterations and generic specializations elaborate separate
    /// copies of their bodies.
    pub(super) fn replaying_body(&self) -> bool {
        !self.iteration_path.is_empty()
            || self.specialization.is_some()
            || self.function_spec.is_some()
    }

    /// Both elaborated iterations and counted bodies have lexical loop values.
    pub(super) fn in_loop_scope(&self) -> bool {
        self.in_counted_body
            || self.iteration_path.len() > self.map_scope.map_or(0, |s| s.outer_iterations)
    }

    pub(super) fn scoped_widths(&self) -> Option<WidthLookup<'_>> {
        (!self.loop_values.is_empty() || !self.function_values.is_empty())
            .then(|| WidthLookup::scoped_locals(&self.inferred_bindings, &self.loop_values))
    }

    /// A specialized body shares its budget with its registry. Other bodies
    /// own their expansion budget, including work inside their map lambdas.
    pub(super) fn expansion_budget(&mut self) -> &mut ExpansionBudget {
        if let Some(registry) = &mut self.specializations
            && self.specialization.is_some()
        {
            return &mut registry.expansion_budget;
        }
        if let Some(registry) = &mut self.function_registry
            && (self.function_spec.is_some() || registry.checking_definition())
        {
            return &mut registry.expansion_budget;
        }
        &mut self.expansion_budget
    }

    /// Charge expanded folds and range operands to their source body.
    pub(super) fn charge_expansion(&mut self, expression: &str, work: usize) -> Result<(), String> {
        self.expansion_budget().charge(
            ExpansionCost::Elaboration,
            work,
            format_args!("{expression} exceeds"),
        )
    }

    /// Child-producing loops occupy an unconditional binding or block result.
    /// Other expression positions can use the same fold with pure values.
    pub(super) fn scoped_result(
        &mut self,
        expr: &Expr,
        expected: Option<&Type>,
        structural: bool,
    ) -> Result<TypedExpr, String> {
        if self.kind == BodyKind::Function && !matches!(expr, Expr::Scope { .. }) {
            return self.with_prepared_value(expr, |checker, value| {
                checker.elaborate_result(value, expected, structural)
            });
        }
        self.elaborate_result(expr, expected, structural)
    }

    /// Elaborate a result after its contributing lexical scopes are available.
    pub(super) fn elaborate_result(
        &mut self,
        expr: &Expr,
        expected: Option<&Type>,
        structural: bool,
    ) -> Result<TypedExpr, String> {
        match expr {
            Expr::UnrollFor(fold) => {
                self.unroll(fold, CarryContext::Expected(expected), structural)
            }
            // A map body can directly return another map, bypassing
            // expr_in_group.
            Expr::UnrollMap(map) => stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
                self.unroll_map(map, expected, structural)
            }),
            _ if expected.is_none() => self.inferred_expr(expr),
            _ => self.expr(expr, expected),
        }
    }

    /// Identify a direct child call using the same lookup as ordinary block
    /// lets.
    pub(super) fn direct_block_call<'e>(
        &self,
        expr: &'e Expr,
    ) -> Option<(&'e str, &'e [Expr], &'e [Expr])> {
        let (name, parametrics, args) = match expr {
            Expr::Call { name, args, .. } | Expr::MapBeforeUse { name, args, .. } => {
                (name, &[][..], args)
            }
            Expr::ParametricCall {
                name,
                parametrics,
                args,
                ..
            } => (name, parametrics.as_slice(), args),
            _ => return None,
        };
        (self.decls.is_block(name)
            && self.callback_index(name).is_none()
            && !self.has_local_name(name))
        .then_some((name, parametrics, args))
    }

    /// Check an ordinary binding or elaborate its child instance.
    pub(super) fn let_value(
        &mut self,
        name: Option<&str>,
        expr: &Expr,
        expected: Option<&Type>,
        structural: bool,
        instance_name: Option<&str>,
    ) -> Result<TypedExpr, String> {
        if let Some((target, parametrics, args)) = self.direct_block_call(expr) {
            if self.kind == BodyKind::Function || !structural {
                return Err(self.block_in_value_error(target));
            }
            return self.block_call(name, instance_name, target, parametrics, args, expected);
        }
        if let Some(label) = instance_name {
            return Err(format!(
                "#[instance_name({label:?})] must annotate a let binding that directly instantiates a block"
            ));
        }
        self.scoped_result(expr, expected, structural)
    }

    /// Share a loop-local initializer across uses without copying its
    /// expression tree into the next iteration. Constant carries need no
    /// hardware binding.
    fn share_loop_value(&mut self, value: TypedExpr, observe_folded_array: bool) -> TypedExpr {
        if matches!(value.runtime_result().kind, K::Name(_) | K::Literal(_)) {
            return self.share_scoped_value(value);
        }
        let ty = value.ty.clone();
        let constexpr = value.has_constant_inputs(&self.constexpr_names);
        let constant = self.fold_constant(&value, constexpr);
        if constexpr {
            match constant {
                Some(ConstantBinding::Known(v)) => {
                    if observe_folded_array {
                        self.observe_pure_test_discard(value);
                    }
                    return TypedExpr {
                        ty,
                        kind: K::Literal(v),
                    };
                }
                Some(ConstantBinding::Selected { value: folded, .. }) => {
                    // The ordinary BX carry folded to a literal. Keep the
                    // original expression for stricter constexpr evaluation
                    // without lowering its arithmetic into the runtime loop.
                    let result = TypedExpr {
                        ty,
                        kind: K::Literal(folded),
                    };
                    if self.preserve_assert_inputs {
                        if observe_folded_array {
                            self.observe_pure_test_discard(value.clone());
                        }
                        let operand = self.retain_constexpr_operand(value);
                        return scope::sequence(vec![operand], result);
                    }
                    if observe_folded_array {
                        self.observe_pure_test_discard(value);
                    }
                    return result;
                }
                _ => { /* A runtime or deferred carry still needs a shared binding. */ }
            }
        }
        // This name is internal to the checked block and cannot occur in BX.
        let name = if self.in_erased_operand {
            format!(
                "{}{}",
                crate::typed::CONSTEXPR_PREFIX,
                self.statements.len()
            )
        } else {
            format!("$unroll_{}", self.unroll_binding_count)
        };
        self.unroll_binding_count += 1;
        if constexpr {
            self.constexpr_names.insert(name.clone());
        }
        if let Some(v) = constant {
            self.constants.insert(name.clone(), v);
        }
        self.push_statement(CheckedStmtKind::Let {
            name: name.clone(),
            value,
        });
        TypedExpr {
            ty,
            kind: K::Name(name),
        }
    }

    /// Fold a pure BX array factory with the speculative budget before
    /// building its projections. Runtime inputs and expensive factories can
    /// still supply their elements through one shared array.
    fn share_unroll_array(&mut self, array: TypedExpr, observe_folded_array: bool) -> TypedExpr {
        if !array.has_constant_inputs(&self.constexpr_names)
            || matches!(array.runtime_result().kind, K::Name(_) | K::Literal(_))
        {
            return self.share_loop_value(array, observe_folded_array);
        }
        let had_functions = self.constant_functions.is_some();
        self.enable_constant_functions();
        let shared = self.share_loop_value(array, observe_folded_array);
        if !had_functions {
            self.constant_functions = None;
        }
        shared
    }

    /// Keep the source identity of a written let until its type is known.
    pub(super) fn bind_scoped_let(
        &mut self,
        binding: &BindingName,
        value: TypedExpr,
        widths: Option<BindingWidths>,
        saved: &mut Vec<Shadowed>,
    ) {
        self.record_binding(binding, &value.ty);
        self.bind_scoped_value(&binding.name, value, widths, saved);
    }

    /// Install a source binding, preserving shadowed outer values and literal
    /// inference.
    pub(super) fn bind_scoped_value(
        &mut self,
        name: &str,
        value: TypedExpr,
        widths: Option<BindingWidths>,
        saved: &mut Vec<Shadowed>,
    ) {
        if name == "_" {
            return;
        }
        self.shadow_scoped_name(name, saved);
        let scope = if self.in_loop_scope() {
            &mut self.loop_values
        } else {
            &mut self.function_values
        };
        scope.insert(name.to_owned(), value);
        if let Some(mut widths) = widths {
            widths.bind_in_scope(self.width_scope());
            self.inferred_bindings.insert(name.to_owned(), widths);
        }
    }

    /// Save the current meaning of a name before a declaration of either kind.
    pub(super) fn shadow_scoped_name(&mut self, name: &str, saved: &mut Vec<Shadowed>) {
        let (values, outer_loop_value) = if self.in_loop_scope() {
            (&mut self.loop_values, None)
        } else {
            (&mut self.function_values, self.loop_values.remove(name))
        };
        saved.push(Shadowed {
            name: name.to_owned(),
            value: values.remove(name),
            type_alias: self.local_type_aliases.remove(name),
            outer_loop_value,
            widths: self.inferred_bindings.remove(name),
            declared: self.names.insert(name.to_owned()),
            outer_constant_pattern: self.constant_pattern_names.take(name),
            outer_default: self.default_calls.remove(name),
        });
    }

    pub(super) fn leave_scope(&mut self, saved: Vec<Shadowed>) {
        let in_loop = self.in_loop_scope();
        for old in saved.into_iter().rev() {
            if let Some(calls) = old.outer_default {
                self.default_calls.insert(old.name.clone(), calls);
            }
            self.constant_pattern_names.remove(&old.name);
            if let Some(ty) = old.type_alias {
                self.local_type_aliases.insert(old.name.clone(), ty);
            } else {
                self.local_type_aliases.remove(&old.name);
            }
            if let Some(name) = old.outer_constant_pattern {
                self.constant_pattern_names.insert(name);
            }
            let values = if in_loop {
                &mut self.loop_values
            } else {
                &mut self.function_values
            };
            if let Some(value) = old.value {
                values.insert(old.name.clone(), value);
            } else {
                values.remove(&old.name);
            }
            if let Some(value) = old.outer_loop_value {
                self.loop_values.insert(old.name.clone(), value);
            }
            if let Some(widths) = old.widths {
                self.inferred_bindings.insert(old.name.clone(), widths);
            } else {
                self.inferred_bindings.remove(&old.name);
            }
            if old.declared {
                self.names.remove(&old.name);
            }
        }
    }

    /// Counted loops and maps prepare both bound scopes before unification.
    /// The initializers in those scopes are also compile-time expressions.
    pub(super) fn scoped_range(
        &mut self,
        start: &Expr,
        limit: &Expr,
        hint: Option<&Type>,
        inclusive: bool,
        keyword: &str,
    ) -> Result<StaticRange, String> {
        self.without_runtime_assertions(|checker| {
            checker.with_scoped_results(&[start, limit], |checker, bounds| {
                checker.static_range(
                    bounds[0],
                    bounds[1],
                    hint,
                    inclusive,
                    keyword,
                    ConstantUse::Bx,
                )
            })
        })
    }

    /// Resolve compatible bound types and count their distance without
    /// narrowing the source values, including ranges crossing signed zero.
    pub(super) fn static_range(
        &mut self,
        start: &Expr,
        limit: &Expr,
        hint: Option<&Type>,
        inclusive: bool,
        keyword: &str,
        usage: ConstantUse,
    ) -> Result<StaticRange, String> {
        let (lo, hi, inferred) = self.without_runtime_assertions(|checker| {
            checker.with_prepared_pair(start, limit, |checker, start, limit| {
                let bounds = [start, limit].map(Expr::width_operand);
                let simple = decimal_bound(bounds[0], &checker.inferred_bindings)?
                    && decimal_bound(bounds[1], &checker.inferred_bindings)?;
                let (lo, hi) = if simple {
                    // A scoped literal may already be materialized at its
                    // minimum. Its exact decimal value can still widen.
                    checker.with_parametric_context(|checker| checker.pair(start, limit, hint))?
                } else {
                    // Inspect inferred bindings even in a block: a stored
                    // minimum is not an independent width witness.
                    let anchored = checker.with_dslx_value_context(|checker| {
                        Ok(checker.has_concrete_element_type(bounds[0])?
                            || checker.has_concrete_element_type(bounds[1])?)
                    })?;
                    if !anchored {
                        return Err(format!(
                            "{keyword} range bounds require a concrete bit type"
                        ));
                    }
                    let independent = checker.range_bound_type(&bounds)?;
                    checker.pair(start, limit, independent.as_ref())?
                };
                if usage == ConstantUse::Declaration
                    && bits(&lo.ty).is_some_and(|(signed, _)| signed)
                {
                    for bound in [start, limit] {
                        check_argument_widths(
                            bound,
                            &lo.ty,
                            Some(&checker.inferred_bindings),
                            None,
                        )?;
                    }
                }
                let inferred = hint.is_none() && simple;
                Ok((lo, hi, inferred))
            })
        })?;
        if let Some(expected) = hint
            && !compatible(expected, &lo.ty)
        {
            return Err(format!("expected {expected}, got {}", lo.ty));
        }
        let (signed, width) =
            bits(&lo.ty).ok_or_else(|| format!("{keyword} range requires integer bounds"))?;
        let mut constant = |bound: &TypedExpr| {
            if bound.has_constant_inputs(&self.constexpr_names)
                && let Some(value) = self.checked_constant_for(bound, usage)?
                && let Ok(bits) = value.to_bits()
            {
                return Ok(bits);
            }
            Err(format!(
                "{keyword} range bounds must be compile-time constants"
            ))
        };
        let first = constant(&lo)?;
        let last = constant(&hi)?;
        if if signed {
            last.slt(&first)
        } else {
            last.ult(&first)
        } {
            return Err(format!("{keyword} range limit precedes its start"));
        }
        let count = ir_bits_to_usize(&last.sub(&first))
            .and_then(|n| n.checked_add(usize::from(inclusive)))
            .ok_or_else(|| format!("{keyword} range too large"))?;
        let ty = lo.ty.clone();
        let operands = if self.preserve_assert_inputs {
            [lo, hi]
                .into_iter()
                .filter(|v| !matches!(v.kind, K::Literal(_)))
                .collect()
        } else {
            Vec::new()
        };
        Ok(StaticRange {
            ty,
            first,
            count,
            widths: inferred.then(|| BindingWidths::scalar(signed, width)),
            operands,
        })
    }

    /// Bound evaluation may instantiate a helper whose call disappears from IR.
    /// Keep helper execution scoped to the range expression.
    pub(super) fn array_range_bounds(
        &mut self,
        start: &Expr,
        limit: &Expr,
        inclusive: bool,
        element: Option<&Type>,
    ) -> Result<StaticRange, String> {
        let prior_callees = self.callee_specialization_count();
        let had_functions = self.constant_functions.is_some();
        self.enable_constant_functions();
        let range = self.static_range(
            start,
            limit,
            element,
            inclusive,
            "array",
            ConstantUse::Declaration,
        );
        if !had_functions {
            self.constant_functions = None;
        }
        if self.callee_specialization_count() > prior_callees {
            self.decls.constexpr_instantiated_callee.set(true);
        }
        range
    }

    /// Check an array-valued range against its contextual element type and
    /// length.
    pub(super) fn range_value(
        &mut self,
        start: &Expr,
        limit: &Expr,
        inclusive: bool,
        element: Option<&Type>,
        length: Option<usize>,
    ) -> Result<TypedExpr, String> {
        let range = self.array_range_bounds(start, limit, inclusive, element)?;
        if let Some(length) = length {
            self.check_array_length(range.count, length, false, 0)?;
        }
        self.materialize_range(range, "array range")
    }

    /// Materialize a checked constant range, preserving the element type for
    /// an empty result and charging the expanded layout before allocation.
    pub(super) fn materialize_range(
        &mut self,
        range: StaticRange,
        budget: &str,
    ) -> Result<TypedExpr, String> {
        let ty = Type::array(range.ty, range.count);
        let shape = self.structs.type_shape(&ty, MAX_ELABORATION_DEPTH)?;
        self.charge_expansion(budget, shape.scalar_array_expansion_work(range.count))?;
        let mut index = range.first;
        let width = index.get_bit_count();
        let one = IrBits::from_lsb_fn(width, |i| i == 0);
        let mut elements = Vec::with_capacity(range.count);
        for _ in 0..range.count {
            let next = index.add(&one);
            elements.push(IrValue::Bits(index));
            index = next;
        }
        let value =
            IrValue::make_array_typed(IrType::Bits(width), &elements).map_err(|e| e.to_string())?;
        Ok(super::scope::sequence(
            range.operands,
            TypedExpr {
                ty,
                kind: K::Literal(value),
            },
        ))
    }

    /// Resolve an unrolled iterable outside the scope of its element and carry.
    pub(super) fn unroll_iteration(
        &mut self,
        iterable: &ForIterable,
        hint: Option<&Type>,
        keyword: &str,
    ) -> Result<counted_for::Iteration, String> {
        match iterable {
            ForIterable::Range {
                start,
                limit,
                inclusive,
            } => Ok(self
                .static_range(start, limit, hint, *inclusive, keyword, ConstantUse::Bx)?
                .into()),
            ForIterable::Array(Expr::Name(name))
                if let Some(iteration) = self.prepared_loop_iterables.remove(name) =>
            {
                Ok(iteration)
            }
            ForIterable::Array(value) => {
                let prior_callees = self.callee_specialization_count();
                let iteration = self.array_iteration(value, hint, keyword)?;
                if self.callee_specialization_count() > prior_callees {
                    // A folded array, a wildcard, or a zero-trip loop can
                    // consume a specialized factory entirely at compile time.
                    self.decls.constexpr_instantiated_callee.set(true);
                }
                Ok(iteration)
            }
        }
    }

    /// Check the expansion cost before sharing an array or enumerating range
    /// indices.
    fn prepare_unroll(
        &mut self,
        iterable: &ForIterable,
        element: &BindingPattern,
        hint: Option<&Type>,
        statements: usize,
        keyword: &str,
    ) -> Result<UnrollInput, String> {
        let iteration = self.unroll_iteration(iterable, hint, keyword)?;
        let count = iteration.count;
        let element_work = match &iteration.iterable {
            TypedIterable::Range { start } => start.get_bit_count().div_ceil(64).max(1),
            TypedIterable::Array(_) => {
                // Each projection owns its IR type. A folded wide scalar
                // element also owns the limbs that hold its value.
                let nodes = self
                    .structs
                    .type_shape(&iteration.ty, MAX_ELABORATION_DEPTH)?
                    .ir_nodes;
                nodes.max(repr_bits(&iteration.ty).map_or(1, |(_, width)| width.div_ceil(64)))
            }
        };
        self.charge_expansion(
            keyword,
            count.saturating_mul(statements.saturating_add(element_work)),
        )?;
        let mut operands = iteration.operands;
        let discard_element =
            matches!(element, BindingPattern::Name(binding) if binding.is_wildcard());
        let observe_folded_array = self.decls.evaluate_pure_test_discards
            && self.source_kind == BodyKind::Function
            && !self.in_erased_operand;
        let elements = if count == 0 || discard_element {
            if observe_folded_array && let TypedIterable::Array(array) = iteration.iterable {
                self.observe_pure_test_discard(array);
            }
            None
        } else {
            Some(match iteration.iterable {
                TypedIterable::Range { start } => UnrollElements::Range {
                    step: IrBits::from_lsb_fn(start.get_bit_count(), |i| i == 0),
                    next: start,
                },
                TypedIterable::Array(array) => {
                    let array = self.share_unroll_array(array, observe_folded_array);
                    // The element binding uses the array even when its name
                    // never occurs in the body.
                    if self.preserve_assert_inputs && !matches!(array.kind, K::Literal(_)) {
                        operands.push(array.clone());
                    }
                    UnrollElements::Array(array)
                }
            })
        };
        Ok(UnrollInput {
            element_type: iteration.ty,
            widths: iteration.widths,
            count,
            elements,
            operands,
        })
    }

    /// Bind the projected input under its source pattern and restore the
    /// caller's scope after the iteration, including when checking its body
    /// fails.
    fn with_unroll_element<T>(
        &mut self,
        input: &mut UnrollInput,
        element: &BindingPattern,
        ordinal: usize,
        check: impl FnOnce(&mut Self, &mut Vec<Shadowed>) -> Result<T, String>,
    ) -> Result<T, String> {
        self.iteration_path.push(ordinal);
        let enclosing_span = self.statement_span;
        let mut saved = Vec::new();
        let result = (|| {
            if let Some(elements) = &mut input.elements {
                let item = elements.next(ordinal, &input.element_type)?;
                self.bind_pattern(element, item, input.widths.clone(), &mut saved)?;
            }
            check(self, &mut saved)
        })();
        self.leave_scope(saved);
        // A failure belongs to the innermost statement still being checked.
        if result.is_ok() {
            self.statement_span = enclosing_span;
        }
        self.iteration_path.pop();
        result
    }

    /// Elaborate one body per element in source order, including structural
    /// instances in a block. The ordinal identifies each copy independently
    /// of the value bound to its element pattern.
    pub(super) fn unroll(
        &mut self,
        fold: &UnrollFor,
        context: CarryContext,
        structural: bool,
    ) -> Result<TypedExpr, String> {
        self.validate_loop_binders(&fold.element, &fold.accumulator)?;
        self.check_loop_wires(
            &[&fold.element, &fold.accumulator],
            &fold.body,
            fold.body_spans.as_deref(),
            structural,
        )?;
        let annotation = fold
            .annotation
            .as_ref()
            .map(|(i, a)| Ok::<_, String>((self.source_type(i)?, self.source_type(a)?)))
            .transpose()?;
        let mut input = self.prepare_unroll(
            &fold.iterable,
            &fold.element,
            annotation.as_ref().map(|(element, _)| element),
            fold.body.len(),
            "unroll_for!",
        )?;
        let seed = self.loop_seed(
            &fold.seed,
            annotation.as_ref().map(|(_, a)| a),
            context,
            |checker, acc_hint| {
                if acc_hint.is_none() && minimum_type(&fold.seed)?.is_some() {
                    return Err(
                    "unroll_for! needs a typed seed or accumulator for an implicit literal result"
                        .into(),
                );
                }
                checker.scoped_result(&fold.seed, acc_hint, false)
            },
        )?;
        let mut carry = self.share_loop_value(seed, false);
        if input.count == 0 {
            scope::check_empty_binder_type(&fold.element, &input.element_type)?;
            scope::check_empty_binder_type(&fold.accumulator, &carry.ty)?;
            self.check_empty_loop_names(
                "unroll_for!",
                &[&fold.element, &fold.accumulator],
                &fold.body,
                &fold.result,
                structural,
            )?;
            return Ok(scope::sequence(input.operands, carry));
        }
        let mut previous_carries = Vec::new();
        for ordinal in 0..input.count {
            let acc_type = carry.ty.clone();
            // A constexpr helper executes the seed and each iteration even
            // when the next iteration ignores its accumulator. Nonliteral
            // carries are already shared, so each reference is stored once.
            if self.preserve_assert_inputs && !matches!(carry.kind, K::Literal(_)) {
                previous_carries.push(carry.clone());
            }
            carry =
                self.with_unroll_element(&mut input, &fold.element, ordinal, |checker, saved| {
                    checker.bind_pattern(&fold.accumulator, carry, None, saved)?;
                    checker.unroll_bindings(
                        &fold.body,
                        fold.body_spans.as_deref(),
                        structural,
                        ordinal,
                        "unroll_for!",
                        saved,
                    )?;
                    let value = checker
                        .scoped_result(&fold.result, Some(&acc_type), structural)
                        .map_err(|e| format!("unroll_for! iteration {ordinal}: {e}"))?;
                    Ok(checker.share_loop_value(value, false))
                })?;
        }
        let result = if previous_carries.is_empty() {
            carry
        } else {
            TypedExpr {
                ty: carry.ty.clone(),
                kind: K::Sequence {
                    operands: previous_carries,
                    result: Box::new(carry),
                    bytecode_only: true,
                },
            }
        };
        Ok(scope::sequence(input.operands, result))
    }

    /// Collect the body result of each iteration in the same order as the
    /// input.
    pub(super) fn unroll_map(
        &mut self,
        map: &UnrollMap,
        expected: Option<&Type>,
        structural: bool,
    ) -> Result<TypedExpr, String> {
        self.validate_loop_pattern(&map.element)?;
        self.check_loop_wires(
            &[&map.element],
            &map.body,
            map.body_spans.as_deref(),
            structural,
        )?;
        let prepared = match &map.iterable {
            ForIterable::Array(Expr::Name(name)) => self.prepared_map_lanes.remove(name),
            _ => None,
        };
        let (mut input, mut first_result) = match prepared {
            Some(lane) => {
                self.commit_binding_types(lane.binding_types);
                (lane.input, Some(lane.result))
            }
            None => (
                self.prepare_unroll(
                    &map.iterable,
                    &map.element,
                    None,
                    map.body.len(),
                    "unroll_map!",
                )?,
                None,
            ),
        };
        let expected_element = match expected {
            Some(Type::Array { element, size }) => {
                self.check_array_length(input.count, *size, false, 0)?;
                Some(element.as_ref())
            }
            Some(other) => return Err(format!("expected {other}, got an array")),
            None => None,
        };
        if input.count == 0 {
            scope::check_empty_binder_type(&map.element, &input.element_type)?;
            self.check_empty_loop_names(
                "unroll_map!",
                &[&map.element],
                &map.body,
                &map.result,
                structural,
            )?;
            if expected.is_none() {
                return Err(
                    "empty unroll_map! needs an array type to determine its result element type"
                        .into(),
                );
            }
            let (ty, kind) = self.array_literal(&[], expected, false)?;
            return Ok(scope::sequence(input.operands, TypedExpr { ty, kind }));
        }
        let mut values: Vec<TypedExpr> = Vec::new();
        for ordinal in 0..input.count {
            let hint = expected_element.or_else(|| values.first().map(|first| &first.ty));
            let value = if let Some(result) = first_result.take() {
                self.iteration_path.push(ordinal);
                let value = self.let_value(None, &result, hint, false, None);
                self.iteration_path.pop();
                value.map_err(|e| format!("unroll_map! iteration {ordinal}: {e}"))?
            } else {
                self.with_unroll_element(&mut input, &map.element, ordinal, |checker, saved| {
                    checker.unroll_bindings(
                        &map.body,
                        map.body_spans.as_deref(),
                        structural,
                        ordinal,
                        "unroll_map!",
                        saved,
                    )?;
                    checker
                        .with_let_initializer(
                            &map.result,
                            structural,
                            |checker, result, structural| {
                                checker.let_value(None, result, hint, structural, None)
                            },
                        )
                        .map_err(|e| format!("unroll_map! iteration {ordinal}: {e}"))
                })?
            };
            // Check the full output layout as soon as its element type is
            // known, before keeping any more copies of a potentially large body
            // result.
            if ordinal == 0 {
                let ty = Type::array(value.ty.clone(), input.count);
                self.structs.validate_type(&ty)?;
                values.reserve(input.count);
            }
            values.push(value);
        }
        let ty = Type::array(values[0].ty.clone(), input.count);
        let value = self.generated_expr(TypedExpr {
            ty,
            kind: K::Array(values),
        })?;
        Ok(scope::sequence(input.operands, value))
    }

    /// Inspect the actual first result of a pure map. Later iterations use its
    /// element type. Empty maps always need a type from their surrounding use.
    pub(super) fn map_element_type_witness(&mut self, map: &UnrollMap) -> Result<bool, String> {
        let ForIterable::Array(Expr::Name(name)) = &map.iterable else {
            return Ok(false);
        };
        if let Some(lane) = self.prepared_map_lanes.get(name) {
            return Ok(lane.concrete);
        }
        if self
            .prepared_loop_iterables
            .get(name)
            .is_none_or(|iteration| iteration.count == 0)
        {
            return Ok(false);
        }
        self.validate_loop_pattern(&map.element)?;
        let mut input = self.prepare_unroll(
            &map.iterable,
            &map.element,
            None,
            map.body.len(),
            "unroll_map!",
        )?;
        // Preparing an inner map here recurses along result edges.
        let (lane, binding_types) = stacker::maybe_grow(256 * 1024, 2 * 1024 * 1024, || {
            self.capture_binding_types(|checker| {
                checker.with_unroll_element(&mut input, &map.element, 0, |checker, saved| {
                    checker.check_loop_wires(&[&map.element], &map.body, None, false)?;
                    checker.unroll_bindings(&map.body, None, false, 0, "unroll_map!", saved)?;
                    let mut result = checker.capture_iteration_result(saved, &map.result);
                    if let Cow::Owned(prepared) = checker.prepare_value(&result)? {
                        result = prepared;
                    }
                    let concrete = checker.map_result_witness(&mut result)?;
                    Ok((result, concrete))
                })
            })
        });
        let (result, concrete) = lane?;
        self.prepared_map_lanes.insert(
            name.clone(),
            PreparedMapLane {
                input,
                result: Rc::new(result),
                concrete,
                binding_types,
            },
        );
        Ok(concrete)
    }

    /// Retain the first result while a caller follows its nested array lengths.
    /// The enclosing map still consumes the same prepared lane at elaboration.
    pub(super) fn map_first_result(&mut self, map: &UnrollMap) -> Result<Option<Rc<Expr>>, String> {
        self.map_element_type_witness(map)?;
        let ForIterable::Array(Expr::Name(name)) = &map.iterable else {
            return Ok(None);
        };
        Ok(self
            .prepared_map_lanes
            .get(name)
            .map(|lane| Rc::clone(&lane.result)))
    }

    /// Retain individually checked struct constructors so a later deferred
    /// field can take its type from another array without rechecking earlier
    /// fields. Ordinary result leaves use the shared scalar and map rules.
    fn map_result_witness(&mut self, result: &mut Expr) -> Result<bool, String> {
        match result {
            Expr::Tuple(fields) => {
                for field in fields {
                    if !self.map_result_witness(field)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Expr::Array(items) => {
                for item in items {
                    if self.map_result_witness(item)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Expr::If {
                then_value,
                else_value,
                ..
            } => Ok(self.map_result_witness(then_value)? || self.map_result_witness(else_value)?),
            Expr::Match { arms, .. } => {
                for arm in arms {
                    if self.map_result_witness(&mut arm.value)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Expr::Scope { result, .. }
            | Expr::SelectedOperand(result)
            | Expr::SelectedMatchArm(result) => self.map_result_witness(result),
            _ => match self.type_struct_witness(result)? {
                StructWitness::Other => self.has_concrete_element_type(result),
                StructWitness::Deferred => Ok(false),
                StructWitness::Checked(value) => {
                    let value = self.share_scoped_value(value);
                    let alias = self.capture_value_alias(None, value, None);
                    *result = Expr::Name(alias);
                    Ok(true)
                }
            },
        }
    }

    /// Elaborate lexical lets in source order while the input and optional
    /// carry remain in scope. Each iteration gets distinct children and wires.
    fn unroll_bindings(
        &mut self,
        statements: &[Stmt],
        spans: Option<&BodySpans>,
        structural: bool,
        ordinal: usize,
        keyword: &str,
        saved: &mut Vec<Shadowed>,
    ) -> Result<(), String> {
        for (index, stmt) in statements.iter().enumerate() {
            if let Some(span) = spans.and_then(|s| s.statements.get(index)) {
                self.statement_span = Some(*span);
            }
            if let Stmt::Wire { name: binding, ty } = stmt {
                let (ty, shape) = self.source_type_with_shape(ty)?;
                self.expansion_budget().charge(
                    ExpansionCost::RetainedLayout,
                    shape.ir_nodes,
                    "unrolled wire exceeds",
                )?;
                let key = format!("$wire_{}", self.unroll_binding_count);
                self.unroll_binding_count += 1;
                self.push_statement(CheckedStmtKind::Wire {
                    name: key.clone(),
                    ty: ty.clone(),
                });
                self.bind_scoped_let(
                    binding,
                    TypedExpr {
                        ty,
                        kind: K::Name(key),
                    },
                    None,
                    saved,
                );
                continue;
            }
            if let Stmt::DriveWire { name, value } = stmt {
                // check_loop_wires reserves this binding through the driver.
                let TypedExpr {
                    ty,
                    kind: K::Name(key),
                } = self.loop_values[name].clone()
                else {
                    unreachable!("checked wire must have a distinct name");
                };
                let driver = self
                    .wire_driver(key, name, &ty, value)
                    .map_err(|e| format!("{keyword} iteration {ordinal}: {e}"))?;
                self.push_statement(driver);
                continue;
            }
            if let Stmt::LetPattern(binding) = stmt {
                let init = self
                    .pattern_initializer(binding, structural)
                    .map_err(|e| format!("{keyword} iteration {ordinal}: {e}"))?;
                self.bind_pattern(&binding.pattern, init.value, init.widths, saved)
                    .map_err(|e| format!("{keyword} iteration {ordinal}: {e}"))?;
                continue;
            }
            let Stmt::Let {
                name: binding,
                ty,
                value: expr,
                instance_name,
            } = stmt
            else {
                return Err(format!(
                    "{keyword} bodies permit only let bindings and wire drivers before the result"
                ));
            };
            let name = &binding.name;
            let ty = ty.as_ref().map(|t| self.source_type(t)).transpose()?;
            let binding_error = |e| format!("{keyword} iteration {ordinal}, let '{name}': {e}");
            // Capture the selected result's widths before its lexical
            // bindings leave scope, including widths of tuple members.
            let (value, widths) = self
                .with_let_initializer(expr, structural, |checker, selected, structural| {
                    checker.with_prepared_value(selected, |checker, expr| {
                        let value = checker.let_value(
                            Some(name),
                            expr,
                            ty.as_ref(),
                            structural,
                            instance_name.as_deref(),
                        )?;
                        let widths = if ty.is_none() {
                            binding_widths(expr, &value.ty, &checker.inferred_bindings)?
                        } else {
                            None
                        };
                        Ok((value, widths))
                    })
                })
                .map_err(binding_error)?;
            let value = self.share_loop_value(value, false);
            self.bind_scoped_let(binding, value, widths, saved);
        }
        if let Some(spans) = spans {
            self.statement_span = Some(spans.output);
        }
        Ok(())
    }

    /// Check the structural site and attribute errors to the binding or driver.
    fn check_loop_wires(
        &mut self,
        patterns: &[&BindingPattern],
        body: &[Stmt],
        spans: Option<&BodySpans>,
        structural: bool,
    ) -> Result<(), String> {
        validate_loop_wires(patterns, body, structural && self.kind == BodyKind::Block).map_err(
            |(index, message)| {
                if let Some(span) = spans.and_then(|s| s.statements.get(index)) {
                    self.statement_span = Some(*span);
                }
                message
            },
        )
    }
}

/// Only wires declared in this body can be driven here. Check once before
/// expansion, including for nested loops that will have no iterations.
fn validate_loop_wires(
    patterns: &[&BindingPattern],
    body: &[Stmt],
    allow_wires: bool,
) -> Result<(), (usize, String)> {
    let Some(first) = body
        .iter()
        .position(|s| matches!(s, Stmt::Wire { .. } | Stmt::DriveWire { .. }))
    else {
        return Ok(());
    };
    if !allow_wires {
        return Err((
            first,
            "deferred wires require an unconditional structural block loop".into(),
        ));
    }
    let mut values = BTreeSet::new();
    for pattern in patterns {
        pattern.visit_names(&mut |name| {
            values.insert(name);
        });
    }
    let mut wires = BTreeMap::new();
    for (index, stmt) in body.iter().enumerate() {
        match stmt {
            Stmt::Wire { name: binding, .. } => {
                let name = &binding.name;
                if binding.is_wildcard() || wires.insert(name.clone(), false).is_some() {
                    return Err((index, format!("duplicate name '{name}'")));
                }
            }
            Stmt::DriveWire { name, .. } => {
                record_wire_driver(&mut wires, name).map_err(|e| (index, e))?;
            }
            Stmt::Let { name: binding, .. } => {
                values.insert(&binding.name);
            }
            Stmt::LetPattern(binding) => {
                binding.pattern.visit_names(&mut |name| {
                    values.insert(name);
                });
            }
            _ => { /* Other statements are rejected during body checking. */ }
        }
    }
    for (index, stmt) in body.iter().enumerate() {
        let Stmt::Wire { name: binding, .. } = stmt else {
            continue;
        };
        let name = &binding.name;
        if values.contains(name.as_str()) {
            return Err((index, format!("duplicate name '{name}'")));
        }
        if !wires[name] {
            return Err((index, format!("wire '{name}' has no driver")));
        }
    }
    Ok(())
}

/// Declaration kinds needed for type and match-pattern lookup during a
/// lexical walk without evaluation.
#[derive(Clone, PartialEq, Eq)]
enum LexicalKind {
    Value,
    Constant,
    TypeAlias {
        can_construct: bool,
        constructor: Option<Rc<str>>,
    },
}

/// Names visible during lexical checking, including zero-trip bodies.
struct LexicalScope<'a> {
    /// The root borrows names from elaboration so skipped loops need no copy
    /// of the enclosing scope.
    enclosing_names: Option<&'a BTreeSet<String>>,
    /// All root bindings in a block dimension are value parametrics.
    enclosing_constants: bool,
    declarations: BTreeMap<String, LexicalKind>,
    parent: Option<&'a LexicalScope<'a>>,
    in_lambda: bool,
    /// Permit resolving child names in this skipped body. An empty value
    /// map requires a pure body, but its skipped const-match arms can name
    /// children.
    allow_children: bool,
    /// A compile-time branch resolves the qualifying type in every arm.
    /// Member lookup on that type waits until the arm is selected.
    in_const_arm: bool,
    /// Shared across nested scopes in this one lexical walk, including
    /// zero-trip bodies that will never produce a typed expression.
    visited: &'a Cell<usize>,
}

impl<'a> LexicalScope<'a> {
    fn root(names: &'a BTreeSet<String>, visited: &'a Cell<usize>) -> Self {
        Self {
            enclosing_names: Some(names),
            enclosing_constants: false,
            declarations: BTreeMap::new(),
            parent: None,
            in_lambda: false,
            allow_children: true,
            in_const_arm: false,
            visited,
        }
    }

    fn nested(&self) -> LexicalScope<'_> {
        LexicalScope {
            enclosing_names: None,
            enclosing_constants: false,
            declarations: BTreeMap::new(),
            parent: Some(self),
            in_lambda: self.in_lambda,
            allow_children: self.allow_children,
            in_const_arm: self.in_const_arm,
            visited: self.visited,
        }
    }

    fn bind_pattern(&mut self, pattern: &BindingPattern) {
        let nodes = pattern.visit_names(&mut |name| self.bind_pattern_name(name));
        self.visited.set(self.visited.get().saturating_add(nodes));
    }

    /// An unrolled binding or lambda parameter can discard its value with `_`.
    fn bind_pattern_name(&mut self, name: &str) {
        if name != "_" {
            self.bind(name, LexicalKind::Value);
        }
    }

    fn bind(&mut self, name: &str, kind: LexicalKind) {
        self.declarations.insert(name.to_owned(), kind);
    }

    /// Find the lexical scope that introduced a visible name.
    fn lookup(&self, name: &str) -> Option<&Self> {
        let mut scope = Some(self);
        while let Some(current) = scope {
            if current.declarations.contains_key(name)
                || current
                    .enclosing_names
                    .is_some_and(|names| names.contains(name))
            {
                return Some(current);
            }
            scope = current.parent;
        }
        None
    }

    fn contains(&self, name: &str) -> bool {
        self.lookup(name).is_some()
    }
}

/// The syntactic role of a nominal name in a skipped loop body.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NominalUse {
    Annotation,
    StructField,
    Constructor,
    AppliedStruct,
}

impl BodyChecker<'_, '_> {
    /// Combine declaration kinds seen in this walk with the concrete
    /// enclosing scope, preserving lexical shadowing of either kind.
    fn lexical_kind(&self, locals: &LexicalScope<'_>, name: &str) -> Option<LexicalKind> {
        let Some(scope) = locals.lookup(name) else {
            return self
                .signature_parameters
                .filter(|params| params.contains(name))
                .map(|_| LexicalKind::Value);
        };
        Some(scope.declarations.get(name).cloned().unwrap_or_else(|| {
            if let Some(alias) = self.local_type_aliases.get(name) {
                LexicalKind::TypeAlias {
                    can_construct: alias.can_construct,
                    constructor: alias.constructor.clone(),
                }
            } else if scope.enclosing_constants || self.constant_pattern_names.contains(name) {
                LexicalKind::Constant
            } else {
                LexicalKind::Value
            }
        }))
    }

    /// Check template names and independent dimensions in declaration order.
    pub(super) fn check_struct_template_names(&mut self, def: &StructDef) -> Result<(), String> {
        self.function_position = self.decls.positions.get(def.name.as_str()).copied();
        self.zero_binding = self.decls.zero_binding(&def.name);
        self.template_name_depth = Some(Cell::new(0));
        let visited = Cell::new(0);
        let names = self.names.clone();
        let mut locals = LexicalScope::root(&names, &visited);
        for formal in def.parametric_bindings() {
            match formal {
                StructParametricRef::Type(name) => {
                    self.function_type_bindings
                        .get_or_insert_with(|| super::Bindings::new(&[]))
                        .declare_type_parameter(name);
                }
                StructParametricRef::Value(binding) => {
                    // The formal hides an outer type even in its own
                    // annotation.
                    locals.bind(&binding.name, LexicalKind::Constant);
                    self.check_template_annotation(&binding.ty, &locals, NominalUse::Annotation)?;
                    self.constant_pattern_names.insert(binding.name.clone());
                    if let Some(default) = &binding.default {
                        self.check_expr_names(default, &locals)?;
                    }
                }
            }
        }
        for field in &def.fields {
            self.check_template_annotation(&field.ty, &locals, NominalUse::StructField)?;
        }
        Ok(())
    }

    /// Check names in block defaults before any call selects their concrete
    /// values.
    pub(super) fn check_block_default_names<'b>(
        &mut self,
        block: &'b Block,
    ) -> Result<BTreeMap<&'b str, (Type, TypeShape)>, String> {
        let mut fixed = BTreeMap::new();
        self.function_position = self.function_position.map(|at| at.saturating_sub(1));
        self.template_name_depth = Some(Cell::new(0));
        let visited = Cell::new(0);
        let names = self.names.clone();
        let mut locals = LexicalScope::root(&names, &visited);
        self.function_type_bindings = Some(Bindings::new(&[]));
        for formal in block.all_parametric_bindings() {
            match formal {
                CallParametricRef::Type(name, decl) => {
                    self.function_type_bindings
                        .as_mut()
                        .expect("block type formals")
                        .declare_type_parameter(name);
                    if let Some(default) = &decl.default {
                        if self
                            .template_depends_on_binding(SourceNode::Annotation(default), &locals)
                        {
                            self.check_template_annotation(default, &locals, NominalUse::Annotation)
                        } else {
                            self.check_type_names(default, &locals).and_then(|()| {
                                fixed.insert(name, self.source_type_with_shape(default)?);
                                Ok(())
                            })
                        }
                        .map_err(|e| format!("default for type parameter '{name}': {e}"))?;
                    }
                }
                CallParametricRef::Value(binding) => {
                    locals.bind(&binding.name, LexicalKind::Constant);
                    if let Some(default) = &binding.default {
                        self.check_expr_names(default, &locals)
                            .map_err(|e| format!("default for '{}': {e}", binding.name))?;
                    }
                }
                CallParametricRef::Callback(callback) => locals.bind_pattern_name(&callback.name),
            }
        }
        Ok(fixed)
    }

    /// Check names and fixed dimensions in the signature, then resolve the
    /// body's lexical names until a call supplies its parametric values.
    pub(super) fn check_value_template_names(&mut self, f: &Function) -> Result<(), String> {
        let position = self.decls.positions.get(f.name.as_str()).copied();
        // The signature precedes the binding of the function name.
        self.function_position = position.map(|at| at.saturating_sub(1));
        self.zero_binding = self.decls.zero_binding(&f.name);
        if !f.type_params.is_empty() {
            self.function_type_bindings = Some(super::Bindings::new(&f.type_params));
        }
        self.template_name_depth = Some(Cell::new(0));
        let visited = Cell::new(0);
        let names = self.names.clone();
        let mut locals = LexicalScope::root(&names, &visited);
        let mut prefix = Bindings::new(&[]);
        for formal in f.all_parametric_bindings() {
            match formal {
                CallParametricRef::Type(name, decl) => {
                    prefix.declare_type_parameter(name);
                    if let Some(default) = &decl.default {
                        // Function annotations can refer to any type formal. A
                        // type default sees only its lexical declaration
                        // prefix.
                        let all = self.function_type_bindings.replace(prefix);
                        let checked = self.check_template_annotation(
                            default,
                            &locals,
                            NominalUse::Annotation,
                        );
                        prefix = std::mem::replace(&mut self.function_type_bindings, all)
                            .expect("function type default scope");
                        checked.map_err(|e| format!("default for type parameter '{name}': {e}"))?;
                    }
                }
                CallParametricRef::Value(binding) => {
                    // DSLX introduces the formal before its annotation and
                    // default.
                    locals.bind(&binding.name, LexicalKind::Constant);
                    self.check_template_annotation(&binding.ty, &locals, NominalUse::Annotation)?;
                    self.constant_pattern_names.insert(binding.name.clone());
                    if let Some(default) = &binding.default {
                        self.check_expr_names(default, &locals)?;
                    }
                }
                CallParametricRef::Callback(callback) => {
                    for ty in callback.params.iter().chain([&callback.result]) {
                        self.check_template_annotation(ty, &locals, NominalUse::Annotation)?;
                    }
                    locals.bind_pattern_name(&callback.name);
                }
            }
        }
        // From here each callback has its declared callable role, including as
        // a named map operand. A nearer local may still shadow that binding.
        for callback in &f.callback_params {
            locals.declarations.remove(&callback.name);
        }
        self.template_callbacks = self
            .decls
            .value_template_callbacks
            .get(f.name.as_str())
            .or_else(|| {
                self.decls
                    .functions
                    .get(f.name.as_str())
                    .map(|f| &f.callback_indices)
            });
        for param in &f.params {
            locals.bind_pattern_name(&param.name);
            self.check_template_annotation(&param.ty, &locals, NominalUse::Annotation)?;
        }
        self.check_template_annotation(&f.result, &locals, NominalUse::Annotation)?;
        self.function_position = position;
        self.check_expr_names(&f.body, &locals)
    }

    /// Expressions and symbolic types can contain one another. Bound their
    /// combined nesting before a template signature is retained or evaluated.
    fn with_template_name_depth<T>(
        &self,
        check: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let Some(depth) = &self.template_name_depth else {
            return check();
        };
        let prior = depth.get();
        if prior > MAX_ELABORATION_DEPTH {
            return Err(format!(
                "value-parametric template nesting exceeds {MAX_ELABORATION_DEPTH} levels"
            ));
        }
        depth.set(prior + 1);
        let result = check();
        depth.set(prior);
        result
    }

    /// Preserve ordinary calls to visible declarations named `map`.
    pub(super) fn is_builtin_map(
        &self,
        target: &str,
        is_local: impl FnOnce(&str) -> bool,
    ) -> Result<bool, String> {
        if target == crate::bx_import::BUILTIN_MAP {
            return Ok(true);
        }
        let spelling = crate::bx_import::library_item(target).map_or(target, |(_, name)| name);
        if spelling != "map"
            || is_local(target)
            || self.callback_index(target).is_some()
            || self
                .type_bindings()
                .is_some_and(|bindings| bindings.declares(target))
        {
            return Ok(false);
        }
        // A block can call imported functions declared later. An imported
        // enum or type alias shadows the builtin once its use enters value
        // scope.
        if !self.decls.visible(target, self.block_position)
            && let Some((subject, member)) = self.resolver.lookup_enum_prefix(target)?
            && self.resolver.is_enum_or_alias(&subject, &member)
        {
            return Ok(true);
        }
        if target != "map" {
            return Ok(false);
        }
        Ok(!self.decls.visible(target, self.function_position)
            || !(self.decls.declares_function(target)
                || self.decls.is_block(target)
                || self.structs.indices.contains_key(target)
                || (self.structs.template(target).is_some()
                    || self.structs.enums.contains_key(target)
                    || self.decls.type_aliases.contains_key(target))
                    && self
                        .decls
                        .visible(target, self.function_position.or(self.block_position))
                || self.module_constant(target).is_some()
                || self.resolver.lookup(target)?.is_some()))
    }

    /// A local binder or an enclosing block port hides a module-level callee.
    fn lexical_callee_hidden(&self, name: &str, locals: &LexicalScope<'_>) -> bool {
        locals.contains(name) || self.has_local_name(name)
    }

    /// A lambda argument is available only on the built-in map.
    fn check_map_target(&self, map: &MapExpr, locals: &LexicalScope<'_>) -> Result<(), String> {
        if self.lexical_callee_hidden(&map.target, locals) {
            return Err("'map' names a local value here".into());
        }
        if !self.is_builtin_map(&map.target, |_| false)? {
            return Err("an inline lambda argument requires the built-in map".into());
        }
        Ok(())
    }

    fn check_map_body_names(
        &self,
        map: &MapExpr,
        enclosing: &LexicalScope<'_>,
    ) -> Result<(), String> {
        if let Some(ty) = &map.parameter_type {
            self.check_type_names(ty, enclosing)?;
        }
        let mut body_scope = enclosing.nested();
        body_scope.in_lambda = true;
        body_scope.bind_pattern_name(&map.parameter);
        if let Some(ty) = &map.result_type {
            self.check_type_names(ty, &body_scope)?;
        }
        self.check_expr_names(&map.body, &body_scope)
    }

    /// Validate the entire lambda subtree, including untaken branches and
    /// zero-trip structural loops, before any constants can be substituted.
    pub(super) fn check_map_names(&mut self, map: &MapExpr) -> Result<(), String> {
        let visited = Cell::new(0);
        let enclosing = LexicalScope::root(&self.names, &visited);
        self.check_map_target(map, &enclosing)?;
        if self.map_scope.is_none() {
            self.check_map_body_names(map, &enclosing)?;
            if self.replaying_body() {
                self.charge_expansion("map lambda", visited.get())?;
            }
        }
        Ok(())
    }

    /// DSLX resolves lexical names before unrolling, even when it never
    /// typechecks an iteration. Keep that distinction for an empty range.
    fn check_empty_loop_names(
        &mut self,
        keyword: &str,
        patterns: &[&BindingPattern],
        body: &[Stmt],
        result: &Expr,
        structural: bool,
    ) -> Result<(), String> {
        if self.map_scope.is_some() {
            // The enclosing callback already resolved names in this subtree.
            return Ok(());
        }
        let visited = Cell::new(0);
        let locals = LexicalScope::root(&self.names, &visited);
        let mut scope = locals.nested();
        // An empty fold resolves child names even in a value operand. Only a
        // structural loop can select a child in a const-match initializer.
        scope.allow_children = keyword == "unroll_for!" || structural;
        self.check_body_names(keyword, patterns, body, result, &mut scope, structural)?;
        if self.replaying_body() {
            self.charge_expansion(keyword, visited.get())?;
        }
        Ok(())
    }

    /// Resolve lexical names before a template has the bindings to evaluate the
    /// expression.
    pub(super) fn check_deferred_expr_names(&self, expr: &Expr) -> Result<(), String> {
        let visited = Cell::new(0);
        self.check_expr_names(expr, &LexicalScope::root(&self.names, &visited))
    }

    /// A block value formal is also a valid constant in a match pattern.
    pub(super) fn check_block_dimension_names(
        &mut self,
        expr: &Expr,
        names: &BTreeSet<String>,
    ) -> Result<(), String> {
        self.template_name_depth = Some(Cell::new(0));
        let visited = Cell::new(0);
        let mut scope = LexicalScope::root(names, &visited);
        scope.enclosing_constants = true;
        self.check_expr_names(expr, &scope)
    }

    /// Keep skipped arms lexically well formed without resolving their types.
    pub(super) fn check_const_arm_names<'n>(
        &mut self,
        keyword: &str,
        binders: impl IntoIterator<Item = &'n str>,
        arm: &Expr,
    ) -> Result<(), String> {
        let visited = Cell::new(0);
        let locals = LexicalScope::root(&self.names, &visited);
        let mut scope = locals.nested();
        scope.in_const_arm = true;
        for name in binders {
            scope.bind(name, LexicalKind::Constant);
        }
        let hardware = self.has_block_only_behavior.get();
        let result = self.check_expr_names(arm, &scope);
        // An inactive reference does not instantiate hardware.
        self.has_block_only_behavior.set(hardware);
        result?;
        if self.replaying_body() {
            self.charge_expansion(keyword, visited.get())?;
        }
        Ok(())
    }

    fn check_body_names(
        &self,
        keyword: &str,
        patterns: &[&BindingPattern],
        body: &[Stmt],
        result: &Expr,
        locals: &mut LexicalScope<'_>,
        structural: bool,
    ) -> Result<(), String> {
        // Skipped nested loops still resolve driver targets. Whether the loop
        // occupies a structural site matters only when it is selected.
        validate_loop_wires(patterns, body, /* allow_wires= */ true).map_err(|(_, e)| e)?;
        for pattern in patterns {
            locals.bind_pattern(pattern);
        }
        for stmt in body {
            if let Stmt::Wire { name: binding, ty } = stmt {
                self.check_type_names(ty, locals)?;
                locals.bind_pattern_name(&binding.name);
                continue;
            }
            if let Stmt::DriveWire { value, .. } = stmt {
                self.check_expr_names(value, locals)?;
                continue;
            }
            if let Stmt::LetPattern(binding) = stmt {
                self.check_let_pattern_names(&binding.pattern, locals)?;
                if let Some(ty) = &binding.ty {
                    self.check_type_names(ty, locals)?;
                }
                self.check_unrolled_initializer_names(&binding.value, locals, structural)?;
                locals.bind_pattern(&binding.pattern);
                continue;
            }
            let Stmt::Let {
                name: binding,
                value,
                ty,
                ..
            } = stmt
            else {
                return Err(format!(
                    "{keyword} bodies permit only let bindings and wire drivers before the result"
                ));
            };
            if let Some(ty) = ty {
                self.check_type_names(ty, locals)?;
            }
            self.check_unrolled_initializer_names(value, locals, structural)?;
            locals.bind_pattern_name(&binding.name);
        }
        if keyword == "unroll_map!" {
            self.check_unrolled_initializer_names(result, locals, structural)
        } else {
            // A fold result can directly contain another structural loop.
            // Only a binding or map result can select a direct child call.
            self.check_initializer_names(result, locals, structural)
                .map(|_| ())
        }
    }

    /// A structural let or map result can name a child even in an empty unroll.
    fn check_unrolled_initializer_names(
        &self,
        expr: &Expr,
        locals: &LexicalScope<'_>,
        structural: bool,
    ) -> Result<(), String> {
        if self.check_initializer_names(expr, locals, structural)? && structural {
            self.has_block_only_behavior.set(true);
        }
        Ok(())
    }

    /// An enclosing block port shadows a module name inside a symbolic type
    /// argument.
    fn reject_enclosing_type_local(&self, head: &str) -> Result<(), String> {
        if self
            .enclosing_type_locals
            .is_some_and(|contains| contains(head))
        {
            return Err(format!(
                "'{head}' names a local value in this type argument"
            ));
        }
        Ok(())
    }

    /// Resolve the base name of an annotation or constructor without
    /// instantiating a type in a lexical-only walk.
    fn check_nominal_name(
        &self,
        name: &str,
        usage: NominalUse,
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        if let Some(kind) = self.lexical_kind(locals, name) {
            return match kind {
                LexicalKind::TypeAlias { .. } if usage == NominalUse::AppliedStruct => {
                    Err(format!("type alias '{name}' takes no arguments"))
                }
                LexicalKind::TypeAlias {
                    can_construct: false,
                    ..
                } if usage == NominalUse::Constructor => {
                    Err(format!("type alias '{name}' does not name a struct"))
                }
                LexicalKind::TypeAlias { .. } => Ok(()),
                _ => Err(format!("'{name}' names a local value here")),
            };
        }
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        if !locals.contains(head) {
            self.reject_enclosing_type_local(head)?;
        }
        if self.callback_index(head).is_some() {
            return Err(format!(
                "callable parameter '{head}' may only be used as a callee"
            ));
        }
        if let Some(bindings) = self.type_bindings() {
            if usage != NominalUse::AppliedStruct && bindings.declares(name) {
                // A type parameter can lexically name a record even if this
                // specialization skips the body and binds it to a scalar.
                return Ok(());
            }
            bindings.reject_value(name)?;
        }
        if usage == NominalUse::StructField && self.structs.definition(name).is_ok() {
            // The layout schedule has already checked forward references to
            // ordinary structs that appear directly in field annotations.
            return Ok(());
        }
        self.decls
            .check_type_name_visibility(name, self.function_position)?;
        if let Some(alias) = self.decls.type_aliases.get(name) {
            return match usage {
                NominalUse::AppliedStruct => Err(format!("type alias '{name}' takes no arguments")),
                NominalUse::Constructor if !matches!(alias.ty, Type::Named(_)) => {
                    Err(format!("type alias '{name}' does not name a struct"))
                }
                _ => Ok(()),
            };
        }
        if let Some((module, member)) =
            lookup_use(name, self.resolver, |binding| locals.contains(binding))?
        {
            if usage == NominalUse::AppliedStruct {
                self.resolver
                    .check_struct_template_name(&module, &member)
                    .map(|_| ())
            } else if usage == NominalUse::Constructor
                && !self.resolver.is_struct_type(&module, &member)
                && self
                    .resolver
                    .struct_template_arity(&module, &member)
                    .is_none()
            {
                Err(format!("'{name}' does not name a struct"))
            } else {
                self.resolver.check_member_name(&module, &member)
            }
        } else if self.structs.template(name).is_some() {
            Ok(())
        } else if usage == NominalUse::AppliedStruct {
            Err(format!("'{name}' requires a struct template"))
        } else if self.structs.declared_records.contains_key(name) {
            // Name verification only needs the declaration. A specialization
            // that uses this layout will resolve its fields during elaboration.
            Ok(())
        } else if matches!(usage, NominalUse::Annotation | NominalUse::StructField)
            && self.structs.local_enum(name).is_some()
        {
            Ok(())
        } else {
            self.structs.definition(name).map(|_| ())
        }
    }

    /// Resolve the names in a struct application using each argument's kind.
    fn check_struct_argument_names(
        &self,
        args: StructLiteralArgs<'_>,
        locals: &LexicalScope<'_>,
        usage: NominalUse,
    ) -> Result<(), String> {
        for arg in args.iter() {
            match arg {
                StructArgumentRef::Type(ty) => self.check_annotation_names(ty, locals, usage)?,
                StructArgumentRef::Value(value) => self.check_expr_names(value, locals)?,
                StructArgumentRef::Integer(_) => { /* A literal has no names to resolve. */ }
            }
        }
        Ok(())
    }

    fn check_type_names(&self, ty: &Type, locals: &LexicalScope<'_>) -> Result<(), String> {
        self.check_annotation_names(ty, locals, NominalUse::Annotation)
    }

    /// Check dimensions already known in a template signature. Only traverse
    /// type operands here; skipped expressions retain their lexical checks.
    fn check_template_annotation(
        &mut self,
        ty: &Type,
        locals: &LexicalScope<'_>,
        usage: NominalUse,
    ) -> Result<(), String> {
        self.check_annotation_names(ty, locals, usage)?;
        let mut pending = vec![SourceNode::Annotation(ty)];
        while let Some(node) = pending.pop() {
            let SourceNode::Annotation(ty) = node else {
                continue;
            };
            node.push_children(&mut pending);
            match ty {
                Type::Array { size, .. } => validate_array_length(*size)?,
                Type::Bits { width, .. } | Type::Enum { width, .. } => validate_bit_width(*width)?,
                Type::ParametricArray { size, .. } => {
                    if let Some(size) =
                        self.fixed_template_dimension(size, locals, "array length")?
                    {
                        validate_array_length(size)?;
                    }
                }
                Type::ParametricBits { width, .. } => {
                    if let Some(width) =
                        self.fixed_template_dimension(width, locals, "bit width")?
                    {
                        validate_bit_width(width)?;
                    }
                }
                _ => { /* Other type nodes have no dimension of their own. */ }
            }
        }
        Ok(())
    }

    /// Evaluate an independent dimension in the template's declaration scope.
    fn fixed_template_dimension(
        &mut self,
        expr: &Expr,
        locals: &LexicalScope<'_>,
        purpose: &str,
    ) -> Result<Option<usize>, String> {
        if self.template_depends_on_binding(SourceNode::Expression(expr), locals) {
            return Ok(None);
        }
        let value = self.constexpr_operand_value(expr, &Type::unsigned(32), purpose)?;
        ir_bits_to_usize(value.as_bits().map_err(|e| e.to_string())?)
            .map(Some)
            .ok_or_else(|| "type dimension does not fit usize".into())
    }

    /// A signature operand can depend on a visible value, type, or callback.
    fn template_depends_on_binding(&self, node: SourceNode<'_>, locals: &LexicalScope<'_>) -> bool {
        node.free_lookup_names().any(|name| {
            locals.contains(name)
                || self
                    .type_bindings()
                    .is_some_and(|types| types.declares(name))
                || self.callback_index(name).is_some()
        })
    }

    fn check_annotation_names(
        &self,
        ty: &Type,
        locals: &LexicalScope<'_>,
        usage: NominalUse,
    ) -> Result<(), String> {
        self.with_template_name_depth(|| self.check_type_names_at_depth(ty, locals, usage))
    }

    fn check_type_names_at_depth(
        &self,
        ty: &Type,
        locals: &LexicalScope<'_>,
        usage: NominalUse,
    ) -> Result<(), String> {
        locals.visited.set(locals.visited.get().saturating_add(1));
        match ty {
            Type::Named(name) => self.check_nominal_name(name, usage, locals)?,
            Type::Applied { .. }
            | Type::ParametricStruct { .. }
            | Type::TypeApplied { .. }
            | Type::MixedApplied { .. } => {
                let (name, args) = ty.struct_application().expect("struct application");
                self.check_nominal_name(name, NominalUse::AppliedStruct, locals)?;
                self.check_struct_argument_names(args, locals, usage)?;
            }
            Type::Tuple(items) => {
                for item in items {
                    self.check_annotation_names(item, locals, usage)?;
                }
            }
            Type::Array { element, .. } => self.check_annotation_names(element, locals, usage)?,
            Type::ParametricArray { element, size } => {
                self.check_annotation_names(element, locals, usage)?;
                self.check_expr_names(size, locals)?;
            }
            Type::ParametricBits { signed, width } => {
                self.check_expr_names(signed, locals)?;
                self.check_expr_names(width, locals)?;
            }
            Type::Bool | Type::Bits { .. } | Type::Enum { .. } => {
                // Built-in types and resolved enums require no lexical lookup.
            }
        }
        Ok(())
    }

    /// An unused call still needs a visible callee, but DSLX checks its kind
    /// and arity only when it elaborates an iteration.
    fn check_value_name(
        &self,
        name: &str,
        locals: &LexicalScope<'_>,
        callee: bool,
    ) -> Result<(), String> {
        let name = crate::bx_import::local_callee_name(name).unwrap_or(name);
        let name = self.qualified_extern(name).unwrap_or(name);
        if name == "_" {
            return Err("cannot read the wildcard binding '_'".into());
        }
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        let qualifier = name.rsplit_once("::").map(|(prefix, _)| prefix);
        if matches!(
            self.lexical_kind(locals, head),
            Some(LexicalKind::TypeAlias { .. })
        ) {
            if head == name && !callee {
                return Err(format!("type alias '{name}' cannot be used as a value"));
            }
            if qualifier.is_some_and(|prefix| prefix != head) {
                return Err(format!(
                    "a member of type alias '{head}' cannot be a qualifier"
                ));
            }
            if locals.in_const_arm && qualifier.is_some() {
                crate::parser::validate_dslx_value_path(name)?;
            }
            return Ok(());
        }
        if locals.contains(name)
            || (!callee
                && self
                    .signature_parameters
                    .is_some_and(|params| params.contains(name)))
        {
            return Ok(());
        }
        if !locals.contains(head) {
            self.reject_enclosing_type_local(head)?;
        }
        if self.callback_index(head).is_some() {
            return Err(format!(
                "callable parameter '{head}' may only be used as a callee"
            ));
        }
        if locals.in_const_arm
            && qualifier == Some(head)
            && !locals.contains(head)
            && (self
                .type_bindings()
                .is_some_and(|bindings| bindings.declares(head))
                || crate::parser::fixed_width(head).is_some())
        {
            // A type formal is visible even when a later module declaration
            // shares its name. Its concrete members depend on specialization.
            return crate::parser::validate_dslx_value_path(name);
        }
        self.reject_type_parameter_value(name)?;
        if callee
            && super::is_call_builtin(name.strip_prefix(super::BUILTIN_PREFIX).unwrap_or(name))
        {
            return Ok(());
        }
        if !self.decls.visible(name, self.function_position) {
            return Err(format!("'{name}' is declared later in the module"));
        }
        if self.module_constant(name).is_some()
            || self.decls.declares_function(name)
            || self.decls.is_block(name)
            || callee
                && (self.structs.local_enum(name).is_some()
                    || self.decls.type_aliases.contains_key(name))
                && self
                    .decls
                    .visible(name, self.function_position.or(self.block_position))
        {
            return Ok(());
        }
        if locals.in_const_arm
            && let Some(qualifier) = qualifier
            && !locals.contains(head)
            && (self.decls.type_aliases.contains_key(qualifier)
                || self.structs.local_enum(qualifier).is_some()
                || self.structs.declared_records.contains_key(qualifier)
                || self.structs.template(qualifier).is_some()
                || self
                    .resolver
                    .lookup_enum_prefix(qualifier)?
                    .is_some_and(|(module, member)| {
                        self.resolver.has_public_type(&module, &member)
                    }))
        {
            crate::parser::validate_dslx_value_path(name)?;
            return self.decls.check_type_name_visibility(
                qualifier,
                self.function_position.or(self.block_position),
            );
        }
        if self.is_type_member_name(name)? {
            if locals.contains(head) {
                return Err(format!("'{head}' names a local value here"));
            }
            return Ok(());
        }
        if let Some((module, member)) =
            lookup_use(name, self.resolver, |binding| locals.contains(binding))?
        {
            if !callee
                && self.resolver.constant_binding(name).is_some()
                && !self.decls.visible(name, self.block_position)
            {
                return Err(format!("'{name}' is declared later in the module"));
            }
            if !callee && name.contains("::") && self.resolver.is_enum_type(&module, &member) {
                return Err(format!("enum '{name}' cannot be used as a value"));
            }
            return self.resolver.check_member_name(&module, &member);
        }
        Err(format!("unknown value '{name}'"))
    }

    /// A skipped compile-time branch resolves the child name without requiring
    /// its clock or binding its parametric signature.
    fn check_lexical_block_call(
        &self,
        name: &str,
        type_actuals: &[bool],
        hidden: bool,
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        if !locals.allow_children {
            return Err(self.block_in_value_error(name));
        }
        if locals.in_const_arm && self.kind == BodyKind::Block && !locals.in_lambda && !hidden {
            self.reject_type_parameter_value(name)?;
        } else {
            self.check_block_call_signature(name, type_actuals, hidden)?;
        }
        self.has_block_only_behavior.set(true);
        Ok(())
    }

    fn check_expr_names(&self, expr: &Expr, locals: &LexicalScope<'_>) -> Result<(), String> {
        self.check_initializer_names(expr, locals, false)
            .map(|_| ())
    }

    /// Resolve names and report a direct child call through leading
    /// compile-time selectors, using the same callee lookup as the rest of the
    /// lexical walk. A loop can contain structural bindings only when the
    /// loop itself occupies an unconditional binding or result.
    fn check_initializer_names(
        &self,
        expr: &Expr,
        locals: &LexicalScope<'_>,
        structural_unroll: bool,
    ) -> Result<bool, String> {
        self.with_template_name_depth(|| {
            self.check_expr_names_at_depth(expr, locals, structural_unroll)
        })
    }

    fn check_expr_names_at_depth(
        &self,
        expr: &Expr,
        locals: &LexicalScope<'_>,
        structural_unroll: bool,
    ) -> Result<bool, String> {
        locals.visited.set(locals.visited.get().saturating_add(1));
        let mut child_initializer = false;
        match expr {
            Expr::Scope { statements, result } => {
                let mut names = locals.nested();
                for statement in statements {
                    match statement {
                        ScopeStatement::Let(binding) => {
                            self.check_let_pattern_names(&binding.pattern, &names)?;
                            if let Some(ty) = &binding.ty {
                                self.check_type_names(ty, &names)?;
                            }
                            self.check_expr_names(&binding.value, &names)?;
                            names.bind_pattern(&binding.pattern);
                        }
                        ScopeStatement::Const(def) => {
                            if let Some(ty) = &def.ty {
                                self.check_type_names(ty, &names)?;
                            }
                            self.check_expr_names(&def.value, &names)?;
                            names.bind(&def.name, LexicalKind::Constant);
                        }
                        ScopeStatement::TypeAlias(alias) => {
                            self.check_type_names(&alias.ty, &names)?;
                            // Record the target's constructor eligibility now,
                            // before another declaration can shadow any name in
                            // the annotation.
                            let can_construct = match &alias.ty {
                                Type::Named(name) => self
                                    .check_nominal_name(name, NominalUse::Constructor, &names)
                                    .is_ok(),
                                Type::Applied { .. }
                                | Type::MixedApplied { .. }
                                | Type::TypeApplied { .. }
                                | Type::ParametricStruct { .. } => true,
                                _ => false,
                            };
                            let constructor = alias
                                .ty
                                .constructor_head()
                                .and_then(|name| self.lexical_constructor(name, &names))
                                .map(Rc::from);
                            names.bind(
                                &alias.name,
                                LexicalKind::TypeAlias {
                                    can_construct,
                                    constructor,
                                },
                            );
                        }
                        ScopeStatement::ConstAssert(assertion) => {
                            self.check_expr_names(&assertion.predicate, &names)?;
                        }
                        ScopeStatement::Assert {
                            actual, expected, ..
                        } => {
                            self.check_expr_names(actual, &names)?;
                            if let Some(expected) = expected {
                                self.check_expr_names(expected, &names)?;
                            }
                        }
                        ScopeStatement::Expression(expr) => self.check_expr_names(expr, &names)?,
                    }
                }
                self.check_expr_names(result, &names)?;
            }
            Expr::Name(name) => self.check_value_name(name, locals, /* callee= */ false)?,
            Expr::Bool(_) | Expr::ByteString(_) | Expr::Literal { ty: None, .. } => {
                /* No names to resolve. */
            }
            Expr::TypeArgument(ty) | Expr::Zero { ty, .. } | Expr::Literal { ty: Some(ty), .. } => {
                if matches!(expr, Expr::Zero { .. })
                    && !locals.contains("zero!")
                    && self.callback_index("zero!").is_some()
                {
                    return Err("callable parameter 'zero!' requires a direct call".into());
                }
                self.check_type_names(ty, locals)?
            }
            Expr::TypeBuiltin { types, args, .. } => {
                for ty in types {
                    self.check_type_names(ty, locals)?;
                }
                for arg in args {
                    self.check_expr_names(arg, locals)?;
                }
            }
            Expr::Call { name, args, .. }
            | Expr::MapBeforeUse {
                name,
                builtin_args: Some(args),
                ..
            } if self
                .is_builtin_map(name, |target| self.lexical_callee_hidden(target, locals))? =>
            {
                // A skipped iteration resolves names without checking call
                // arity.
                for (index, arg) in args.iter().enumerate() {
                    match (index, arg) {
                        (1, Expr::Name(callback)) => {
                            self.lexical_map_callee(callback, locals)?;
                        }
                        _ => self.check_expr_names(arg, locals)?,
                    }
                }
            }
            Expr::MapBeforeUse { name, .. }
                if self.is_builtin_map(name, |target| {
                    self.lexical_callee_hidden(target, locals)
                })? =>
            {
                return Err("invalid operand syntax for the built-in map".into());
            }
            Expr::Tuple(items)
            | Expr::Array(items)
            | Expr::ArrayLiteral { members: items, .. }
            | Expr::MethodCall { args: items, .. }
            | Expr::Call { args: items, .. }
            | Expr::MapBeforeUse { args: items, .. } => {
                if let Expr::ArrayLiteral {
                    annotation: Some(ty),
                    ..
                } = expr
                {
                    self.check_type_names(ty, locals)?;
                }
                if let Expr::Call { name, .. } | Expr::MapBeforeUse { name, .. } = expr {
                    let hidden = self.lexical_callee_hidden(name, locals);
                    if !hidden && self.callback_index(name).is_none() && self.decls.is_block(name) {
                        if self.kind == BodyKind::Function || locals.in_lambda {
                            return Err(format!("pure function cannot call block '{name}'"));
                        }
                        self.check_lexical_block_call(name, &[], false, locals)?;
                        child_initializer = true;
                    }
                    if self.callback_index(name).is_none() || hidden {
                        self.check_value_name(name, locals, /* callee= */ true)?;
                    }
                }
                for item in items {
                    self.check_expr_names(item, locals)?;
                }
            }
            Expr::ParametricCall {
                name,
                parametrics,
                args,
                ..
            } => {
                self.check_map_parametrics(name, parametrics, |target| {
                    self.lexical_callee_hidden(target, locals)
                })?;
                let callback = self.callback_index(name).is_some();
                let block = self.decls.is_block(name) && !callback;
                let template = self.decls.function_templates.get(name.as_str());
                let type_actuals = self.lexical_type_actuals(parametrics, locals);
                let hidden = self.lexical_callee_hidden(name, locals);
                let target = if hidden && parametrics.is_empty() {
                    // As in a plain call, no template is needed to resolve
                    // the local in a skipped iteration of `f<>(x)`.
                    self.check_value_name(name, locals, /* callee= */ true)?;
                    LexicalTemplate::None
                } else if block {
                    self.check_lexical_block_call(name, &type_actuals, hidden, locals)?;
                    if self.kind == BodyKind::Function || locals.in_lambda {
                        return Err(format!("pure function cannot call block '{name}'"));
                    }
                    child_initializer = true;
                    LexicalTemplate::Block(self.decls.templates.get(name.as_str()).map(|t| t.block))
                } else if template.is_some_and(|f| !f.has_inferred_parametrics()) {
                    let (f, _) = self.callable_template(name, hidden, &type_actuals)?;
                    LexicalTemplate::Function(f)
                } else {
                    self.check_value_name(name, locals, /* callee= */ true)?;
                    if hidden || callback || !self.decls.visible(name, self.function_position) {
                        LexicalTemplate::None
                    } else if let Some(f) = template {
                        LexicalTemplate::Function(f)
                    } else if let Some((module, member)) = self.resolver.lookup(name)? {
                        LexicalTemplate::Imported { module, member }
                    } else {
                        LexicalTemplate::None
                    }
                };
                self.check_parametric_argument_names(
                    name,
                    target,
                    parametrics,
                    &type_actuals,
                    locals,
                )?;
                for arg in args {
                    self.check_expr_names(arg, locals)?;
                }
            }
            Expr::Struct { .. }
            | Expr::AppliedStruct { .. }
            | Expr::ParametricStruct { .. }
            | Expr::TypeAppliedStruct { .. }
            | Expr::MixedAppliedStruct { .. } => {
                locals.visited.set(locals.visited.get().saturating_add(1));
                let literal = expr.struct_literal().expect("struct constructor");
                let usage = match literal.args {
                    StructLiteralArgs::Omitted => NominalUse::Constructor,
                    _ => NominalUse::AppliedStruct,
                };
                self.check_nominal_name(literal.name, usage, locals)?;
                self.check_struct_argument_names(literal.args, locals, NominalUse::Annotation)?;
                if locals.in_const_arm {
                    self.check_record_field_names(
                        literal.name,
                        literal.fields,
                        literal.base.is_some(),
                        locals,
                    )?;
                }
                for (_, value) in literal.fields {
                    self.check_expr_names(value, locals)?;
                }
                if let Some(base) = literal.base {
                    self.check_expr_names(&base.value, locals)?;
                }
            }
            Expr::Cast { value, ty } => {
                self.check_type_names(ty, locals)?;
                self.check_expr_names(value, locals)?;
            }
            Expr::Field { value, .. } | Expr::Unary { value, .. } => {
                self.check_expr_names(value, locals)?
            }
            Expr::Index {
                value: left,
                index: right,
            }
            | Expr::Range {
                start: left,
                limit: right,
                ..
            }
            | Expr::Binary { left, right, .. } => {
                self.check_expr_names(left, locals)?;
                self.check_expr_names(right, locals)?;
            }
            Expr::StaticSlice {
                value,
                start,
                limit,
            } => {
                self.check_expr_names(value, locals)?;
                for bound in start.iter().chain(limit) {
                    self.check_expr_names(bound, locals)?;
                }
            }
            Expr::WidthSlice {
                value,
                start,
                width,
            } => {
                self.check_expr_names(value, locals)?;
                self.check_expr_names(start, locals)?;
                match width {
                    WidthSliceType::Concrete(ty) => self.check_type_names(ty, locals)?,
                    WidthSliceType::Bits { signed, bit_count } => {
                        self.check_expr_names(signed, locals)?;
                        self.check_expr_names(bit_count, locals)?;
                    }
                }
            }
            Expr::If {
                condition,
                then_value,
                else_value,
            } => {
                self.check_expr_names(condition, locals)?;
                self.check_expr_names(then_value, locals)?;
                self.check_expr_names(else_value, locals)?;
            }
            Expr::ConstIf {
                condition,
                then_value,
                else_value,
            } => {
                self.check_expr_names(condition, locals)?;
                let mut arm = locals.nested();
                arm.in_const_arm = true;
                child_initializer = self.check_initializer_names(then_value, &arm, false)?;
                child_initializer |= self.check_initializer_names(else_value, &arm, false)?;
            }
            Expr::Match { subject, arms } | Expr::ConstMatch { subject, arms } => {
                let is_const = matches!(expr, Expr::ConstMatch { .. });
                let hardware = self.has_block_only_behavior.get();
                for operand in super::match_operands(subject, arms, |name| {
                    let head = name.split_once("::").map_or(name, |(head, _)| head);
                    if let Some(kind) = self.lexical_kind(locals, head) {
                        return Ok(if head == name {
                            kind == LexicalKind::Constant
                        } else {
                            matches!(kind, LexicalKind::TypeAlias { .. })
                        });
                    }
                    // The lexical walk below resolves the qualifier. Checking
                    // which enum member it denotes requires the active arm.
                    if locals.in_const_arm && head != name {
                        return Ok(true);
                    }
                    Ok(self.callback_index(head).is_none() && self.is_constant_pattern(name)?)
                })? {
                    self.check_expr_names(operand, locals)?;
                }
                if arms.iter().any(MatchArm::has_bindings) {
                    super::source_patterns::validate_tuple_pattern_bindings(arms)?;
                }
                for arm in arms {
                    let pattern_nodes = arm.patterns.iter().flat_map(MatchPattern::nodes).count();
                    locals
                        .visited
                        .set(locals.visited.get().saturating_add(pattern_nodes));
                    let mut scope = locals.nested();
                    scope.in_const_arm |= is_const;
                    // A skipped const arm can name a child independently of
                    // whether its enclosing expression is a structural site.
                    scope.allow_children |= is_const;
                    for name in arm.binding_names() {
                        if is_const {
                            scope.bind(name, LexicalKind::Constant);
                        } else {
                            scope.bind_pattern_name(name);
                        }
                    }
                    let arm_is_child = self.check_initializer_names(&arm.value, &scope, false)?;
                    child_initializer |= is_const && arm_is_child;
                }
                if is_const {
                    // Only the caller knows whether this match occupies a
                    // structural initializer. Discard hardware references in
                    // value operands and return the direct child calls above.
                    self.has_block_only_behavior.set(hardware);
                }
            }
            Expr::SelectedOperand(value) | Expr::SelectedMatchArm(value) => {
                self.check_expr_names(value, locals)?;
            }
            Expr::UnrollFor(fold) => {
                self.check_iterable_names(&fold.iterable, locals)?;
                self.check_expr_names(&fold.seed, locals)?;
                if let Some((index, acc)) = &fold.annotation {
                    self.check_type_names(index, locals)?;
                    self.check_type_names(acc, locals)?;
                }
                self.validate_loop_binders(&fold.element, &fold.accumulator)?;
                self.check_body_names(
                    "unroll_for!",
                    &[&fold.element, &fold.accumulator],
                    &fold.body,
                    &fold.result,
                    &mut locals.nested(),
                    structural_unroll,
                )?;
            }
            Expr::UnrollMap(map) => {
                self.check_iterable_names(&map.iterable, locals)?;
                self.validate_loop_pattern(&map.element)?;
                self.check_body_names(
                    "unroll_map!",
                    &[&map.element],
                    &map.body,
                    &map.result,
                    &mut locals.nested(),
                    structural_unroll,
                )?;
            }
            Expr::Map(map) => {
                self.check_map_target(map, locals)?;
                self.check_iterable_names(&map.iterable, locals)?;
                self.check_map_body_names(map, locals)?;
            }
            Expr::NamedMap {
                target,
                iterable,
                callback,
                parametrics,
                ..
            } => {
                if !self
                    .is_builtin_map(target, |target| self.lexical_callee_hidden(target, locals))?
                {
                    return Err("this named map requires the built-in map".into());
                }
                self.check_iterable_names(iterable, locals)?;
                let target = match self.lexical_map_callee(callback, locals)? {
                    MapCallee::ValueTemplate(f) => LexicalTemplate::Function(f),
                    MapCallee::Declaration(CallbackSource::Imported { module, member }) => {
                        LexicalTemplate::Imported { module, member }
                    }
                    MapCallee::Formal(_)
                    | MapCallee::Builtin(_)
                    | MapCallee::Declaration(CallbackSource::Named(_)) => LexicalTemplate::None,
                };
                let type_actuals = self.lexical_type_actuals(parametrics, locals);
                self.check_parametric_argument_names(
                    callback,
                    target,
                    parametrics,
                    &type_actuals,
                    locals,
                )?;
            }
            Expr::For(fold) => {
                self.check_iterable_names(&fold.iterable, locals)?;
                if let ForSyntax::Counted(Some((element, carry))) = &fold.syntax {
                    self.check_type_names(element, locals)?;
                    self.check_type_names(carry, locals)?;
                }
                self.check_expr_names(&fold.seed, locals)?;
                let mut names = locals.nested();
                self.validate_loop_binders(&fold.element, &fold.accumulator)?;
                let callback = fold.callback();
                if let Some(ty) = callback.and_then(|c| c.accumulator_type.as_ref()) {
                    self.check_type_names(ty, &names)?;
                }
                names.bind_pattern(&fold.accumulator);
                if let Some(ty) = callback.and_then(|c| c.element_type.as_ref()) {
                    self.check_type_names(ty, &names)?;
                }
                names.bind_pattern(&fold.element);
                if let Some(ty) = callback.and_then(|c| c.result_type.as_ref()) {
                    self.check_type_names(ty, &names)?;
                }
                self.check_expr_names(&fold.body, &names)?;
            }
        }
        Ok(child_initializer)
    }

    /// Capture the constructor's declaration identity before specializing a
    /// type formal or introducing a shadowing name.
    pub(super) fn source_constructor<'a>(&'a self, name: &'a str) -> Option<&'a str> {
        if let Some(alias) = self.local_type_aliases.get(name) {
            alias.constructor.as_deref()
        } else if self.type_bindings().is_some_and(|b| b.declares(name)) {
            None
        } else if let Some(alias) = self.decls.type_aliases.get(name) {
            alias.ty.constructor_head()
        } else {
            Some(name)
        }
    }

    /// Consult aliases introduced in the lexical walk before its enclosing
    /// concrete scope.
    fn lexical_constructor<'a>(
        &'a self,
        name: &'a str,
        locals: &'a LexicalScope<'_>,
    ) -> Option<&'a str> {
        if let Some(kind) = locals.lookup(name).and_then(|s| s.declarations.get(name)) {
            return match kind {
                LexicalKind::TypeAlias { constructor, .. } => constructor.as_deref(),
                _ => None,
            };
        }
        self.source_constructor(name)
    }

    /// Check field coverage even before a generic body is specialized, when
    /// its record declaration is known but its member types may not be.
    fn check_let_pattern_names(
        &self,
        pattern: &BindingPattern,
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        self.validate_source_pattern(pattern)?;
        if let BindingPattern::Struct { ty, fields, rest } = pattern {
            let name = if let Some((name, args)) = ty.struct_application() {
                self.check_type_names(ty, locals)?;
                // The initializer can supply omitted arguments, but cannot
                // make an overlong prefix valid in any specialization.
                if let Some(template) = self.structs.template(name) {
                    struct_parametrics::check_arity(template, args.len())?;
                } else if let Some((module, member)) = self.resolver.lookup(name)?
                    && let Some(arity) = self.resolver.struct_template_arity(&module, &member)
                    && args.len() > arity
                {
                    return Err(format!(
                        "struct '{module}::{member}' takes at most {arity} arguments, got {}",
                        args.len()
                    ));
                }
                name
            } else if let Type::Named(name) = ty {
                self.check_annotation_names(ty, locals, NominalUse::Constructor)?;
                name
            } else {
                return Err(format!("expected a struct name, got {ty}"));
            };
            self.check_record_field_names(name, fields, *rest, locals)?;
        }
        Ok(())
    }

    /// Look up a record for a pattern or an inactive constructor without
    /// instantiating its type.
    fn check_record_field_names<T>(
        &self,
        head: &str,
        fields: &[(String, T)],
        allow_missing: bool,
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        let Some(name) = self.lexical_constructor(head, locals) else {
            // A type formal's record declaration is unknown at the source use.
            return Ok(());
        };
        if let Some(def) = self
            .structs
            .declared_records
            .get(name)
            .copied()
            .or_else(|| self.structs.template(name))
            .or_else(|| self.structs.definition(name).ok())
        {
            struct_parametrics::align_struct_fields(
                StructApplication::Named(head),
                fields,
                allow_missing,
                def.fields.iter().map(|p| p.name.as_str()),
                |_, _| {},
            )?;
            return Ok(());
        }
        if let Some((module, member)) = self.resolver.lookup(name)?
            && let Some(declared) = self.resolver.struct_field_names(&module, &member)
        {
            struct_parametrics::align_struct_fields(
                StructApplication::Named(head),
                fields,
                allow_missing,
                declared,
                |_, _| {},
            )?;
        }
        Ok(())
    }

    /// Classify bare names in a call's parametric list at its lexical position.
    fn lexical_type_actuals(&self, actuals: &[Expr], locals: &LexicalScope<'_>) -> Vec<bool> {
        actuals
            .iter()
            .map(|arg| {
                self.is_type_actual_in(arg, |name, head| {
                    self.lexical_kind(locals, head)
                        .map(|kind| name == head && matches!(kind, LexicalKind::TypeAlias { .. }))
                })
            })
            .collect()
    }

    /// Resolve parameter names even in an unselected call or named map.
    fn check_parametric_argument_names(
        &self,
        callee: &str,
        target: LexicalTemplate<'_>,
        actuals: &[Expr],
        type_actuals: &[bool],
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        let skipped_child = matches!(target, LexicalTemplate::Block(_)) && locals.in_const_arm;
        let imported = matches!(target, LexicalTemplate::Imported { .. });
        let (block, function) = match target {
            LexicalTemplate::Block(block) => (block, None),
            LexicalTemplate::Function(f) => (None, Some(f)),
            _ => (None, None),
        };
        let declared = block
            .into_iter()
            .flat_map(Block::all_parametric_bindings)
            .chain(
                function
                    .into_iter()
                    .flat_map(Function::all_parametric_bindings),
            );
        let mut formals =
            align_call_parametrics(declared.map(CallParametricRef::kind), type_actuals)
                .filter_map(|(kind, pos)| pos.map(|_| kind));
        let accepts_types = match target {
            LexicalTemplate::Imported { module, member } => self
                .resolver
                .function_has_type_parametrics(&module, &member),
            LexicalTemplate::Block(block) => block.is_some_and(|b| !b.type_params.is_empty()),
            LexicalTemplate::Function(f) => !f.type_params.is_empty(),
            LexicalTemplate::None => false,
        };
        for (actual, &is_type) in actuals.iter().zip(type_actuals) {
            let kind = formals.next();
            if !skipped_child && kind == Some(CallParametricKind::Callback) {
                self.check_callback_argument_names(actual, locals)?;
            } else if !skipped_child && is_type && !accepts_types {
                return Err(format!("'{callee}' does not accept type arguments"));
            } else if (kind == Some(CallParametricKind::Type) || skipped_child || imported)
                && is_type
                && let Expr::Name(name) = actual
            {
                self.check_type_names(&Type::Named(name.clone()), locals)?;
            } else if skipped_child
                && let Expr::Name(name) = actual.parametric_operand()
                && self.callback_index(name).is_some()
                && !locals.contains(name)
            {
                // Forwarding a visible callback is checked when the child is
                // selected.
                locals.visited.set(locals.visited.get().saturating_add(1));
            } else {
                self.check_expr_names(actual, locals)?;
            }
        }
        Ok(())
    }

    /// Keep the resolved callback: an unrelated template can share its
    /// spelling.
    fn lexical_map_callee(
        &self,
        callback: &str,
        locals: &LexicalScope<'_>,
    ) -> Result<MapCallee<'_>, String> {
        locals.visited.set(locals.visited.get().saturating_add(1));
        self.map_callee(callback, |head| self.lexical_callee_hidden(head, locals))
    }

    /// Resolve a named callable in a skipped body without binding its
    /// signature.
    fn check_callback_argument_names(
        &self,
        actual: &Expr,
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        locals.visited.set(locals.visited.get().saturating_add(1));
        self.callback_source(callback_argument_name(actual)?, |head| {
            self.lexical_callee_hidden(head, locals)
        })
        .map(|_| ())
    }

    fn check_iterable_names(
        &self,
        iterable: &ForIterable,
        locals: &LexicalScope<'_>,
    ) -> Result<(), String> {
        match iterable {
            ForIterable::Range { start, limit, .. } => {
                self.check_expr_names(start, locals)?;
                self.check_expr_names(limit, locals)
            }
            ForIterable::Array(array) => self.check_expr_names(array, locals),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        BxWarningKind, ImportOptions, check_module, check_module_with_options, parse_module,
    };
    use std::fs;
    use xlsynth::dslx::{ImportData, parse_and_typecheck};

    #[test]
    fn zero_trip_const_match_resolves_child_names_without_instantiating_hardware()
    -> Result<(), String> {
        let fold = "unroll_for! (_, carry) in u32:0..u32:0 { const match true { true => carry, false => child(carry) } }(x)";
        for body in [fold.to_owned(), format!("let result = {fold}; result")] {
            let source = format!(
                r#"block child(clk, x: u8) -> u8 {{ reg q: u8; q := x; q }}
                   block top(clk, x: u8) -> u8 {{ {body} }}"#
            );
            let checked = check_module(&parse_module(&source)?)?;
            let [warning] = checked.warnings() else {
                panic!(
                    "expected one warning for the combinational block: {:?}",
                    checked.warnings()
                );
            };
            assert_eq!(warning.kind, BxWarningKind::CombinationalBlock);
            assert_eq!(warning.declaration, "top");
        }
        Ok(())
    }

    #[test]
    fn zero_trip_const_match_marks_only_direct_structural_children() -> Result<(), String> {
        let source = r#"
            block child<N:u32>(clk, x:u8) -> u8 { reg q:u8; q := x + (N as u8); q }
            block split(clk, x:u8) -> (u8, u8) { reg q:u8; q := x; (q, x) }
            block named(clk, x:u8) -> u8 {
                unroll_for! (i, a) in u32:0..u32:0 {
                    let q = const if true {
                        const match i { 0 => child<i>(a), _ => a }
                    } else { a };
                    q
                }(x)
            }
            block destructured(clk, x:u8) -> u8 {
                unroll_for! (i, a) in u32:0..u32:0 {
                    let (q, _) = const match i { 0 => split(a), _ => (a, a) };
                    q
                }(x)
            }
            block collected(clk, x:u8) -> u8[0] {
                unroll_map! i in u32:0..u32:0 {
                    const match i { 0 => const if true { child<i>(x) } else { x }, _ => x }
                }
            }
            block arithmetic(clk, x:u8) -> u8 {
                unroll_for! (i, a) in u32:0..u32:0 {
                    let q = const match i { 0 => child<i>(a) + a, _ => a };
                    q
                }(x)
            }
            block bypass(clk, x:u8) -> u8 {
                unroll_for! (i, a) in u32:0..u32:1 {
                    let q = const match i { 0 => a, _ => child<i>(a) };
                    q
                }(x)
            }
            fn identity(x:u8) -> u8 { x }
            block callback<split:fn(u8)->u8>(clk, x:u8) -> u8 {
                unroll_for! (i, a) in u32:0..u32:0 {
                    let q = const match i { 0 => split(a), _ => a };
                    q
                }(x)
            }
            pub block caller(clk, x:u8) -> u8 { let result = callback<identity>(x); result }
        "#;
        let checked = check_module(&parse_module(source)?)?;
        let warned: Vec<_> = checked
            .warnings()
            .iter()
            .map(|warning| (warning.kind, warning.declaration.as_str()))
            .collect();
        assert_eq!(
            warned,
            [
                (BxWarningKind::CombinationalBlock, "arithmetic"),
                (BxWarningKind::CombinationalBlock, "bypass"),
                (BxWarningKind::CombinationalBlock, "callback"),
            ]
        );
        Ok(())
    }

    #[test]
    fn zero_trip_const_match_children_follow_the_nested_unroll_site() -> Result<(), String> {
        let fold = "unroll_for! (_, b) in u32:0..u32:1 { let y = const match true { _ => child(b) }; y }(a)";
        let map = "unroll_map! _ in u32:0..u32:1 { const match true { _ => child(a) } }";
        for (body, warns) in [
            (format!("let t = a + {fold}; t"), true),
            (format!("let t = {fold}; t"), false),
            (fold.to_owned(), false),
            (
                format!("let t = const if true {{ {fold} }} else {{ a }}; t"),
                true,
            ),
            (format!("let t = {map}[u32:0]; t"), true),
            (format!("let t = {map}; t[u32:0]"), false),
        ] {
            let source = format!(
                r#"block child(clk, x:u8) -> u8 {{ reg q:u8; q := x; q }}
                   block top(clk, x:u8) -> u8 {{
                       unroll_for! (_, a) in u32:0..u32:0 {{ {body} }}(x)
                   }}"#
            );
            let checked = check_module(&parse_module(&source)?)?;
            let warnings: Vec<_> = checked
                .warnings()
                .iter()
                .map(|warning| (warning.kind, warning.declaration.as_str()))
                .collect();
            let expected = (BxWarningKind::CombinationalBlock, "top");
            assert_eq!(warnings, warns.then_some(expected).as_slice(), "{body}");
        }
        Ok(())
    }

    #[test]
    fn inactive_const_if_checks_declared_struct_fields() {
        let decls = "struct Header { a:u8, b:u8 } struct Packet<N:u32> { a:uN[N], b:u8 } type BytePacket = Packet<8>;";
        for (body, valid) in [
            ("Header { a:u8:3 }", false),
            ("Packet<8> { a:u8:3 }", false),
            ("Packet<8> { a:u8:3, b:u8:4, c:u8:5 }", false),
            ("BytePacket { a:u8:3, a:u8:4, b:u8:5 }", false),
            ("type Local = BytePacket; Local { a:u8:3 }", false),
            ("type Local = Packet<8>; Local { c:u8:3, ..true }", false),
            ("type Local = Packet<8>; Local { a:true, ..true }", true),
            ("Packet<8> { a:(), b:(true,false) }", true),
        ] {
            let source =
                format!("{decls}\nfn f() -> u8 {{ const if true {{ u8:7 }} else {{ {body} }} }}");
            let native =
                parse_and_typecheck(&source, "fields.x", "fields", &mut ImportData::default());
            let bx = parse_module(&source).and_then(|module| check_module(&module));
            assert_eq!(native.is_ok(), valid, "{source}: {:?}", native.err());
            assert_eq!(bx.is_ok(), valid, "{source}: {:?}", bx.err());
        }
    }

    #[test]
    fn inactive_const_if_keeps_type_formal_constructor_fields_deferred() -> Result<(), String> {
        let source = r#"
            struct Packet { a:u8, b:u8 }
            fn choose<T:type>(x:T) -> u8 {
                type Alias = T;
                const if true { u8:7 } else { Alias { a:u8:1, a:u8:3 }.a }
            }
            fn run() -> u8 { choose(Packet { a:u8:0, b:u8:0 }) }
        "#;
        let dslx = format!("#![feature(generics)]\n{source}");
        parse_and_typecheck(&dslx, "fields.x", "fields", &mut ImportData::default())
            .map_err(|e| e.to_string())?;
        check_module(&parse_module(source)?)?;
        Ok(())
    }

    #[test]
    fn inactive_const_if_checks_imported_struct_fields() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("packets.x"),
            "pub struct Packet<N:u32> { a:uN[N], b:u8 } pub type BytePacket = Packet<8>;",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        for (ty, fields, valid) in [
            ("packets::Packet<8>", "a:u8:0", false),
            ("packets::BytePacket", "c:u8:0, ..true", false),
            ("packets::BytePacket", "b:true, ..true", true),
        ] {
            let source = format!(
                "use packets; fn f() -> u8 {{ const if true {{ u8:7 }} else {{ {ty} {{ {fields} }} }} }}"
            );
            let bx = parse_module(&source)
                .and_then(|module| check_module_with_options(&module, &options));
            assert_eq!(bx.is_ok(), valid, "{source}: {:?}", bx.err());
        }
        Ok(())
    }

    #[test]
    fn unelaborated_function_scopes_resolve_local_declarations_in_order() {
        for (body, valid) in [
            (
                "type W = u8; const K = W:3; match c { K => c, _ => W:0 }",
                true,
            ),
            ("type M = Mode; match M::A { M::A => c, _ => c }", true),
            ("type W = Bits; type A = W; let y = A { x: c }; c", false),
            ("type A = Mode; let y = A { x: c }; c", false),
            ("type A = uN[c]; let y = A { x: c }; c", false),
            ("type A = S; type B = A; type A = u8; B { x: c }.x", true),
            ("type A = Mode; let y = A::Missing; c", true),
            ("type A = Mode; let y = A::A::Missing; c", false),
            ("const V = c; type W = uN[c]; c", true),
            ("type W = u8; W", false),
            ("type W = u8; const K = missing; c", false),
            ("let y = { type W = u8; W:0 }; let z: W = c; c", false),
        ] {
            for function in [
                format!("fn f<N:u32>(c:u8) -> u8 {{ {body} }}"),
                format!(
                    "fn f(x:u8) -> u8 {{ unroll_for! (_, c) in u32:0..u32:0 {{ {body} }}(x) }}"
                ),
            ] {
                let source = format!(
                    "enum Mode:u1 {{ A=0, B=1 }}\ntype Bits = u8;\nstruct S {{ x:u8 }}\n{function}"
                );
                let native =
                    parse_and_typecheck(&source, "scope.x", "scope", &mut ImportData::default());
                assert_eq!(native.is_ok(), valid, "{source}: {:?}", native.err());
                let bx = parse_module(&source).and_then(|m| check_module(&m));
                assert_eq!(bx.is_ok(), valid, "{source}: {:?}", bx.err());
            }
        }
    }

    #[test]
    fn unused_value_templates_resolve_lexical_names_in_declaration_order() {
        let declarations = "const BASE = u32:4; fn value<N:u32>(x:u32)->u32 { x + N }";
        for (function, valid) in [
            (
                "fn f<N:u32={BASE}, M:u32={N+BASE}>(x:uN[M])->u32 { value<{M+N}>(x as u32) }",
                true,
            ),
            ("fn f<N:u32>(x:uN[N])->u32 { value<N>() }", true),
            ("fn f<N:u32={N}>(x:u32)->u32 { x + N }", true),
            ("fn f<N:u32={M}, M:u32>(x:u32)->u32 { x }", false),
            ("fn f<N:u32>(x:uN[M])->u32 { x as u32 }", false),
            ("fn f<N:u32>(x:u32)->u32 { value<{M+N}>(x) }", false),
            (
                "fn f<N:u32>(x:u32)->u32 { later(x) } fn later(x:u32)->u32 { x }",
                false,
            ),
        ] {
            let source = format!("{declarations}\n{function}");
            let bx = parse_module(&source).and_then(|module| check_module(&module));
            let dslx = parse_and_typecheck(&source, "scope.x", "scope", &mut ImportData::default());
            assert_eq!(dslx.is_ok(), valid, "{source}: {:?}", dslx.err());
            assert_eq!(bx.is_ok(), valid, "{source}: {:?}", bx.err());
        }
    }

    #[test]
    fn template_name_enters_scope_after_its_signature() {
        for (source, valid) in [
            ("fn f<N:u32={f<3>()}>()->u32 { N }", false),
            ("fn f<N:u32>(x:uN[f<3>(u32:0)])->u32 { N }", false),
            ("fn f<N:u32>(x:u32)->u32 { f<N>(x) }", true),
        ] {
            let bx = parse_module(source).and_then(|module| check_module(&module));
            let dslx = parse_and_typecheck(source, "scope.x", "scope", &mut ImportData::default());
            assert_eq!(dslx.is_ok(), valid, "{source}: {:?}", dslx.err());
            assert_eq!(bx.is_ok(), valid, "{source}: {:?}", bx.err());
        }
    }

    #[test]
    fn empty_loops_resolve_names_in_parametric_arguments_and_dimensions() {
        let declarations = "fn value<N:u32>(x:u32)->u32 { x + N }";
        for (expression, valid) in [
            ("value<{i+u32:1}>(a)", true),
            ("value<{missing+u32:1}>(a)", false),
            ("a as uN[i+u32:1]", true),
            ("a as uN[missing+u32:1]", false),
        ] {
            let source = format!(
                "{declarations}\nfn f<N:u32>(x:u32)->u32 {{ unroll_for! (i,a) in u32:0..N {{ let _ = {expression}; a }}(x) }}\nfn sample(x:u32)->u32 {{ f<0>(x) }}"
            );
            let bx = parse_module(&source).and_then(|module| check_module(&module));
            let dslx = parse_and_typecheck(&source, "scope.x", "scope", &mut ImportData::default());
            assert_eq!(dslx.is_ok(), valid, "{source}: {:?}", dslx.err());
            assert_eq!(bx.is_ok(), valid, "{source}: {:?}", bx.err());
        }
    }

    #[test]
    fn a_loop_local_value_shadows_a_struct_name_even_in_an_empty_range() {
        for count in [0, 2] {
            let fold = format!(
                "unroll_for! (_, a) in u8:0..u8:{count} {{ let Item = a; let v = Item {{ data: a }}; a }}(x)"
            );
            let decl = "struct Item { data: u8 }";
            let bx = format!("{decl} block f(clk, x: u8) -> u8 {{ {fold} }}");
            let native = format!("{decl} fn f(x: u8) -> u8 {{ {fold} }}");
            assert!(check_module(&parse_module(&bx).unwrap()).is_err(), "{bx}");
            assert!(
                parse_and_typecheck(&native, "scope.x", "scope", &mut ImportData::default())
                    .is_err(),
                "{native}"
            );
        }
    }

    #[test]
    fn empty_loops_resolve_imported_names_without_checking_calls()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("helper.x"),
            r#"
pub fn inc(x: u8) -> u8 { x + u8:1 }
fn hidden(x: u8) -> u8 { x }
pub fn sink() {}
pub const VALUE = u8:0;
"#,
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        for (call, accepted) in [
            ("helper::inc()", true),
            ("helper::sink(x)", true),
            ("helper::VALUE(x)", true),
            ("helper::hidden(x)", false),
            ("helper::missing(x)", false),
            ("_(x)", false),
        ] {
            let fold = format!("unroll_for! (_, a) in u8:0..u8:0 {{ let _ = {call}; a }}(x)");
            let bx = format!("use helper; block f(clk, x: u8) -> u8 {{ {fold} }}");
            let native = format!("import helper; fn f(x: u8) -> u8 {{ {fold} }}");
            let data = &mut ImportData::new(None, &[dir.path()]);
            assert_eq!(
                parse_and_typecheck(&native, "probe.x", "probe", data).is_ok(),
                accepted,
                "{native}"
            );
            assert_eq!(
                check_module_with_options(&parse_module(&bx)?, &options).is_ok(),
                accepted,
                "{bx}"
            );
        }
        Ok(())
    }

    #[test]
    fn skipped_native_specializations_check_names_without_evaluating_actuals()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        fs::write(
            dir.path().join("math.x"),
            "pub fn resize<W:u32, N:u32>(x:uN[W])->uN[N] { x as uN[N] }",
        )?;
        let options = ImportOptions {
            additional_search_paths: vec![dir.path()],
            ..Default::default()
        };
        for (expr, valid) in [
            ("math::resize<x, W>()", true),
            ("({ let resize = x; resize<u32:8>(x) })", true),
            ("({ let resize = x; resize<u32:8,u32:8>(x) })", true),
            ("map([x], resize<x, W>)", true),
            ("math::resize<missing, W>(x)", false),
            ("map([x], resize<x, missing>)", false),
            ("math::missing<W>(x)", false),
            ("map([x], math::missing<W>)", false),
        ] {
            for body in [
                format!("pub fn cold<W:u32>(x:u8)->u8 {{ let _ = {expr}; x }}"),
                format!(
                    "const W=u32:8; pub fn cold(x:u8)->u8 {{ unroll_for! (_,a) in u8:0..u8:0 {{ let _ = {expr}; a }}(x) }}"
                ),
            ] {
                let source = format!("use math; use math::resize; {body}");
                fs::write(dir.path().join("wrapper.bx"), &source)?;
                for root in [source.as_str(), "use wrapper;"] {
                    let result = crate::check_source_with_options(root, &options);
                    assert_eq!(
                        result.is_ok(),
                        valid,
                        "{root} / {source}: {:?}",
                        result.err()
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn nested_loops_share_one_expansion_budget() {
        let source = r#"block f(clk, x: u8) -> u8 {
            unroll_for! (_, acc) in u32:0..u32:2 {
                unroll_for! (_, a) in u32:0..u32:1048576 { a }(acc)
            }(x)
        }"#;
        let err = check_module(&parse_module(source).unwrap()).unwrap_err();
        assert_eq!(
            err,
            "block 'f': result: unroll_for! iteration 0: unroll_for! exceeds the block expansion limit of 1048576"
        );
    }
}
