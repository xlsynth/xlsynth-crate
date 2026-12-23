// SPDX-License-Identifier: Apache-2.0

//! Check a counted fold once with runtime bindings for the element and carry.

use super::struct_parametrics::BoundStructArgument;
use super::{BodyChecker, CheckedBinding, CheckedStmtKind, K, Param, Type, TypedExpr, compatible};
use crate::ast::{BindingPattern, Expr, ForIterable, ForLoop, SourceNode};
use crate::infer_literal::{BindingWidths, Member, binding_widths, minimum_type};
use crate::typed::{TypedFor, TypedIterable};
use std::collections::BTreeSet;

/// Static iteration shape and the value from which the loop reads its elements.
pub(super) struct Iteration {
    pub(super) ty: Type,
    pub(super) widths: Option<BindingWidths>,
    pub(super) iterable: TypedIterable,
    pub(super) count: usize,
    pub(super) operands: Vec<TypedExpr>,
}

impl From<super::unroll::StaticRange> for Iteration {
    fn from(range: super::unroll::StaticRange) -> Self {
        Self {
            ty: range.ty,
            widths: range.widths,
            iterable: TypedIterable::Range { start: range.first },
            count: range.count,
            operands: range.operands,
        }
    }
}

/// Carry type evidence from an expected type, a struct update's partial
/// bindings, or a seed already elaborated while unifying sibling expressions.
pub(super) enum CarryContext<'a> {
    Expected(Option<&'a Type>),
    Prepared(TypedExpr),
    StructPrefix {
        name: &'a str,
        args: &'a [BoundStructArgument],
    },
}

impl BodyChecker<'_, '_> {
    /// Elaborate the carry once, applying the loop annotation before any
    /// partial struct bindings supplied by its enclosing update.
    pub(super) fn loop_seed(
        &mut self,
        seed: &Expr,
        annotation: Option<&Type>,
        context: CarryContext,
        check: impl FnOnce(&mut Self, Option<&Type>) -> Result<TypedExpr, String>,
    ) -> Result<TypedExpr, String> {
        let expected = match context {
            CarryContext::Expected(ty) => ty,
            _ => None,
        };
        let seed = match context {
            CarryContext::Prepared(seed) => seed,
            CarryContext::StructPrefix { name, args } if annotation.is_none() => {
                self.struct_value_with_prefix(seed, name, args, /* structural= */ false)?
            }
            _ => check(self, annotation.or(expected))?,
        };
        if let Some(expected) = expected
            && !compatible(&seed.ty, expected)
        {
            return Err(format!("expected {expected}, got {}", seed.ty));
        }
        Ok(seed)
    }

    /// Resolve the iterable and seed outside the binder scope. The body must
    /// produce the carry type even when the loop will execute zero times.
    pub(super) fn counted_for(
        &mut self,
        fold: &ForLoop,
        context: CarryContext,
    ) -> Result<TypedExpr, String> {
        self.validate_loop_binders(&fold.element, &fold.accumulator)?;
        let callback = fold.callback();
        let (element_annotation, carry_annotation) = fold.syntax.parameter_types();
        // An independent annotation can size a literal iterable. A dimension
        // referencing the first lambda parameter needs the actual carry type.
        let dependent_carry = match (&fold.accumulator, element_annotation) {
            (BindingPattern::Name(name), Some(ty))
                if callback.is_some()
                    && SourceNode::Annotation(ty)
                        .free_lookup_names()
                        .any(|n| n == name) =>
            {
                Some(name)
            }
            _ => None,
        };
        let carry_ty = carry_annotation
            .map(|ty| self.source_type(ty))
            .transpose()?;
        let given_carry = carry_ty.as_ref().or(match &context {
            CarryContext::Expected(ty) => *ty,
            CarryContext::Prepared(seed) => Some(&seed.ty),
            CarryContext::StructPrefix { .. } => None,
        });
        let prefix = match &context {
            CarryContext::StructPrefix { name, args } if callback.is_some() => Some((*name, *args)),
            _ => None,
        };
        let mut inferred_carry = if dependent_carry.is_some() && given_carry.is_none() {
            self.fold_carry_type(fold, &fold.seed, None, prefix)?
        } else {
            None
        };
        let element_ty = match (
            element_annotation,
            dependent_carry,
            given_carry.or(inferred_carry.as_ref()),
        ) {
            (Some(ty), Some(name), Some(carry)) => {
                // Only the parameter's type is known. Its value changes with
                // each iteration.
                let mut saved = Vec::new();
                let value = TypedExpr {
                    ty: carry.clone(),
                    kind: K::Name(format!("$for_carry_{}", self.next_counted_loop)),
                };
                self.bind_scoped_value(name, value, None, &mut saved);
                let ty = self.source_type(ty);
                self.leave_scope(saved);
                Some(ty?)
            }
            (Some(ty), None, _) => Some(self.source_type(ty)?),
            _ => None,
        };
        let deferred_element = element_annotation.filter(|_| element_ty.is_none());
        let iteration = self.counted_iteration(&fold.iterable, element_ty.as_ref())?;
        // The update can bind a prefix and the callback can bind the rest. If
        // this leaves the carry open, loop_seed still checks the seed with the
        // update's prefix.
        if prefix.is_some() && given_carry.is_none() && inferred_carry.is_none() {
            inferred_carry = self.fold_carry_type(fold, &fold.seed, Some(&iteration.ty), prefix)?;
        }
        let seed = self.loop_seed(
            &fold.seed,
            carry_ty.as_ref().or(inferred_carry.as_ref()),
            context,
            |checker, carry_hint| {
                if callback.is_none() && carry_hint.is_none() && minimum_type(&fold.seed)?.is_some() {
                    return Err("for needs a typed seed or accumulator for an implicit literal result".into());
                }
                checker.with_prepared_value(&fold.seed, |checker, seed| {
                    let inferred = if callback.is_some() && carry_hint.is_none()
                        && (!checker.has_concrete_element_type(seed)?
                            || checker.contains_inferred_aggregate(seed))
                    {
                        checker.fold_carry_type(fold, seed, Some(&iteration.ty), None)?
                    } else {
                        None
                    };
                    let carry_hint = carry_hint.or(inferred.as_ref());
                    if let Some(callback) = callback && carry_hint.is_none() && minimum_type(seed)?.is_some() {
                        let name = if callback.reverse { "rfold" } else { "fold" };
                        return Err(format!("{name} needs a typed seed or accumulator for an implicit literal result"));
                    }
                    checker.elaborate_result(seed, carry_hint, false)
                })
            },
        )?;
        let id = self.next_counted_loop;
        self.next_counted_loop += 1;
        let element = Param {
            location: Default::default(),
            name: format!("$for_element_{id}"),
            ty: iteration.ty,
        };
        let accumulator = Param {
            location: Default::default(),
            name: format!("$for_carry_{id}"),
            ty: seed.ty.clone(),
        };
        let body = self.with_effect_scope(|checker| {
            checker.counted_body(
                fold,
                &element,
                iteration.widths,
                &accumulator,
                deferred_element,
            )
        })?;
        let value = self.generated_expr(TypedExpr {
            ty: seed.ty.clone(),
            kind: K::For(Box::new(TypedFor::new(
                element,
                accumulator,
                iteration.iterable,
                iteration.count,
                callback.is_some_and(|c| c.reverse),
                seed,
                body,
            ))),
        })?;
        Ok(super::scope::sequence(iteration.operands, value))
    }

    /// Check an iterable once, including when a scoped seed has already made
    /// it available to inference through a private lexical alias.
    pub(super) fn counted_iteration(
        &mut self,
        iterable: &ForIterable,
        hint: Option<&Type>,
    ) -> Result<Iteration, String> {
        match iterable {
            ForIterable::Range {
                start,
                limit,
                inclusive,
            } => self.counted_range(start, limit, *inclusive, hint),
            ForIterable::Array(Expr::Name(name))
                if let Some(iteration) = self.prepared_loop_iterables.remove(name) =>
            {
                Ok(iteration)
            }
            ForIterable::Array(value) => self.array_iteration(value, hint, "for"),
        }
    }

    /// Only a let may unpack a struct; loop binders accept names and tuples.
    pub(super) fn validate_loop_pattern(&self, pattern: &BindingPattern) -> Result<(), String> {
        if matches!(pattern, BindingPattern::Struct { .. }) {
            return Err("struct pattern requires a top-level let binding".into());
        }
        self.validate_source_pattern(pattern)
    }

    /// Validate both patterns, including names repeated across the two binders.
    pub(super) fn validate_loop_binders(
        &self,
        element: &BindingPattern,
        accumulator: &BindingPattern,
    ) -> Result<(), String> {
        let mut names = BTreeSet::new();
        let mut duplicate = None;
        for pattern in [element, accumulator] {
            self.validate_loop_pattern(pattern)?;
            pattern.visit_names(&mut |name| {
                if !names.insert(name.to_owned()) {
                    duplicate = Some(name.to_owned());
                }
            });
        }
        if let Some(name) = duplicate {
            return Err(format!("duplicate loop binding '{name}'"));
        }
        Ok(())
    }

    /// Keep the full-width starting value. Only the number of iterations has
    /// to fit XLS IR's nonnegative int64 trip_count.
    fn counted_range(
        &mut self,
        start: &Expr,
        limit: &Expr,
        inclusive: bool,
        hint: Option<&Type>,
    ) -> Result<Iteration, String> {
        self.with_scoped_results(&[start, limit], |checker, bounds| {
            let range = checker.static_range(
                bounds[0],
                bounds[1],
                hint,
                inclusive,
                "for",
                super::ConstantUse::Bx,
            )?;
            if i64::try_from(range.count).is_err() {
                return Err("for range trip count exceeds XLS IR limits".into());
            }
            Ok(range.into())
        })
    }

    /// Use the binder's element annotation as context for array constructors.
    /// A signal, function call, or projection supplies its own array length.
    pub(super) fn array_iteration(
        &mut self,
        expr: &Expr,
        hint: Option<&Type>,
        keyword: &str,
    ) -> Result<Iteration, String> {
        self.with_prepared_value(expr, |checker, expr| {
            let length = checker
                .iterable_length(expr, &[])
                .map_err(|e| format!("{keyword} {e}"))?;
            let array_hint = hint
                .zip(length)
                .map(|(ty, size)| Type::array(ty.clone(), size));
            let value = checker.elaborate_result(expr, array_hint.as_ref(), false)?;
            let Type::Array { element, size } = &value.ty else {
                return Err(format!(
                    "{keyword} iterable must be an array or range, got {}",
                    value.ty
                ));
            };
            if let Some(hint) = hint
                && !compatible(hint, element)
            {
                return Err(format!("{keyword} element expects {hint}, got {element}"));
            }
            let widths = if hint.is_none() {
                binding_widths(expr, &value.ty, &checker.inferred_bindings)?
                    .and_then(BindingWidths::array_element)
            } else {
                None
            };
            Ok(Iteration {
                ty: element.as_ref().clone(),
                widths,
                count: *size,
                operands: Vec::new(),
                iterable: TypedIterable::Array(value),
            })
        })
    }

    /// Recover the length of the selected array without evaluating its source
    /// or indices. Its complete contextual type can then flow through ordinary
    /// literal, projection, and loop seed checking.
    fn iterable_length(&self, expr: &Expr, path: &[Member]) -> Result<Option<usize>, String> {
        match expr {
            Expr::Array(items) if path.is_empty() && items.is_empty() => {
                Err("cannot infer the element type of an empty array literal".into())
            }
            Expr::Array(items) if path.is_empty() => Ok(Some(items.len())),
            Expr::UnrollMap(_) if path.is_empty() => Ok(self.prepared_map_count(expr)),
            Expr::Array(items) if let [Member::ArrayElement, rest @ ..] = path => {
                items.iter().try_fold(None, |size, item| {
                    Ok(size.or(self.iterable_length(item, rest)?))
                })
            }
            Expr::Tuple(fields)
                if let [Member::TupleField(i), rest @ ..] = path
                    && let Some(field) = fields.get(*i) =>
            {
                self.iterable_length(field, rest)
            }
            Expr::Field { value, name } if let Ok(i) = name.parse() => {
                let mut source_path = vec![Member::TupleField(i)];
                source_path.extend_from_slice(path);
                self.iterable_length(value, &source_path)
            }
            Expr::Index { value, .. } => {
                let mut source_path = vec![Member::ArrayElement];
                source_path.extend_from_slice(path);
                self.iterable_length(value, &source_path)
            }
            Expr::For(fold) if fold.takes_type_from_seed() => {
                self.iterable_length(&fold.seed, path)
            }
            Expr::UnrollFor(fold) if fold.annotation.is_none() => {
                self.iterable_length(&fold.seed, path)
            }
            Expr::If {
                then_value,
                else_value,
                ..
            } => Ok(self
                .iterable_length(then_value, path)?
                .or(self.iterable_length(else_value, path)?)),
            Expr::Match { arms, .. } => arms.iter().try_fold(None, |length, arm| {
                Ok(length.or(self.iterable_length(&arm.value, path)?))
            }),
            _ => {
                let ty = self.reference_type(expr).and_then(|(_, ty)| {
                    path.iter().try_fold(ty, |ty, member| match (ty, member) {
                        (Type::Tuple(fields), Member::TupleField(i)) => fields.get(*i),
                        (Type::Array { element, .. }, Member::ArrayElement) => {
                            Some(element.as_ref())
                        }
                        _ => None,
                    })
                });
                Ok(match ty {
                    Some(Type::Array { size, .. }) => Some(*size),
                    _ => None,
                })
            }
        }
    }

    /// Isolate body-local lets from the containing graph. Stable internal names
    /// let lowering capture outer values even when source binders shadow them.
    fn counted_body(
        &mut self,
        fold: &ForLoop,
        element: &Param,
        element_widths: Option<BindingWidths>,
        accumulator: &Param,
        dependent_element: Option<&Type>,
    ) -> Result<(Vec<CheckedBinding>, TypedExpr), String> {
        let start = self.statements.len();
        let outer_counted_body = std::mem::replace(&mut self.in_counted_body, true);
        let mut saved = Vec::new();
        let name = |param: &Param| TypedExpr {
            ty: param.ty.clone(),
            kind: K::Name(param.name.clone()),
        };
        let output = (|| {
            if let Some(ty) = dependent_element {
                self.bind_pattern(&fold.accumulator, name(accumulator), None, &mut saved)?;
                let declared = self.source_type(ty)?;
                if !compatible(&declared, &element.ty) {
                    return Err(format!(
                        "fold callback element expects {declared}, got {}",
                        element.ty
                    ));
                }
            }
            self.bind_pattern(&fold.element, name(element), element_widths, &mut saved)?;
            if dependent_element.is_none() {
                self.bind_pattern(&fold.accumulator, name(accumulator), None, &mut saved)?;
            }
            if let Some(ty) = fold.callback().and_then(|c| c.result_type.as_ref()) {
                let result = self.source_type(ty)?;
                if !compatible(&result, &accumulator.ty) {
                    return Err(format!(
                        "fold callback result {result} must match accumulator {}",
                        accumulator.ty
                    ));
                }
            }
            self.scoped_result(&fold.body, Some(&accumulator.ty), false)
        })();
        self.leave_scope(saved);
        self.in_counted_body = outer_counted_body;
        let bindings = self.take_pure_bindings(start);
        Ok((bindings, output?))
    }

    /// Move the lets belonging to one generated function out of the caller.
    pub(super) fn take_pure_bindings(&mut self, start: usize) -> Vec<CheckedBinding> {
        self.statements
            .drain(start..)
            .map(|stmt| {
                let CheckedStmtKind::Let { name, value } = stmt.kind else {
                    unreachable!("pure bodies only emit lexical let bindings")
                };
                self.constants.remove(&name);
                self.constexpr_names.remove(&name);
                CheckedBinding {
                    origin: stmt.origin,
                    name,
                    value,
                }
            })
            .collect()
    }
}
