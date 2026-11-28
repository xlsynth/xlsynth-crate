// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use super::super::{
    BUILTIN_PREFIX, BodyChecker, BodyKind, is_call_builtin, value_parametrics::dimension_type,
};
use super::{BindingInference, Refinements, Term, rewrite};
use crate::ast::{Expr, MatchArm, MatchPattern, ScopedSourceNodes, SourceNode, Type};
use crate::infer_literal::minimum_type;
use crate::typed::{ConstantUse, TypedExpr, TypedExprKind};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;

/// A constexpr scalar with a fixed type or an integer awaiting evidence from
/// its uses. A hexadecimal literal can have a different sign at each width.
#[derive(Clone)]
pub(super) enum ScalarConstant {
    Known(TypedExpr),
    Integer { text: String, site: *const Expr },
}

impl BindingInference<'_, '_> {
    /// Record the type used to interpret a lexical integer in this constexpr
    /// probe. The end-of-body solver can request a retry with later evidence.
    pub(super) fn probe_type(&mut self, site: *const Expr, term: Term) -> Option<Type> {
        let root = self.root(term);
        let ty = self.nodes[root.0]
            .anchor
            .map(|i| &self.anchors[i].1)
            .or_else(|| self.prior_probe_types.get(&site))
            .cloned();
        self.probe_inputs
            .entry(site)
            .or_insert_with(|| (term, ty.clone()));
        ty
    }

    /// Permit calls the ordinary checker can resolve without registering a
    /// DSLX import or instantiating a BX template. It still performs normal
    /// declaration-order and builtin resolution during evaluation.
    fn can_probe_call(&self, name: &str) -> bool {
        if let Some(builtin) = name.strip_prefix(BUILTIN_PREFIX) {
            return is_call_builtin(builtin);
        }
        let head = name.split_once("::").map_or(name, |(head, _)| head);
        if self.names.contains_key(head)
            || self.aliases.contains_key(head)
            || self.callbacks.contains_key(head)
            || self.types.is_some_and(|types| types.declares(head))
        {
            return false;
        }
        if !self.decls.visible(name, self.function_position) {
            return is_call_builtin(name);
        }
        if self.decls.function_templates.contains_key(name)
            || self.decls.value_template_callbacks.contains_key(name)
            || !matches!(self.resolver.lookup(name), Ok(None))
        {
            return false;
        }
        match self.decls.functions.get(name) {
            Some(function) => function.local && self.constant_functions.is_some(),
            None => is_call_builtin(name),
        }
    }

    /// Evaluate constexpr operands with the ordinary checker and
    /// already-checked native functions. Probes do not register callees or
    /// instantiate types.
    pub(super) fn with_scalar_checker<'e, T>(
        &mut self,
        expressions: impl IntoIterator<Item = &'e Expr>,
        check: impl FnOnce(&mut BodyChecker<'_, '_>) -> Result<T, String>,
    ) -> Option<T> {
        let mut names = BTreeMap::new();
        let mut nodes = ScopedSourceNodes::default();
        nodes.extend(expressions.into_iter().map(SourceNode::Expression));
        while let Some(node) = nodes.next() {
            match node {
                SourceNode::Expression(Expr::Name(name)) => {
                    if nodes.is_local(name) {
                        // The ordinary checker obtains this value from the
                        // nested lexical scope.
                        continue;
                    }
                    if self.aliases.contains_key(name) {
                        return None;
                    }
                    if let Some(local) = self.names.get(name) {
                        local.constant.as_ref()?;
                        names.insert(name, local.ty);
                    } else if !self.decls.constants.contains_key(name.as_str()) {
                        let (head, _) = name.split_once("::")?;
                        if self.names.contains_key(head)
                            || self.aliases.contains_key(head)
                            || !self.structs.enums.contains_key(head)
                        {
                            return None;
                        }
                    }
                }
                SourceNode::Expression(Expr::Call { name, .. })
                    if !nodes.is_local(name) && self.can_probe_call(name) =>
                {
                    // The existing callable has been admitted above.
                }
                SourceNode::Expression(Expr::TypeBuiltin { name, .. }) if name != "to_bits" => {
                    // The parser resolved this typed builtin's lexical name.
                    // The separate ToBits method can request an imported derive
                    // check.
                }
                SourceNode::Annotation(Type::Named(name)) if nodes.is_local(name) => {
                    // Nested aliases are checked against the declarations in
                    // this same scope.
                }
                SourceNode::Expression(
                    Expr::Bool(_)
                    | Expr::Tuple(_)
                    | Expr::Array(_)
                    | Expr::Field { .. }
                    | Expr::Index { .. }
                    | Expr::If { .. }
                    | Expr::ConstIf { .. }
                    | Expr::Match { .. }
                    | Expr::ConstMatch { .. }
                    | Expr::Scope { .. }
                    | Expr::Literal { .. }
                    | Expr::Cast { .. }
                    | Expr::Unary { .. }
                    | Expr::Binary { .. },
                )
                | SourceNode::Annotation(
                    Type::Bool | Type::Bits { .. } | Type::Tuple(_) | Type::Array { .. },
                ) => {
                    // These expressions and concrete annotations require no
                    // specialization.
                }
                _ => return None,
            }
        }
        // Record every open input before returning. Later constraints for any
        // of them can make this same selector evaluable on the next pass.
        let mut integer_types = BTreeMap::new();
        for (name, term) in &names {
            if let ScalarConstant::Integer { site, .. } = self.names[*name].constant.as_deref()? {
                integer_types.insert(*name, self.probe_type(*site, *term));
            }
        }
        let mut checker =
            BodyChecker::new(self.decls, self.resolver, self.structs, BodyKind::Function);
        checker.function_position = self.function_position;
        checker.block_position = self.block_position;
        for name in names.keys().copied() {
            let value = match self.names[name].constant.as_deref()? {
                ScalarConstant::Known(value) => value.clone(),
                ScalarConstant::Integer { text, .. } => {
                    let ty = integer_types[name].as_ref()?;
                    let (ty, kind) = checker.bit_literal(None, text, Some(ty)).ok()?;
                    TypedExpr { ty, kind }
                }
            };
            checker.names.insert(name.clone());
            checker.values.insert(name.clone(), value.ty.clone());
            checker.constexpr_names.insert(name.clone());
            checker.constant_pattern_names.insert(name.clone());
            checker.function_values.insert(name.clone(), value);
        }
        checker.constant_functions = self.constant_functions.take();
        checker.constant_budgets = std::mem::take(&mut self.constant_budgets);
        let result = check(&mut checker);
        self.constant_functions = checker.constant_functions;
        self.constant_budgets = checker.constant_budgets;
        result.ok()
    }

    /// Inspect only the active operand of an already decidable compile-time
    /// conditional. A discarded operand may contain a generic or imported
    /// callee.
    fn selected_const_if<'e>(&mut self, mut expr: &'e Expr) -> Option<&'e Expr> {
        while let Expr::ConstIf {
            condition,
            then_value,
            else_value,
        } = expr
        {
            expr = if self.condition_value(condition)? {
                then_value
            } else {
                else_value
            };
        }
        Some(expr)
    }

    /// Keep a scalar binding for subsequent compile-time decisions only when
    /// its value is established independently of later width inference.
    pub(super) fn scalar_initializer(
        &mut self,
        expr: &Expr,
        annotation: Option<&Type>,
    ) -> Option<ScalarConstant> {
        let expr = self.selected_const_if(expr)?;
        if annotation.is_none() {
            match expr {
                Expr::Literal { ty: None, text } => {
                    return Some(ScalarConstant::Integer {
                        text: text.clone(),
                        site: expr,
                    });
                }
                Expr::Name(name) if self.names.contains_key(name) => {
                    return self.names[name].constant.as_deref().cloned();
                }
                _ => { /* Other scalar expressions require constexpr evaluation. */ }
            }
        }
        if annotation.is_some_and(|ty| {
            !matches!(
                ty,
                Type::Bool | Type::Bits { .. } | Type::Tuple(_) | Type::Array { .. }
            )
        }) {
            return None;
        }
        // A later use can set an aggregate field's type and thereby change
        // a guard such as `pair.0 < 0`. Evaluate the initializer using the
        // exact same literals that the ordinary checker will materialize.
        let mut types = Refinements::default();
        let mut ready = true;
        if !self.probe_literals.is_empty() {
            let mut pending = vec![SourceNode::Expression(expr)];
            while let Some(node) = pending.pop() {
                if let SourceNode::Expression(literal @ Expr::Literal { ty: None, .. }) = node
                    && let Some(&term) = self.probe_literals.get(&std::ptr::from_ref(literal))
                {
                    if let Some(ty) = self.probe_type(literal, term) {
                        types.literals.insert(literal, ty);
                    } else {
                        ready = false;
                    }
                }
                node.push_children(&mut pending);
            }
        }
        if !ready {
            return None;
        }
        let refined;
        let expr = if types.literals.is_empty() {
            if annotation.is_none() && minimum_type(expr).ok()?.is_some() {
                return None;
            }
            expr
        } else {
            refined = rewrite::refine_expr(expr, &types);
            &refined
        };
        self.with_scalar_checker([expr], |checker| {
            let value = checker.expr(expr, annotation)?;
            let constant = checker
                .checked_constant_for(&value, ConstantUse::Declaration)?
                .ok_or("scalar binding has a runtime operand")?;
            Ok(ScalarConstant::Known(TypedExpr {
                ty: value.ty,
                kind: TypedExprKind::Literal(constant),
            }))
        })
    }

    pub(super) fn scalar_operand(&mut self, expr: &Expr, ty: &Type) -> Option<IrValue> {
        self.with_scalar_checker([expr], |checker| {
            checker.constexpr_operand_value(expr, ty, "type dimension")
        })
    }

    /// Collect constraints from the written dimension, including nested lets,
    /// before trying to fold it with its required scalar type.
    fn lexical_dimension(&mut self, expr: &Expr, ty: &Type) -> Option<IrValue> {
        let term = self.expr(expr, None);
        let expected = self.canonical(ty);
        self.same(term, expected);
        self.scalar_operand(expr, ty)
    }

    /// Evaluate dimensions using the ordinary type finalizer's operand types.
    pub(super) fn dimension_value(&mut self, expr: &Expr) -> Option<usize> {
        if matches!(expr, Expr::Literal { .. }) {
            return self.usize_value(expr);
        }
        let value = self.lexical_dimension(expr, &dimension_type())?;
        ir_bits_to_usize(value.as_bits().ok()?)
    }

    pub(super) fn signedness_value(&mut self, expr: &Expr) -> Option<bool> {
        if matches!(expr, Expr::Bool(_) | Expr::Literal { .. }) {
            return self.bool_value(expr);
        }
        self.lexical_dimension(expr, &Type::Bool)?.to_bool().ok()
    }

    /// Count a structural range at the source width, including signed
    /// endpoints.
    pub(super) fn range_length(
        &mut self,
        start: &Expr,
        limit: &Expr,
        inclusive: bool,
    ) -> Option<usize> {
        self.with_scalar_checker([start, limit], |checker| {
            let range =
                checker.static_range(start, limit, None, inclusive, "for", ConstantUse::Bx)?;
            Ok(range.count)
        })
    }

    pub(super) fn condition_value(&mut self, condition: &Expr) -> Option<bool> {
        let condition = self.selected_const_if(condition)?;
        self.bool_value(condition).or_else(|| {
            self.with_scalar_checker([condition], |checker| checker.constant_predicate(condition))
        })
    }

    /// Use the same literal grouping, pattern order and inclusive-range rules
    /// as the production selector before visiting the selected result.
    pub(super) fn selected_arm(
        &mut self,
        subject: &Expr,
        arms: &[MatchArm],
    ) -> Option<(usize, TypedExpr)> {
        let patterns = arms.iter().flat_map(|arm| &arm.patterns);
        let operands = std::iter::once(subject).chain(patterns.flat_map(MatchPattern::literals));
        self.with_scalar_checker(operands, |checker| {
            checker
                .select_const_match(subject, arms)
                .map(|(index, init)| (index, init.value))
        })
    }
}
