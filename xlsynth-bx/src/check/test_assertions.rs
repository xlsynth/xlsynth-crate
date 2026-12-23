// SPDX-License-Identifier: Apache-2.0

//! Keep the lexical owners of test effects when common-type inference
//! opens sibling scopes out of order. Only lowering builds predicates.

use super::{BodyChecker, CheckedBinding, CheckedStmtKind, K, MatchSelector, TypedExpr};
use crate::ast::{Expr, MatchArm, SourceNode, SourcePosition, Type};
use crate::typed::{Effect, EffectArm, EffectBranch, TestAssertion};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A statement-style conditional returns unit even before inferring its lets.
pub(super) fn is_unit_conditional(expr: &Expr) -> bool {
    fn unit(arm: &Expr) -> bool {
        let result = if let Expr::Scope { result, .. } = arm {
            result.as_ref()
        } else {
            arm
        };
        matches!(result, Expr::Tuple(fields) if fields.is_empty())
    }
    matches!(expr, Expr::If { then_value, else_value, .. } if unit(then_value) && unit(else_value))
}

/// Find the checks belonging to a branch before lexical scopes are flattened
/// during inference.
pub(super) fn assertion_sites(expr: &Expr) -> impl Iterator<Item = SourcePosition> {
    SourceNode::Expression(expr).test_sites(|position, _| position)
}

/// Branches open in the current function or callback, by lexical site.
#[derive(Default)]
pub(super) struct EffectScopes(BTreeMap<SourcePosition, Vec<EffectArm>>);

impl EffectScopes {
    /// Leave the arms, but not any enclosing scope of the selector itself.
    pub(super) fn leave(&mut self, expr: &Expr) {
        if self.0.is_empty() {
            return;
        }
        let mut leave = |arm: &Expr| {
            for site in assertion_sites(arm) {
                let stack = self.0.get_mut(&site).expect("checked branch");
                stack.pop();
                if stack.is_empty() {
                    self.0.remove(&site);
                }
            }
        };
        match expr {
            Expr::If {
                then_value,
                else_value,
                ..
            } => [then_value, else_value].into_iter().for_each(|a| leave(a)),
            Expr::Match { arms, .. } => arms.iter().for_each(|arm| leave(&arm.value)),
            _ => { /* An unbranched sibling has no arms. */ }
        }
    }

    fn arms(&self, site: SourcePosition) -> Vec<EffectArm> {
        self.0.get(&site).cloned().unwrap_or_default()
    }

    /// A call belongs to the enclosing arm, not the branches of its callback.
    pub(super) fn call(&self, bindings: &[CheckedBinding]) -> Option<Box<Effect>> {
        let inner = bindings
            .iter()
            .filter_map(|b| b.value.kind.effect())
            .min_by_key(|effect| &effect.order)?;
        Some(Box::new(Effect {
            position: inner.position,
            order: inner.order.clone(),
            arms: self.arms(inner.position),
        }))
    }
}

impl BodyChecker<'_, '_> {
    /// Share the checked subject between value selection and the arm owners.
    fn enter_arms<'e>(
        &mut self,
        subject: TypedExpr,
        patterns: Option<&[Vec<super::TypedMatchPattern>]>,
        arms: impl Iterator<Item = &'e Expr>,
    ) -> TypedExpr {
        if !self.unit_test {
            return subject;
        }
        let mut sites = arms
            .enumerate()
            .flat_map(|(index, arm)| assertion_sites(arm).map(move |site| (site, index)))
            .peekable();
        if sites.peek().is_none() {
            return subject;
        }
        let subject = self.share_scoped_value(subject);
        let branch = Arc::new(EffectBranch {
            subject: subject.clone(),
            patterns: patterns.map(|p| p.to_vec()),
        });
        for (site, index) in sites {
            let arm = EffectArm {
                branch: branch.clone(),
                index,
            };
            self.effect_scopes.0.entry(site).or_default().push(arm);
        }
        subject
    }

    pub(super) fn enter_if(&mut self, condition: TypedExpr, arms: [&Expr; 2]) -> TypedExpr {
        self.enter_arms(condition, None, arms.into_iter())
    }

    pub(super) fn enter_match(
        &mut self,
        mut selector: MatchSelector,
        arms: &[MatchArm],
    ) -> MatchSelector {
        selector.subject = self.enter_arms(
            selector.subject,
            Some(&selector.patterns),
            arms.iter().map(|a| &a.value),
        );
        selector
    }

    /// An enclosing branch owns the call, not the effects inside the generated
    /// body.
    pub(super) fn with_effect_scope<T>(&mut self, check: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::take(&mut self.effect_scopes);
        let result = check(self);
        self.effect_scopes = outer;
        result
    }

    /// Use the same operand inference as a procedural test assertion.
    pub(super) fn check_test_assertion(
        &mut self,
        position: SourcePosition,
        actual: &Expr,
        expected: Option<&Expr>,
        label: &Option<String>,
    ) -> Result<(), String> {
        if !self.unit_test || self.assertion_cache.is_some() || self.in_erased_operand {
            return Err(
                "a runtime test assertion cannot occur in a compile-time expression".into(),
            );
        }
        let (actual, expected) = if let Some(expected) = expected {
            let (actual, expected) = self.comparison_pair(actual, expected)?;
            (actual, Some(expected))
        } else {
            (self.expr(actual, Some(&Type::Bool))?, None)
        };
        let check = TestAssertion {
            effect: Effect::new(
                position,
                &self.effect_order[&position],
                &self.iteration_path,
                self.effect_scopes.arms(position),
            ),
            label: label.clone(),
            actual,
            expected,
        };
        self.push_statement(CheckedStmtKind::Let {
            name: format!("$test_assert_{}", self.statements.len()),
            value: TypedExpr {
                ty: Type::Tuple(Vec::new()),
                kind: K::TestAssert(Box::new(check)),
            },
        });
        Ok(())
    }
}
