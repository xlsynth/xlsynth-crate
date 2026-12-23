// SPDX-License-Identifier: Apache-2.0

//! Predicate test assertions before inference flattens value scopes. An
//! assertion is a binding in its own lexical body, not a loop result.

use super::{BodyChecker, CheckedBinding, CheckedStmtKind, K, MatchSelector, TypedExpr};
use crate::ast::{
    BinaryOp, Expr, MatchArm, ScopeStatement, SourceNode, SourcePosition, Type, UnaryOp,
};
use crate::test_runner::{AssertionSite, assertion_message};
use crate::typed::TestAssertion;
use std::collections::BTreeMap;
use xlsynth_pir::IrValue;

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
    let mut pending = vec![SourceNode::Expression(expr)];
    std::iter::from_fn(move || {
        let node = pending.pop()?;
        node.push_children(&mut pending);
        Some(node)
    })
    .filter_map(|node| match node {
        SourceNode::Expression(Expr::Scope { statements, .. }) => Some(statements),
        _ => None,
    })
    .flatten()
    .filter_map(|stmt| match stmt {
        ScopeStatement::TestAssert { position, .. } => Some(*position),
        _ => None,
    })
}

/// Build a Boolean activation wire from already checked operands.
fn predicate(op: BinaryOp, left: TypedExpr, right: TypedExpr) -> TypedExpr {
    TypedExpr {
        ty: Type::Bool,
        kind: K::Binary {
            op,
            left: Box::new(left),
            right: Box::new(right),
        },
    }
}

/// Inference can visit sibling arms out of order, so each assertion needs
/// its own stack of enclosing predicates until the branch is rebuilt.
#[derive(Default)]
pub(super) struct TestGuards(BTreeMap<SourcePosition, Vec<TypedExpr>>);

impl TestGuards {
    fn enter(&mut self, arm: &Expr, active: TypedExpr) {
        for site in assertion_sites(arm) {
            self.0.entry(site).or_default().push(active.clone());
        }
    }

    /// Pop only arm predicates, not checks in the selector itself.
    pub(super) fn leave(&mut self, expr: &Expr) {
        if self.0.is_empty() {
            return;
        }
        let mut pop = |arm: &Expr| {
            for site in assertion_sites(arm) {
                let stack = self.0.get_mut(&site).expect("guarded assertion");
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
            } => [then_value, else_value]
                .into_iter()
                .for_each(|arm| pop(arm)),
            Expr::Match { arms, .. } => arms.iter().for_each(|arm| pop(&arm.value)),
            _ => { /* An unbranched operand has no guards. */ }
        }
    }

    fn active(&self, site: SourcePosition) -> Option<TypedExpr> {
        self.0
            .get(&site)?
            .iter()
            .cloned()
            .reduce(|a, b| predicate(BinaryOp::LogicalAnd, a, b))
    }
}

impl BodyChecker<'_, '_> {
    /// A nested loop captures the shared selector as a normal invariant.
    pub(super) fn guard_test_if(&mut self, condition: TypedExpr, arms: [&Expr; 2]) -> TypedExpr {
        if !self.unit_test || !arms.iter().any(|arm| assertion_sites(arm).next().is_some()) {
            return condition;
        }
        let condition = self.share_scoped_value(condition);
        let inactive = TypedExpr {
            ty: Type::Bool,
            kind: K::Unary {
                op: UnaryOp::Not,
                value: Box::new(condition.clone()),
            },
        };
        self.test_guards.enter(arms[0], condition.clone());
        self.test_guards.enter(arms[1], inactive);
        condition
    }

    /// Select a single arm number with the match's normal first-match rules.
    pub(super) fn guard_test_match(&mut self, selector: &mut MatchSelector, arms: &[MatchArm]) {
        if !self.unit_test
            || !arms
                .iter()
                .any(|arm| assertion_sites(&arm.value).next().is_some())
        {
            return;
        }
        let ordinal = |i: usize| TypedExpr {
            ty: Type::unsigned(32),
            kind: K::Literal(IrValue::u32(i as u32)),
        };
        selector.subject = self.share_scoped_value(selector.subject.clone());
        let selected = selector
            .clone()
            .with_values(&mut (0..arms.len()).map(ordinal));
        let selected = self.share_scoped_value(selected);
        for (i, arm) in arms.iter().enumerate() {
            let active = predicate(BinaryOp::Eq, selected.clone(), ordinal(i));
            self.test_guards.enter(&arm.value, active);
        }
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
            iterations: self.iteration_path.clone(),
            position,
            label: label.clone(),
            active: self.test_guards.active(position),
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

/// Number sites in evaluation order, not in the order type inference finds
/// its witnesses. A structural unroll reserves a slot for its iteration so
/// checks from distinct copies of the same source stay interleaved.
fn site_order(body: &Expr) -> BTreeMap<SourcePosition, Vec<usize>> {
    let mut order = BTreeMap::new();
    let mut prefix = Vec::new();
    let mut pending = vec![Step::Visit(SourceNode::Expression(body))];
    enum Step<'a> {
        Visit(SourceNode<'a>),
        Check(SourcePosition),
        EnterUnroll,
        LeaveUnroll,
    }
    let mut children = Vec::new();
    while let Some(step) = pending.pop() {
        match step {
            Step::Check(position) => {
                let mut key = prefix.clone();
                key.push(order.len());
                order.insert(position, key);
            }
            Step::EnterUnroll => prefix.extend([order.len(), 0]),
            Step::LeaveUnroll => prefix.truncate(prefix.len() - 2),
            Step::Visit(SourceNode::Expression(Expr::Scope { statements, result })) => {
                pending.push(Step::Visit(SourceNode::Expression(result)));
                for stmt in statements.iter().rev() {
                    let value = match stmt {
                        ScopeStatement::TestAssert {
                            position,
                            actual,
                            expected,
                            ..
                        } => {
                            pending.push(Step::Check(*position));
                            pending.extend(
                                expected
                                    .iter()
                                    .map(|e| Step::Visit(SourceNode::Expression(e))),
                            );
                            actual
                        }
                        ScopeStatement::Let(binding) => &binding.value,
                        ScopeStatement::Expression(expr) => expr,
                        _ => continue, // Compile-time declarations cannot emit runtime checks.
                    };
                    pending.push(Step::Visit(SourceNode::Expression(value)));
                }
            }
            Step::Visit(SourceNode::Expression(Expr::UnrollFor(fold))) => {
                pending.push(Step::LeaveUnroll);
                pending.push(Step::Visit(SourceNode::Expression(&fold.result)));
                pending.extend(
                    fold.body
                        .iter()
                        .rev()
                        .map(|s| Step::Visit(SourceNode::Statement(s))),
                );
                pending.push(Step::EnterUnroll);
                pending.push(Step::Visit(SourceNode::Expression(&fold.seed)));
                pending.push(Step::Visit(SourceNode::Iterable(&fold.iterable)));
            }
            Step::Visit(SourceNode::Expression(Expr::UnrollMap(map))) => {
                pending.push(Step::LeaveUnroll);
                pending.push(Step::Visit(SourceNode::Expression(&map.result)));
                pending.extend(
                    map.body
                        .iter()
                        .rev()
                        .map(|s| Step::Visit(SourceNode::Statement(s))),
                );
                pending.push(Step::EnterUnroll);
                pending.push(Step::Visit(SourceNode::Iterable(&map.iterable)));
            }
            Step::Visit(node) => {
                node.push_children(&mut children);
                // Binding constructs queue their children in stack order;
                // the other operand lists are in lexical order.
                if !matches!(
                    node,
                    SourceNode::Expression(
                        Expr::For(_)
                            | Expr::Map(_)
                            | Expr::Match { .. }
                            | Expr::ConstMatch { .. }
                            | Expr::Range { .. }
                    ) | SourceNode::Iterable(_)
                        | SourceNode::Statement(_)
                ) {
                    children.reverse();
                }
                pending.extend(children.drain(..).map(Step::Visit));
            }
        }
    }
    order
}

/// Restore source order after operand inference, retaining only the sites
/// that can actually emit diagnostics in the checked function.
pub(super) fn order_assertions(
    body: &Expr,
    bindings: &mut [CheckedBinding],
) -> BTreeMap<String, AssertionSite> {
    let mut sites = BTreeMap::new();
    if bindings.iter().any(|b| b.value.kind.has_assertions()) {
        collect_assertions(bindings, &site_order(body), &mut sites);
    }
    sites
}

/// Register only retained checks, not speculative inference, inactive arms
/// or empty loops. An effectful call takes its first inner site's position.
fn collect_assertions(
    bindings: &mut [CheckedBinding],
    order: &BTreeMap<SourcePosition, Vec<usize>>,
    sites: &mut BTreeMap<String, AssertionSite>,
) -> Option<Vec<usize>> {
    let mut effects = BTreeMap::new();
    for binding in bindings.iter_mut() {
        let key = match &mut binding.value.kind {
            K::TestAssert(check) => {
                let message = check
                    .expected
                    .is_none()
                    .then(|| assertion_message(check.label.as_deref()));
                sites.insert(
                    check.ir_label(),
                    AssertionSite {
                        position: check.position,
                        message,
                    },
                );
                let mut key = order[&check.position].clone();
                for (slot, ordinal) in key.iter_mut().skip(1).step_by(2).zip(&check.iterations) {
                    *slot = *ordinal;
                }
                Some(key)
            }
            K::For(fold) if fold.has_assertions => {
                collect_assertions(&mut fold.bindings, order, sites)
            }
            K::Map(map) if map.has_assertions => {
                collect_assertions(&mut map.bindings, order, sites)
            }
            _ => None,
        };
        if let Some(key) = key {
            effects.insert(binding.name.clone(), key);
        }
    }
    let first = effects.values().min()?.clone();
    // Inference may have opened a later sibling's scope before checking
    // an earlier expression. Restore lexical order without moving users
    // ahead of their inputs. Pure bindings keep their relative order at
    // the earliest point where all their inputs are available.
    if !bindings
        .iter()
        .filter_map(|b| effects.get(&b.name))
        .is_sorted()
    {
        let mut ranks = BTreeMap::new();
        for binding in bindings.iter() {
            let mut rank = effects.get(&binding.name);
            binding.value.all_inputs(true, &mut |name, _| {
                rank = rank.max(ranks.get(name).copied().flatten());
                true
            });
            ranks.insert(binding.name.clone(), rank);
        }
        bindings.sort_by_key(|b| ranks[&b.name]);
    }
    Some(first)
}
