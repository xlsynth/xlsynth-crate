// SPDX-License-Identifier: Apache-2.0

//! Guard function assertions and calls before inference flattens value scopes.
//! An assertion is a binding in its own lexical body, not a loop result.

use super::{BodyChecker, CheckedBinding, CheckedStmtKind, K, MatchSelector, TypedExpr};
use crate::ast::{
    BinaryOp, Expr, MatchArm, ScopeStatement, SourceNode, SourcePosition, Type, UnaryOp,
};
use crate::typed::{AssertCall, RuntimeAssertion};
use std::collections::{BTreeMap, BTreeSet};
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
pub(super) fn assertion_sites(
    expr: &Expr,
    include_call: impl Fn(&Expr) -> bool,
) -> impl Iterator<Item = SourcePosition> {
    sites_from(vec![SourceNode::Expression(expr)], include_call)
}

/// Scan the runtime roots of a function, a block, or a clocked test.
fn sites_from(
    mut pending: Vec<SourceNode<'_>>,
    mut include_call: impl FnMut(&Expr) -> bool,
) -> impl Iterator<Item = SourcePosition> {
    std::iter::from_fn(move || {
        let node = pending.pop()?;
        node.push_children(&mut pending);
        Some(node)
    })
    .filter_map(|node| match node {
        SourceNode::Expression(expr) => Some(expr),
        _ => None,
    })
    .flat_map(move |expr| {
        let statements = match expr {
            Expr::Scope { statements, .. } => statements.as_slice(),
            _ => &[],
        };
        let call = expr.call_site().filter(|_| include_call(expr));
        call.into_iter()
            .chain(statements.iter().filter_map(|stmt| match stmt {
                ScopeStatement::Assert { position, .. } => Some(*position),
                _ => None,
            }))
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
pub(super) struct AssertionGuards {
    /// Lexical checks and calls that may resolve to an asserting callee.
    candidates: BTreeSet<SourcePosition>,
    predicates: BTreeMap<SourcePosition, Vec<TypedExpr>>,
}

impl AssertionGuards {
    /// False when no runtime sites could have effects.
    pub(super) fn enabled(&self) -> bool {
        !self.candidates.is_empty()
    }

    /// Skip branches without runtime effects before materializing a selector.
    pub(super) fn has_sites(&self, expr: &Expr) -> bool {
        self.enabled()
            && assertion_sites(expr, |_| true).any(|site| self.candidates.contains(&site))
    }

    fn enter(&mut self, arm: &Expr, active: TypedExpr) {
        for site in assertion_sites(arm, |_| true).filter(|s| self.candidates.contains(s)) {
            self.predicates
                .entry(site)
                .or_default()
                .push(active.clone());
        }
    }

    /// Pop only arm predicates, not checks in the selector itself.
    pub(super) fn leave(&mut self, expr: &Expr) {
        if self.predicates.is_empty() {
            return;
        }
        let mut pop = |arm: &Expr| {
            for site in assertion_sites(arm, |_| true).filter(|s| self.candidates.contains(s)) {
                let stack = self.predicates.get_mut(&site).expect("guarded assertion");
                stack.pop();
                if stack.is_empty() {
                    self.predicates.remove(&site);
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
        self.predicates
            .get(&site)?
            .iter()
            .cloned()
            .reduce(|a, b| predicate(BinaryOp::LogicalAnd, a, b))
    }
}

impl BodyChecker<'_, '_> {
    /// A call's final effect is known only after argument inference. Reserve
    /// guards for unresolved templates and callbacks, but never change the
    /// checking of an unrelated call to an already known pure function.
    pub(super) fn prepare_assertion_guards(&mut self, roots: Vec<SourceNode<'_>>) {
        let candidates: BTreeSet<_> = sites_from(roots, |expr| {
            // A fail! is itself a check, even without asserting helpers.
            // Reserve its label before allocating automatic instance names.
            if let Expr::Call { name, args, .. } = expr
                && super::builtin_calls::is_fail(name)
            {
                if self.source_kind == super::BodyKind::Block
                    && !self.decls.positions.contains_key(name.as_str())
                    && self.callback_index(name).is_none()
                    && let [Expr::ByteString(bytes), _] = args.as_slice()
                    && let Ok(label) = std::str::from_utf8(bytes)
                {
                    self.reserved_hardware_names.insert(label.to_owned());
                }
                return true;
            }
            if !self.decls.has_asserting_helpers {
                return false;
            }
            match expr {
                Expr::Call { name, .. } if self.callback_index(name).is_none() => {
                    self.function_registry.as_ref().is_some_and(|registry| {
                        registry
                            .available
                            .borrow()
                            .get(name)
                            .is_none_or(|f| f.has_assertions())
                    })
                }
                _ => true,
            }
        })
        .collect();
        self.assertion_guards.candidates = candidates;
    }

    /// An erased operand can contain lexical statements and conditionals.
    /// Do not let it emit a check or consume the enclosing branch guards.
    pub(super) fn without_runtime_assertions<T>(
        &mut self,
        check: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let guards = std::mem::take(&mut self.assertion_guards);
        let result = check(self);
        self.assertion_guards = guards;
        result
    }

    /// A nested loop captures the shared selector as a normal invariant.
    pub(super) fn guard_if(&mut self, condition: TypedExpr, arms: [&Expr; 2]) -> TypedExpr {
        if !arms.iter().any(|arm| self.assertion_guards.has_sites(arm)) {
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
        self.assertion_guards.enter(arms[0], condition.clone());
        self.assertion_guards.enter(arms[1], inactive);
        condition
    }

    /// Select a single arm number with the match's normal first-match rules.
    pub(super) fn guard_match(&mut self, selector: &mut MatchSelector, arms: &[MatchArm]) {
        if !arms
            .iter()
            .any(|arm| self.assertion_guards.has_sites(&arm.value))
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
            self.assertion_guards.enter(&arm.value, active);
        }
    }

    /// Classify the resolved symbol, not the spelling of the call. Earlier
    /// functions and newly interned specializations already have summaries.
    fn callee_asserts(&self, name: &str) -> bool {
        self.function_registry.as_ref().is_some_and(|registry| {
            registry
                .available
                .borrow()
                .get(name)
                .is_some_and(|f| f.has_assertions())
        })
    }

    /// Record an ordered invocation before inference can discard its value
    /// or move it out of its enclosing branch.
    pub(super) fn guard_call(&self, expr: &Expr, kind: K) -> Result<K, String> {
        let (name, args) = match kind {
            K::Call { name, args } if self.callee_asserts(&name) => (name, args),
            other => return Ok(other),
        };
        if self.assertion_cache.is_some()
            || self.in_erased_operand
            || !self.assertion_guards.enabled()
        {
            return Err(format!(
                "function '{name}' contains runtime assertions and cannot be called in a compile-time expression"
            ));
        }
        if self.source_kind == super::BodyKind::Block {
            self.has_block_only_behavior.set(true);
        }
        let position = expr
            .call_site()
            .ok_or_else(|| format!("missing call site for asserting function '{name}'"))?;
        Ok(K::AssertCall(Box::new(AssertCall {
            name,
            args,
            active: self.assertion_guards.active(position),
            iterations: self.iteration_path.clone(),
            position,
        })))
    }

    /// Use the same operand inference as a procedural test assertion.
    pub(super) fn check_runtime_assertion(
        &mut self,
        position: SourcePosition,
        actual: &Expr,
        expected: Option<&Expr>,
        label: Option<&str>,
    ) -> Result<(), String> {
        if !self.assertion_guards.enabled()
            || self.assertion_cache.is_some()
            || self.in_erased_operand
        {
            return Err("a runtime assertion cannot occur in a compile-time expression".into());
        }
        let (actual, expected) = if let Some(expected) = expected {
            let (actual, expected) = self.comparison_pair(actual, expected)?;
            (actual, Some(expected))
        } else {
            (self.expr(actual, Some(&Type::Bool))?, None)
        };
        if self.source_kind == super::BodyKind::Block {
            self.has_block_only_behavior.set(true);
        }
        let check = RuntimeAssertion {
            owner: self
                .function_position
                .or(self.block_position)
                .unwrap_or_default(),
            iterations: self.iteration_path.clone(),
            position,
            label: label.map(str::to_owned),
            active: self.assertion_guards.active(position),
            actual,
            expected,
        };
        self.push_statement(CheckedStmtKind::Let {
            name: format!("$assert_{}", self.statements.len()),
            value: TypedExpr {
                ty: Type::Tuple(Vec::new()),
                kind: K::Assert(Box::new(check)),
            },
        });
        Ok(())
    }
}

/// Evaluation keys shared by function bindings and clocked test samples.
pub(super) type SiteOrder = BTreeMap<SourcePosition, Vec<usize>>;

/// DSLX constructs the tuple in declaration order, evaluating a splat
/// when the first field needs it. A deferred layout keeps the normal walk.
fn struct_operands<'a>(
    checker: &BodyChecker<'_, '_>,
    aliases: &BTreeMap<&str, &str>,
    expr: &'a Expr,
) -> Option<Vec<SourceNode<'a>>> {
    let literal = expr.struct_literal()?;
    if literal.fields.len() < 2 && literal.base.is_none() {
        return None;
    }
    let head = aliases.get(literal.name).copied().unwrap_or(literal.name);
    let name = checker
        .type_bindings()
        .and_then(|b| b.get(head))
        .and_then(Type::constructor_head)
        .or_else(|| checker.source_constructor(head))?;
    let fields = checker.record_field_names(name).ok()??;
    let mut values: BTreeMap<_, _> = literal
        .fields
        .iter()
        .map(|(name, value)| (name.as_str(), value))
        .collect();
    let mut base = literal.base.map(|splat| &splat.value);
    let mut operands = Vec::with_capacity(values.len() + usize::from(base.is_some()));
    for name in fields {
        if let Some(value) = values.remove(name).or_else(|| base.take()) {
            operands.push(SourceNode::Expression(value));
        }
    }
    // Keep a key for every written site even if a specialization erases it.
    operands.extend(base.map(SourceNode::Expression));
    values.is_empty().then_some(operands)
}

/// Number sites in evaluation order, not in the order type inference finds
/// its witnesses. A structural unroll reserves a slot for its iteration so
/// checks from distinct copies of the same source stay interleaved.
pub(super) fn site_order<'a>(
    checker: &BodyChecker<'_, '_>,
    roots: impl DoubleEndedIterator<Item = SourceNode<'a>>,
) -> SiteOrder {
    let mut order = BTreeMap::new();
    let mut prefix = Vec::new();
    let mut aliases = BTreeMap::new();
    let mut saved_aliases = Vec::new();
    let mut pending: Vec<_> = roots.rev().map(Step::Visit).collect();
    enum Step<'a> {
        Visit(SourceNode<'a>),
        Check(SourcePosition),
        Alias(&'a str, &'a str),
        RestoreAliases(usize),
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
            Step::Alias(name, target) => {
                // Capture the target before a later declaration shadows it.
                let head = aliases.get(target).copied().unwrap_or(target);
                saved_aliases.push((name, aliases.insert(name, head)));
            }
            Step::RestoreAliases(mark) => {
                for (name, old) in saved_aliases.drain(mark..).rev() {
                    if let Some(head) = old {
                        aliases.insert(name, head);
                    } else {
                        aliases.remove(name);
                    }
                }
            }
            Step::Visit(SourceNode::Expression(Expr::Scope { statements, result })) => {
                pending.push(Step::RestoreAliases(saved_aliases.len()));
                pending.push(Step::Visit(SourceNode::Expression(result)));
                for stmt in statements.iter().rev() {
                    let value = match stmt {
                        ScopeStatement::TypeAlias(alias) => {
                            if let Some(head) = alias.ty.constructor_head() {
                                pending.push(Step::Alias(&alias.name, head));
                            }
                            continue;
                        }
                        ScopeStatement::Assert {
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
                if let SourceNode::Expression(expr) = node
                    && let Some(operands) = struct_operands(checker, &aliases, expr)
                {
                    pending.extend(operands.into_iter().rev().map(Step::Visit));
                    continue;
                }
                // Arguments (including a method receiver) execute before
                // the callee, regardless of which operand supplied its type.
                if let SourceNode::Expression(expr) = node
                    && let Some(site) = expr.call_site()
                {
                    pending.push(Step::Check(site));
                }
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
    checker: &BodyChecker<'_, '_>,
    body: &Expr,
    bindings: &mut [CheckedBinding],
) -> bool {
    if !bindings.iter().any(|b| b.value.kind.has_assertions()) {
        return false;
    }
    let order = site_order(checker, std::iter::once(SourceNode::Expression(body)));
    collect_assertions(bindings, &order);
    true
}

/// A loop takes its first inner site's position. The ordinals of structural
/// unrolls interleave distinct copies of a single written check or call.
pub(super) fn assertion_key(kind: &mut K, order: &SiteOrder) -> Option<Vec<usize>> {
    let (position, iterations) = match kind {
        K::Assert(check) => (check.position, &check.iterations),
        K::AssertCall(call) => (call.position, &call.iterations),
        K::For(fold) if fold.has_assertions => {
            return collect_assertions(&mut fold.bindings, order);
        }
        K::Map(map) if map.has_assertions => return collect_assertions(&mut map.bindings, order),
        _ => return None,
    };
    let mut key = order[&position].clone();
    for (slot, ordinal) in key.iter_mut().skip(1).step_by(2).zip(iterations) {
        *slot = *ordinal;
    }
    Some(key)
}

/// Order each lexical body and report its earliest assertion to its caller.
fn collect_assertions(bindings: &mut [CheckedBinding], order: &SiteOrder) -> Option<Vec<usize>> {
    let mut effects = BTreeMap::new();
    for binding in bindings.iter_mut() {
        if let Some(key) = assertion_key(&mut binding.value.kind, order) {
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
