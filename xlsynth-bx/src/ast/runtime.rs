// SPDX-License-Identifier: Apache-2.0

//! Value evaluation order in the source AST, independent of name lookup and
//! the order in which the checker infers operand types.

use super::{Expr, ForIterable, ScopeStatement, SourcePosition, Stmt, TestStmt, TestStmtKind};
use RuntimeEvent::{Assert, EnterUnroll, Expression, LeaveUnroll};

/// An expression or a boundary between operands. A structural body appears
/// once, between markers, regardless of its eventual trip count.
pub(crate) enum RuntimeEvent<'a> {
    Expression(&'a Expr),
    Assert(SourcePosition),
    EnterUnroll,
    LeaveUnroll,
}

impl ForIterable {
    /// Array operands execute before loop entry. Range bounds are constexpr.
    fn runtime_operand(&self) -> Option<&Expr> {
        match self {
            Self::Array(value) => Some(value),
            Self::Range { .. } => None,
        }
    }
}

impl Expr {
    /// Visit immediate runtime operands in evaluation order. Arguments include
    /// the receiver first. Selectors precede arm values, iterables precede
    /// seeds and bodies, and assertions follow their actual and expected
    /// operands. Visit all candidate arms without evaluating const selectors,
    /// patterns, parametrics or type annotations.
    pub(crate) fn visit_runtime_operands<'a>(&'a self, mut visit: impl FnMut(RuntimeEvent<'a>)) {
        let mut visit_iterable = |iterable: &'a ForIterable| {
            if let Some(expr) = iterable.runtime_operand() {
                visit(Expression(expr));
            }
        };
        match self {
            Self::Name(_)
            | Self::Bool(_)
            | Self::ByteString(_)
            | Self::Literal { .. }
            | Self::Zero { .. }
            | Self::TypeArgument(_)
            | Self::Range { .. } => {
                // Range bounds, like type dimensions, are compile-time inputs.
            }
            Self::Tuple(args)
            | Self::Array(args)
            | Self::ArrayLiteral { members: args, .. }
            | Self::Call { args, .. }
            | Self::MethodCall { args, .. }
            | Self::ParametricCall { args, .. }
            | Self::TypeBuiltin { args, .. } => {
                for arg in args {
                    visit(Expression(arg));
                }
            }
            Self::MapBeforeUse {
                args, builtin_args, ..
            } => {
                // Resolution selects one of the two possible parses.
                for arg in args.iter().chain(builtin_args.iter().flatten()) {
                    visit(Expression(arg));
                }
            }
            Self::Field { value, .. }
            | Self::StaticSlice { value, .. }
            | Self::Unary { value, .. }
            | Self::Cast { value, .. }
            | Self::SelectedOperand(value)
            | Self::SelectedMatchArm(value) => visit(Expression(value)),
            Self::Binary { left, right, .. }
            | Self::Index {
                value: left,
                index: right,
            }
            | Self::WidthSlice {
                value: left,
                start: right,
                ..
            } => {
                visit(Expression(left));
                visit(Expression(right));
            }
            Self::Struct { fields, base, .. }
            | Self::AppliedStruct { fields, base, .. }
            | Self::ParametricStruct { fields, base, .. }
            | Self::TypeAppliedStruct { fields, base, .. }
            | Self::MixedAppliedStruct { fields, base, .. } => {
                for (_, value) in fields {
                    visit(Expression(value));
                }
                if let Some(base) = base {
                    visit(Expression(&base.value));
                }
            }
            Self::If {
                then_value,
                else_value,
                ..
            }
            | Self::ConstIf {
                then_value,
                else_value,
                ..
            } => {
                if let Self::If { condition, .. } = self {
                    visit(Expression(condition));
                }
                visit(Expression(then_value));
                visit(Expression(else_value));
            }
            Self::Match { arms, .. } | Self::ConstMatch { arms, .. } => {
                if let Self::Match { subject, .. } = self {
                    visit(Expression(subject));
                }
                for arm in arms {
                    visit(Expression(&arm.value));
                }
            }
            Self::Scope { statements, result } => {
                for stmt in statements {
                    match stmt {
                        ScopeStatement::Let(binding) => visit(Expression(&binding.value)),
                        ScopeStatement::Expression(expr) => visit(Expression(expr)),
                        ScopeStatement::Assert {
                            actual,
                            expected,
                            position,
                            ..
                        } => {
                            visit(Expression(actual));
                            if let Some(expected) = expected {
                                visit(Expression(expected));
                            }
                            visit(Assert(*position));
                        }
                        ScopeStatement::Const(_)
                        | ScopeStatement::TypeAlias(_)
                        | ScopeStatement::ConstAssert(_) => {
                            // Compile-time declarations have no effects.
                        }
                    }
                }
                visit(Expression(result));
            }
            Self::NamedMap { iterable, .. } => visit_iterable(iterable),
            Self::Map(map) => {
                visit_iterable(&map.iterable);
                visit(Expression(&map.body));
            }
            Self::For(fold) => {
                visit_iterable(&fold.iterable);
                visit(Expression(&fold.seed));
                visit(Expression(&fold.body));
            }
            Self::UnrollFor(fold) => {
                visit_iterable(&fold.iterable);
                visit(Expression(&fold.seed));
                visit_unroll_body(&fold.body, &fold.result, visit);
            }
            Self::UnrollMap(map) => {
                visit_iterable(&map.iterable);
                visit_unroll_body(&map.body, &map.result, visit);
            }
        }
    }
}

/// Only the body is repeated; the iterable and seed are evaluated once.
fn visit_unroll_body<'a>(
    body: &'a [Stmt],
    result: &'a Expr,
    mut visit: impl FnMut(RuntimeEvent<'a>),
) {
    visit(EnterUnroll);
    for stmt in body {
        match stmt {
            Stmt::Let { value, .. } | Stmt::DriveWire { value, .. } => visit(Expression(value)),
            Stmt::LetPattern(binding) => visit(Expression(&binding.value)),
            _ => { /* Wires have no initializer; other statements are illegal here. */ }
        }
    }
    visit(Expression(result));
    visit(LeaveUnroll);
}

/// Evaluate each candidate expression after its operands without recursing.
/// In particular, the call site of a named map follows its iterable.
pub(crate) fn runtime_postorder<'a>(
    roots: impl IntoIterator<Item = &'a Expr>,
) -> impl Iterator<Item = RuntimeEvent<'a>> {
    enum Step<'a> {
        Visit(&'a Expr),
        Emit(RuntimeEvent<'a>),
    }
    let mut pending = Vec::new();
    let mut roots = roots.into_iter();
    std::iter::from_fn(move || {
        loop {
            let expr = match pending.pop() {
                Some(Step::Emit(event)) => return Some(event),
                Some(Step::Visit(expr)) => expr,
                None => roots.next()?,
            };
            pending.push(Step::Emit(Expression(expr)));
            let start = pending.len();
            expr.visit_runtime_operands(|operand| {
                pending.push(match operand {
                    Expression(value) => Step::Visit(value),
                    boundary => Step::Emit(boundary),
                });
            });
            pending[start..].reverse();
        }
    })
}

/// Expression roots sampled by a clocked test. Procedural assertions are
/// actions, not function checks, but their operands can call helpers.
pub(crate) fn test_runtime_roots(statements: &[TestStmt]) -> impl Iterator<Item = &Expr> {
    let mut pending: Vec<_> = statements.iter().rev().collect();
    std::iter::from_fn(move || {
        let stmt = pending.pop()?;
        Some(match &stmt.kind {
            TestStmtKind::Call(value)
            | TestStmtKind::Property(value)
            | TestStmtKind::Assign { value, .. }
            | TestStmtKind::Assert {
                predicate: value, ..
            } => [Some(value), None],
            TestStmtKind::Let(binding) => [Some(&binding.value), None],
            TestStmtKind::Reg { init, .. } | TestStmtKind::Tick { reset: init } => {
                [init.as_ref(), None]
            }
            TestStmtKind::AssertEq { actual, expected } => [Some(actual), Some(expected)],
            TestStmtKind::For { iterable, body, .. } => {
                pending.extend(body.iter().rev());
                [iterable.runtime_operand(), None]
            }
            TestStmtKind::If {
                condition,
                then_body,
                else_body,
            } => {
                pending.extend(then_body.iter().chain(else_body).rev());
                [Some(condition), None]
            }
        })
    })
    .flatten()
    .flatten()
}

#[cfg(test)]
mod tests {
    use super::{Expr, RuntimeEvent, runtime_postorder};
    use crate::parse_module;

    #[test]
    fn value_order_omits_compile_time_inputs() -> Result<(), String> {
        let module = parse_module(
            r#"
#[allow(static_slices)]
fn ordered() {
    const N = dimension;
    type Word = uN[N];
    let x: uN[width] = init;
    const_assert!(constraint);
    assert_eq(receiver.method(first, second), check<N>(expected));
    (if condition { yes } else { no },
     match tag { limits::PATTERN => a, _ => b },
     const if flag { c } else { d },
     const match key { 0 => e, _ => f },
     Packet { b: g, a: h, ..base },
     word[start:limit], bits_in[offset+:u8],
     for (v, acc) in xs { step }(initial),
     unroll_for! (v, acc) in items { let y = body; result }(seed))
}
"#,
        )?;
        let events: Vec<_> = runtime_postorder([&module.functions[0].body])
            .filter_map(|event| match event {
                RuntimeEvent::Expression(Expr::Name(name) | Expr::ParametricCall { name, .. }) => {
                    Some(name.as_str())
                }
                RuntimeEvent::Expression(Expr::MethodCall { name: method, .. }) => {
                    Some(method.name.as_str())
                }
                RuntimeEvent::Expression(_) => None,
                RuntimeEvent::Assert(_) => Some("assert_eq"),
                RuntimeEvent::EnterUnroll => Some("enter"),
                RuntimeEvent::LeaveUnroll => Some("leave"),
            })
            .collect();
        assert_eq!(
            events.join(" "),
            concat!(
                "init receiver first second method expected check assert_eq ",
                "condition yes no tag a b c d e f g h base word bits_in offset ",
                "xs initial step items seed enter body result leave"
            )
        );
        Ok(())
    }
}
