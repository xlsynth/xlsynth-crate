// SPDX-License-Identifier: Apache-2.0

//! Vastly uses these expressions for elaboration and four-state evaluation.

use crate::value::LogicBit;
use crate::value::Value4;
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Ident(String),
    Literal(Value4),
    /// Unsized numeric literal such as `123` or `'hff`.
    ///
    /// This remains distinct from sized literals so parser-enforced context
    /// rules, such as concatenation legality, can follow the standard.
    UnsizedNumber(Value4),
    /// SystemVerilog unbased unsized literal: `'0`, `'1`, `'x`, `'z`.
    ///
    /// This is context-sized; our combo evaluator supplies the expected width
    /// (LHS width).
    UnbasedUnsized(LogicBit),
    /// Function call like `foo(a, b, c)`.
    Call {
        name: String,
        args: Vec<Expr>,
    },
    Concat(Vec<Expr>),
    Replicate {
        count: Box<Expr>,
        expr: Box<Expr>,
    },
    Cast {
        width: Box<Expr>,
        expr: Box<Expr>,
    },
    Index {
        expr: Box<Expr>,
        index: Box<Expr>,
    },
    Slice {
        expr: Box<Expr>,
        msb: Box<Expr>,
        lsb: Box<Expr>,
    },
    IndexedSlice {
        expr: Box<Expr>,
        base: Box<Expr>,
        width: Box<Expr>,
        upward: bool,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        t: Box<Expr>,
        f: Box<Expr>,
    },
}

impl Expr {
    /// Collects identifier reads and user-defined helper calls from this
    /// expression.
    pub(crate) fn collect_refs(&self, idents: &mut BTreeSet<String>, calls: &mut BTreeSet<String>) {
        match self {
            Expr::Ident(s) => {
                idents.insert(s.clone());
            }
            Expr::Literal(_) | Expr::UnsizedNumber(_) | Expr::UnbasedUnsized(_) => {
                // Constants have no dependencies.
            }
            Expr::Call { name, args } => {
                if !name.starts_with('$') {
                    calls.insert(name.clone());
                }
                for a in args {
                    a.collect_refs(idents, calls);
                }
            }
            Expr::Concat(ps) => {
                for p in ps {
                    p.collect_refs(idents, calls);
                }
            }
            Expr::Replicate { count, expr } => {
                count.collect_refs(idents, calls);
                expr.collect_refs(idents, calls);
            }
            Expr::Cast { width, expr } => {
                width.collect_refs(idents, calls);
                expr.collect_refs(idents, calls);
            }
            Expr::Index { expr, index } => {
                expr.collect_refs(idents, calls);
                index.collect_refs(idents, calls);
            }
            Expr::Slice { expr, msb, lsb } => {
                expr.collect_refs(idents, calls);
                msb.collect_refs(idents, calls);
                lsb.collect_refs(idents, calls);
            }
            Expr::IndexedSlice {
                expr, base, width, ..
            } => {
                expr.collect_refs(idents, calls);
                base.collect_refs(idents, calls);
                width.collect_refs(idents, calls);
            }
            Expr::Unary { expr, .. } => {
                expr.collect_refs(idents, calls);
            }
            Expr::Binary { lhs, rhs, .. } => {
                lhs.collect_refs(idents, calls);
                rhs.collect_refs(idents, calls);
            }
            Expr::Ternary { cond, t, f } => {
                cond.collect_refs(idents, calls);
                t.collect_refs(idents, calls);
                f.collect_refs(idents, calls);
            }
        }
    }

    /// Move this subtree out for rewriting, leaving an unsized 'x in its place.
    pub(crate) fn take(&mut self) -> Self {
        std::mem::replace(self, Self::UnbasedUnsized(LogicBit::X))
    }

    /// Visit each node before descending into its possibly replaced children.
    pub(crate) fn visit_mut(&mut self, visit: &mut impl FnMut(&mut Self)) {
        let Ok(()) = self.try_visit_mut(|node| {
            visit(node);
            Ok::<(), std::convert::Infallible>(())
        });
    }

    /// Visit each node before its children without recursing on the host stack.
    pub(crate) fn try_visit_mut<E>(
        &mut self,
        mut visit: impl FnMut(&mut Self) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut pending = vec![self];
        while let Some(node) = pending.pop() {
            visit(node)?;
            match node {
                Expr::Ident(_)
                | Expr::Literal(_)
                | Expr::UnsizedNumber(_)
                | Expr::UnbasedUnsized(_) => {
                    // Leaf expressions have no children.
                }
                Expr::Call { args, .. } | Expr::Concat(args) => {
                    pending.extend(args.iter_mut().rev());
                }
                Expr::Replicate { count, expr } => {
                    pending.push(expr);
                    pending.push(count);
                }
                Expr::Cast { width, expr } => {
                    pending.push(expr);
                    pending.push(width);
                }
                Expr::Index { expr, index } => {
                    pending.push(index);
                    pending.push(expr);
                }
                Expr::Slice { expr, msb, lsb } => {
                    pending.push(lsb);
                    pending.push(msb);
                    pending.push(expr);
                }
                Expr::IndexedSlice {
                    expr, base, width, ..
                } => {
                    pending.push(width);
                    pending.push(base);
                    pending.push(expr);
                }
                Expr::Binary { lhs, rhs, .. } => {
                    pending.push(rhs);
                    pending.push(lhs);
                }
                Expr::Ternary { cond, t, f } => {
                    pending.push(f);
                    pending.push(t);
                    pending.push(cond);
                }
                Expr::Unary { expr, .. } => pending.push(expr),
            }
        }
        Ok(())
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum UnaryOp {
    LogicalNot, // !
    BitNot,     // ~
    UnaryPlus,  // +
    UnaryMinus, // -
    ReduceAnd,  // &
    ReduceNand, // ~&
    ReduceOr,   // |
    ReduceNor,  // ~|
    ReduceXor,  // ^
    ReduceXnor, // ^~ or ~^
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BinaryOp {
    // Arithmetic
    Add, // +
    Sub, // -
    Mul, // *
    Div, // /
    Mod, // %

    // Shifts
    Shl,  // <<
    Shr,  // >>
    Sshr, // >>>

    // Bitwise
    BitAnd, // &
    BitOr,  // |
    BitXor, // ^

    LogicalAnd, // &&
    LogicalOr,  // ||

    // Relational
    Lt, // <
    Le, // <=
    Gt, // >
    Ge, // >=

    Eq,      // ==
    Neq,     // !=
    CaseEq,  // ===
    CaseNeq, // !==
}
