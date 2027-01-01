// SPDX-License-Identifier: Apache-2.0

//! Source spans let coverage and diagnostics track expressions through
//! elaboration.

use crate::ast::BinaryOp;
use crate::ast::UnaryOp;
use crate::lexer::Token;
use crate::sv_ast::Span;
use crate::value::LogicBit;
use crate::value::Value4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpannedExpr {
    pub span: Span, // byte offsets in the expression slice
    pub kind: SpannedExprKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpannedExprKind {
    Ident(String),
    Literal(Value4),
    UnsizedNumber(Value4),
    UnbasedUnsized(LogicBit),
    Call {
        name: String,
        args: Vec<SpannedExpr>,
    },
    Concat(Vec<SpannedExpr>),
    Replicate {
        count: Box<SpannedExpr>,
        expr: Box<SpannedExpr>,
    },
    Cast {
        width: Box<SpannedExpr>,
        expr: Box<SpannedExpr>,
    },
    Index {
        expr: Box<SpannedExpr>,
        index: Box<SpannedExpr>,
    },
    Slice {
        expr: Box<SpannedExpr>,
        msb: Box<SpannedExpr>,
        lsb: Box<SpannedExpr>,
    },
    IndexedSlice {
        expr: Box<SpannedExpr>,
        base: Box<SpannedExpr>,
        width: Box<SpannedExpr>,
        upward: bool,
    },
    Unary {
        op: UnaryOp,
        expr: Box<SpannedExpr>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<SpannedExpr>,
        rhs: Box<SpannedExpr>,
    },
    Ternary {
        cond: Box<SpannedExpr>,
        t: Box<SpannedExpr>,
        f: Box<SpannedExpr>,
    },
}

impl SpannedExpr {
    /// Move this subtree out for rewriting, leaving an unsized 'x in its place.
    pub(crate) fn take(&mut self) -> Self {
        Self {
            span: self.span,
            kind: std::mem::replace(&mut self.kind, SpannedExprKind::UnbasedUnsized(LogicBit::X)),
        }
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
            match &mut node.kind {
                SpannedExprKind::Ident(_)
                | SpannedExprKind::Literal(_)
                | SpannedExprKind::UnsizedNumber(_)
                | SpannedExprKind::UnbasedUnsized(_) => {
                    // Leaf expressions have no children.
                }
                SpannedExprKind::Call { args, .. } | SpannedExprKind::Concat(args) => {
                    pending.extend(args.iter_mut().rev());
                }
                SpannedExprKind::Replicate { count, expr } => {
                    pending.push(expr);
                    pending.push(count);
                }
                SpannedExprKind::Cast { width, expr } => {
                    pending.push(expr);
                    pending.push(width);
                }
                SpannedExprKind::Index { expr, index } => {
                    pending.push(index);
                    pending.push(expr);
                }
                SpannedExprKind::Slice { expr, msb, lsb } => {
                    pending.push(lsb);
                    pending.push(msb);
                    pending.push(expr);
                }
                SpannedExprKind::IndexedSlice {
                    expr, base, width, ..
                } => {
                    pending.push(width);
                    pending.push(base);
                    pending.push(expr);
                }
                SpannedExprKind::Binary { lhs, rhs, .. } => {
                    pending.push(rhs);
                    pending.push(lhs);
                }
                SpannedExprKind::Ternary { cond, t, f } => {
                    pending.push(f);
                    pending.push(t);
                    pending.push(cond);
                }
                SpannedExprKind::Unary { expr, .. } => pending.push(expr),
            }
        }
        Ok(())
    }

    pub fn shift_spans(&mut self, delta: usize) {
        self.visit_mut(&mut |node| {
            node.span.start += delta;
            node.span.end += delta;
        });
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpannedTok {
    pub tok: Token,
    pub span: Span,
}
