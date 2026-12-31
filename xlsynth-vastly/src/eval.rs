// SPDX-License-Identifier: Apache-2.0

//! Evaluates SystemVerilog expressions and shares sizing and signedness
//! rules with the coverage evaluator.

use crate::Env;
use crate::Error;
use crate::EvalResult;
use crate::Result;
use crate::Signedness;
use crate::Value4;
use crate::ast::BinaryOp;
use crate::ast::Expr;
use crate::ast::UnaryOp;
use crate::combo_eval::{EvalScope, FunctionCoverage};
use crate::parser::parse_expr;
use crate::sv_ast::Span;
use crate::value::LogicBit;
use crate::value::RelOp;

pub fn eval_expr(expr: &str, env: &Env) -> Result<EvalResult> {
    let ast = parse_expr(expr)?;
    let value = eval_ast(&ast, env, None)?;
    Ok(EvalResult { value })
}

pub trait EvalObserver {
    fn on_ternary(&mut self, context_span: Option<Span>, expr: &Expr, cond: &Value4);
}

pub(crate) fn merged_signedness(lhs: &Value4, rhs: &Value4) -> Signedness {
    if lhs.signedness == Signedness::Signed && rhs.signedness == Signedness::Signed {
        Signedness::Signed
    } else {
        Signedness::Unsigned
    }
}

fn operand_with_own_sign_ctx(
    v: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> Value4 {
    let signedness = expected_signedness.unwrap_or(v.signedness);
    let width = expected_width.unwrap_or(v.width).max(v.width);
    v.into_width_and_signedness(width, signedness)
}

pub(crate) fn replication_count_to_u32(v: &Value4) -> Result<u32> {
    if v.has_unknown() {
        return Err(Error::Parse(
            "replication count must be a non-negative known constant expression".to_string(),
        ));
    }
    if v.signedness == Signedness::Signed && v.msb() == LogicBit::One {
        return Err(Error::Parse(
            "replication count must be non-negative".to_string(),
        ));
    }
    v.to_u32_if_known()
        .ok_or_else(|| Error::Parse("replication count exceeds supported width".to_string()))
}

/// Unlike a single index, saturating either endpoint changes the slice width.
pub(crate) fn slice_bounds(msb: &Value4, lsb: &Value4) -> Result<Option<(u32, u32)>> {
    if msb.has_unknown() || lsb.has_unknown() {
        return Ok(None);
    }
    match (msb.to_u32_if_known(), lsb.to_u32_if_known()) {
        (Some(hi), Some(lo)) if hi != u32::MAX || lo != 0 => Ok(Some((hi, lo))),
        _ => Err(Error::Parse("slice bounds exceed supported width".into())),
    }
}

fn operand_with_merged_sign_ctx(
    lhs: Value4,
    rhs: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> (Value4, Value4) {
    let width = expected_width.unwrap_or(0).max(lhs.width.max(rhs.width));
    let signedness = expected_signedness.unwrap_or_else(|| merged_signedness(&lhs, &rhs));
    let lhs = lhs.into_width_and_signedness(width, signedness);
    let rhs = rhs.into_width_and_signedness(width, signedness);
    (lhs, rhs)
}

/// Common integral type of the two value arms of a conditional expression.
pub(crate) struct TernaryContext {
    width: u32,
    signedness: Signedness,
}

impl TernaryContext {
    /// IEEE 1800-2023 §11.6.1 (Table 11-21) and §§11.8.1–11.8.2.
    /// The selector is self-determined. An enclosing expression can supply
    /// a wider or unsigned context for both arms.
    pub(crate) fn new(
        t: &Value4,
        f: &Value4,
        expected_width: Option<u32>,
        expected_signedness: Option<Signedness>,
    ) -> Self {
        Self {
            width: expected_width.unwrap_or(0).max(t.width).max(f.width),
            signedness: expected_signedness.unwrap_or_else(|| merged_signedness(t, f)),
        }
    }

    /// Only operators with context-determined operands need another pass.
    pub(crate) fn propagates_to_unary(&self, op: UnaryOp) -> bool {
        unary_operand_context(op, Some(self.width)).is_some()
    }

    pub(crate) fn propagates_to_binary(&self, op: BinaryOp) -> bool {
        let (lhs, rhs) = binary_operand_expected_widths(op, Some(self.width));
        lhs.is_some() || rhs.is_some()
    }

    /// Propagate the common type into operations before widening their result.
    pub(crate) fn arm(
        &self,
        value: Value4,
        context_dependent: bool,
        reevaluate: impl FnOnce(u32, Signedness) -> Result<Value4>,
    ) -> Result<Value4> {
        let value = if context_dependent
            && (value.width != self.width || value.signedness != self.signedness)
        {
            reevaluate(self.width, self.signedness)?
        } else {
            value
        };
        Ok(value.into_width_and_signedness(self.width, self.signedness))
    }
}

/// Logical negation and reductions have self-determined operands.
pub(crate) fn unary_operand_context<T>(op: UnaryOp, expected: Option<T>) -> Option<T> {
    match op {
        UnaryOp::BitNot | UnaryOp::UnaryPlus | UnaryOp::UnaryMinus => expected,
        UnaryOp::LogicalNot
        | UnaryOp::ReduceAnd
        | UnaryOp::ReduceNand
        | UnaryOp::ReduceOr
        | UnaryOp::ReduceNor
        | UnaryOp::ReduceXor
        | UnaryOp::ReduceXnor => None,
    }
}

pub(crate) fn binary_operand_expected_widths(
    op: BinaryOp,
    expected_width: Option<u32>,
) -> (Option<u32>, Option<u32>) {
    match op {
        BinaryOp::Add
        | BinaryOp::Sub
        | BinaryOp::Mul
        | BinaryOp::Div
        | BinaryOp::Mod
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::BitXor => (expected_width, expected_width),
        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sshr => (expected_width, None),
        BinaryOp::LogicalAnd
        | BinaryOp::LogicalOr
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge => (None, None),
        BinaryOp::Eq | BinaryOp::Neq | BinaryOp::CaseEq | BinaryOp::CaseNeq => (None, None),
    }
}

pub(crate) fn binary_operand_expected_signednesses(
    op: BinaryOp,
    expected_signedness: Option<Signedness>,
) -> (Option<Signedness>, Option<Signedness>) {
    match op {
        BinaryOp::Add
        | BinaryOp::Sub
        | BinaryOp::Mul
        | BinaryOp::Div
        | BinaryOp::Mod
        | BinaryOp::BitAnd
        | BinaryOp::BitOr
        | BinaryOp::BitXor => (expected_signedness, expected_signedness),
        BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sshr => (expected_signedness, None),
        BinaryOp::LogicalAnd
        | BinaryOp::LogicalOr
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge
        | BinaryOp::Eq
        | BinaryOp::Neq
        | BinaryOp::CaseEq
        | BinaryOp::CaseNeq => (None, None),
    }
}

pub(crate) fn eval_unary_op(
    op: UnaryOp,
    v: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> Value4 {
    match op {
        UnaryOp::LogicalNot => v.logical_not(),
        UnaryOp::BitNot => {
            operand_with_own_sign_ctx(v, expected_width, expected_signedness).bitwise_not()
        }
        UnaryOp::UnaryPlus => operand_with_own_sign_ctx(v, expected_width, expected_signedness),
        UnaryOp::UnaryMinus => {
            operand_with_own_sign_ctx(v, expected_width, expected_signedness).unary_minus()
        }
        UnaryOp::ReduceAnd => v.reduce_and(),
        UnaryOp::ReduceNand => v.reduce_and().logical_not(),
        UnaryOp::ReduceOr => v.reduce_or(),
        UnaryOp::ReduceNor => v.reduce_or().logical_not(),
        UnaryOp::ReduceXor => v.reduce_xor(),
        UnaryOp::ReduceXnor => v.reduce_xor().logical_not(),
    }
}

/// A decisive logical LHS suppresses calls and coverage on its RHS.
pub(crate) fn short_circuit(op: BinaryOp, lhs: &Value4) -> Option<Value4> {
    let bit = match op {
        BinaryOp::LogicalAnd if lhs.to_bool4() == LogicBit::Zero => LogicBit::Zero,
        BinaryOp::LogicalOr if lhs.to_bool4() == LogicBit::One => LogicBit::One,
        _ => return None,
    };
    Some(Value4::new(1, Signedness::Unsigned, vec![bit]))
}

pub(crate) fn eval_binary_op(
    op: BinaryOp,
    lhs: Value4,
    rhs: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> Value4 {
    match op {
        BinaryOp::Add => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.add(&rhs)
        }
        BinaryOp::Sub => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.sub(&rhs)
        }
        BinaryOp::Mul => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.mul(&rhs)
        }
        BinaryOp::Div => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.div(&rhs)
        }
        BinaryOp::Mod => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.modu(&rhs)
        }
        BinaryOp::Shl => {
            operand_with_own_sign_ctx(lhs, expected_width, expected_signedness).shl(&rhs)
        }
        BinaryOp::Shr => {
            operand_with_own_sign_ctx(lhs, expected_width, expected_signedness).shr(&rhs)
        }
        BinaryOp::Sshr => {
            operand_with_own_sign_ctx(lhs, expected_width, expected_signedness).sshr(&rhs)
        }
        BinaryOp::BitAnd => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.bitwise_and(&rhs)
        }
        BinaryOp::BitOr => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.bitwise_or(&rhs)
        }
        BinaryOp::BitXor => {
            let (lhs, rhs) =
                operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness);
            lhs.bitwise_xor(&rhs)
        }
        BinaryOp::LogicalAnd => lhs.logical_and(&rhs),
        BinaryOp::LogicalOr => lhs.logical_or(&rhs),
        BinaryOp::Lt => lhs.cmp_rel(&rhs, RelOp::Lt),
        BinaryOp::Le => lhs.cmp_rel(&rhs, RelOp::Le),
        BinaryOp::Gt => lhs.cmp_rel(&rhs, RelOp::Gt),
        BinaryOp::Ge => lhs.cmp_rel(&rhs, RelOp::Ge),
        BinaryOp::Eq => lhs.eq_logical(&rhs),
        BinaryOp::Neq => lhs.neq_logical(&rhs),
        BinaryOp::CaseEq => lhs.eq_case(&rhs),
        BinaryOp::CaseNeq => lhs.neq_case(&rhs),
    }
}

/// Evaluate a standalone expression with no user-defined functions.
pub(crate) fn eval_ast(expr: &Expr, env: &Env, expected_width: Option<u32>) -> Result<Value4> {
    EvalScope::standalone(env).eval(expr, expected_width, None)
}

pub(crate) fn eval_ast_inner(
    expr: &Expr,
    scope: EvalScope<'_>,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
    mut coverage: Option<&mut FunctionCoverage<'_>>,
) -> Result<Value4> {
    if scope.sizing_only {
        coverage = None;
    }
    match expr {
        Expr::Ident(name) => scope
            .get(name)
            .cloned()
            .ok_or_else(|| Error::UnknownIdentifier(name.clone())),
        Expr::Literal(v) => Ok(v.clone()),
        Expr::UnsizedNumber(v) => Ok(v.clone()),
        Expr::UnbasedUnsized(bit) => {
            let w = expected_width.unwrap_or(1);
            Ok(Value4::new(
                w,
                crate::Signedness::Unsigned,
                vec![*bit; w as usize],
            ))
        }
        Expr::Call { name, args } => {
            if name == "$signed" || name == "$unsigned" {
                if args.len() != 1 {
                    return Err(Error::Parse(format!(
                        "builtin cast `{name}` expects 1 argument, got {}",
                        args.len()
                    )));
                }
                let v = scope.eval(&args[0], None, coverage.as_deref_mut())?;
                return Ok(if name == "$signed" {
                    v.with_signedness(crate::Signedness::Signed)
                } else {
                    v.with_signedness(crate::Signedness::Unsigned)
                });
            }
            scope.call(name, args, coverage, |arg, width, hits| {
                eval_ast_inner(arg, scope, Some(width), None, hits)
            })
        }
        Expr::Concat(parts) => {
            let mut vs: Vec<Value4> = Vec::with_capacity(parts.len());
            for p in parts {
                let v = scope.eval(p, None, coverage.as_deref_mut())?;
                vs.push(v);
            }
            Ok(Value4::concat(&vs))
        }
        Expr::Replicate { count, expr } => {
            let c = scope
                .for_size()
                .eval(count, None, coverage.as_deref_mut())?;
            let count_u = replication_count_to_u32(&c)?;
            let v = scope.eval(expr, None, coverage.as_deref_mut())?;
            Ok(Value4::replicate(count_u, &v))
        }
        Expr::Cast { width, expr } => {
            let width_v = scope
                .for_size()
                .eval(width, None, coverage.as_deref_mut())?;
            let width_u = width_v
                .to_u32_if_known()
                .ok_or_else(|| Error::Parse("cast width must be known".to_string()))?;
            let v = scope.eval(expr, Some(width_u), coverage.as_deref_mut())?;
            Ok(v.resize(width_u))
        }
        Expr::Index { expr, index } => {
            let v = scope.eval(expr, None, coverage.as_deref_mut())?;
            let idx_v = scope.eval(index, None, coverage.as_deref_mut())?;
            match idx_v.to_u32_saturating_if_known() {
                Some(idx_u) => Ok(v.index(idx_u)),
                None => Ok(Value4::new(1, Signedness::Unsigned, vec![LogicBit::X])),
            }
        }
        Expr::Slice { expr, msb, lsb } => {
            let v = scope.eval(expr, None, coverage.as_deref_mut())?;
            let msb_v = scope.for_size().eval(msb, None, coverage.as_deref_mut())?;
            let lsb_v = scope.for_size().eval(lsb, None, coverage.as_deref_mut())?;
            match slice_bounds(&msb_v, &lsb_v)? {
                Some((msb_u, lsb_u)) => Ok(v.slice(msb_u, lsb_u)),
                None => {
                    let width = expected_width.unwrap_or(1);
                    Ok(Value4::new(
                        width,
                        Signedness::Unsigned,
                        vec![LogicBit::X; width as usize],
                    ))
                }
            }
        }
        Expr::IndexedSlice {
            expr,
            base,
            width,
            upward,
        } => {
            let v = scope.eval(expr, None, coverage.as_deref_mut())?;
            let base_v = scope.eval(base, None, coverage.as_deref_mut())?;
            let width_v = scope
                .for_size()
                .eval(width, None, coverage.as_deref_mut())?;
            let width_u = width_v.to_u32_saturating_if_known().ok_or_else(|| {
                Error::Parse("indexed slice width is unknown (contains x/z)".to_string())
            })?;
            match base_v.to_u32_saturating_if_known() {
                Some(base_u) => Ok(v.indexed_slice(base_u, width_u, *upward)),
                None => Ok(Value4::new(
                    width_u,
                    Signedness::Unsigned,
                    vec![LogicBit::X; width_u as usize],
                )),
            }
        }
        Expr::Unary { op, expr } => {
            let child_expected_width = unary_operand_context(*op, expected_width);
            let child_expected_signedness = unary_operand_context(*op, expected_signedness);
            let v = eval_ast_inner(
                expr,
                scope,
                child_expected_width,
                child_expected_signedness,
                coverage.as_deref_mut(),
            )?;
            Ok(eval_unary_op(*op, v, expected_width, expected_signedness))
        }
        Expr::Binary { op, lhs, rhs } => {
            let (lhs_expected_width, rhs_expected_width) =
                binary_operand_expected_widths(*op, expected_width);
            let (lhs_expected_signedness, rhs_expected_signedness) =
                binary_operand_expected_signednesses(*op, expected_signedness);
            let a0 = eval_ast_inner(
                lhs,
                scope,
                lhs_expected_width,
                lhs_expected_signedness,
                coverage.as_deref_mut(),
            )?;
            if let Some(result) = short_circuit(*op, &a0) {
                return Ok(result);
            }
            let b0 = eval_ast_inner(
                rhs,
                scope,
                rhs_expected_width,
                rhs_expected_signedness,
                coverage.as_deref_mut(),
            )?;
            let op_expected_width = match op {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Mod
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor => Some(expected_width.unwrap_or(0).max(a0.width.max(b0.width))),
                BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Eq
                | BinaryOp::Neq
                | BinaryOp::CaseEq
                | BinaryOp::CaseNeq => Some(a0.width.max(b0.width)),
                BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sshr => expected_width,
                BinaryOp::LogicalAnd | BinaryOp::LogicalOr => None,
            };
            let op_lhs_expected_width_rhs_expected_width = match op {
                BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Eq
                | BinaryOp::Neq
                | BinaryOp::CaseEq
                | BinaryOp::CaseNeq => (op_expected_width, op_expected_width),
                _ => binary_operand_expected_widths(*op, op_expected_width),
            };
            let op_expected_signedness = match op {
                BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Div
                | BinaryOp::Mod
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor => {
                    Some(expected_signedness.unwrap_or_else(|| merged_signedness(&a0, &b0)))
                }
                BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Eq
                | BinaryOp::Neq
                | BinaryOp::CaseEq
                | BinaryOp::CaseNeq => Some(merged_signedness(&a0, &b0)),
                BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sshr => expected_signedness,
                BinaryOp::LogicalAnd | BinaryOp::LogicalOr => None,
            };
            let op_lhs_expected_signedness_rhs_expected_signedness = match op {
                BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
                | BinaryOp::Eq
                | BinaryOp::Neq
                | BinaryOp::CaseEq
                | BinaryOp::CaseNeq => (op_expected_signedness, op_expected_signedness),
                _ => binary_operand_expected_signednesses(*op, op_expected_signedness),
            };
            let needs_recontext = op_expected_signedness != expected_signedness
                || op_expected_width != expected_width
                || op_lhs_expected_width_rhs_expected_width
                    != (lhs_expected_width, rhs_expected_width)
                || op_lhs_expected_signedness_rhs_expected_signedness
                    != (lhs_expected_signedness, rhs_expected_signedness);
            let (a, b) = if needs_recontext {
                // Type propagation revisits the same calls without recording
                // more hits.
                let a = eval_ast_inner(
                    lhs,
                    scope,
                    op_lhs_expected_width_rhs_expected_width.0,
                    op_lhs_expected_signedness_rhs_expected_signedness.0,
                    None,
                )?;
                let b = eval_ast_inner(
                    rhs,
                    scope,
                    op_lhs_expected_width_rhs_expected_width.1,
                    op_lhs_expected_signedness_rhs_expected_signedness.1,
                    None,
                )?;
                (a, b)
            } else {
                (a0, b0)
            };
            Ok(eval_binary_op(
                *op,
                a,
                b,
                op_expected_width,
                op_expected_signedness,
            ))
        }
        Expr::Ternary { cond, t, f } => {
            let c = scope.eval(cond, None, coverage.as_deref_mut())?;
            let (t_scope, f_scope) = scope.ternary_arms(c.to_bool4());
            let tv0 = eval_ast_inner(
                t,
                t_scope,
                expected_width,
                expected_signedness,
                coverage.as_deref_mut(),
            )?;
            let fv0 = eval_ast_inner(f, f_scope, expected_width, expected_signedness, coverage)?;
            let ctx = TernaryContext::new(&tv0, &fv0, expected_width, expected_signedness);
            let arm = |scope: EvalScope<'_>, expr: &Expr, value| {
                let propagate = match expr {
                    Expr::UnbasedUnsized(_) | Expr::Ternary { .. } => true,
                    Expr::Unary { op, .. } => ctx.propagates_to_unary(*op),
                    Expr::Binary { op, .. } => ctx.propagates_to_binary(*op),
                    _ => false,
                };
                ctx.arm(value, propagate, |width, sign| {
                    eval_ast_inner(expr, scope, Some(width), Some(sign), None)
                })
            };
            Ok(Value4::ternary(
                &c,
                &arm(t_scope, t, tv0)?,
                &arm(f_scope, f, fv0)?,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_signed_arithmetic_matches_verilog() {
        let false_branch = eval_expr(
            r#"(((32'sb00111011100110010001100001100110*32'sb00000000000000000000000000001000)%32'sb00000000000000000000000001100011)*32'sb00000000000011110100001000111111)"#,
            &Env::new(),
        )
        .unwrap();
        assert_eq!(
            false_branch.value.to_bit_string_msb_first(),
            "11111111001110011010001011001101"
        );
    }

    #[test]
    fn ternary_ambiguous_selector_preserves_only_matching_known_bits() {
        // IEEE 1800-2023 §11.4.11, Table 11-20. Only an ambiguous
        // selector turns matching high-impedance bits into X.
        for (sel, expected) in [
            ("x", "01xxx"),
            ("z", "01xxx"),
            ("1", "01zx1"),
            ("0", "01zx0"),
        ] {
            let expr = format!("1'b{sel} ? 5'b01zx1 : 5'b01zx0");
            let result = eval_expr(&expr, &Env::new()).unwrap();
            assert_eq!(result.value.to_bit_string_msb_first(), expected, "{expr}");
        }
    }

    #[test]
    fn unknown_ternary_recontexts_nested_branches_like_verilog() {
        let value = eval_expr(
            r#"((1'bx)?(((32'sb00000000000000000000000000001001)?(32'sb00000000000000000000000000001001):((32'sb00000000000000000000000000001001==32'sb00000000000000000000001111100111)))):((((32'sb00111011100110010001100001100110*32'sb00000000000000000000000000001000)%32'sb00000000000000000000000001100011)*32'sb00000000000011110100001000111111)))"#,
            &Env::new(),
        )
        .unwrap();
        assert_eq!(
            value.value.to_bit_string_msb_first(),
            "00000x0x0x0xxx0x0x00x0x000x0xxxx"
        );
    }
}
