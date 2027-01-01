// SPDX-License-Identifier: Apache-2.0

//! Lowers SystemVerilog array selections to offsets in Vastly's flat values.

use std::collections::BTreeMap;

use crate::Error;
use crate::Result;
use crate::Signedness;
use crate::Value4;
use crate::ast::BinaryOp;
use crate::ast::Expr;
use crate::ast_spanned::SpannedExpr;
use crate::ast_spanned::SpannedExprKind;
use crate::compiled_module::DeclInfo;
use crate::compiled_module::DeclLookup;
use crate::eval::eval_ast;
use crate::sv_ast::Lhs;
use crate::sv_ast::Span;
use crate::sv_ast::Stmt;

/// Internal call (array, subscript, element width). Its name cannot occur
/// in source. Keep the original subscript intact until evaluation so its
/// signedness survives lowering (IEEE 1800-2023 §§11.5.1 and 11.8.1).
pub(crate) const PACKED_SELECT: &str = "$<packed-select>";

fn dims_width(dims: &[u32]) -> Result<u32> {
    dims.iter().try_fold(1u32, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| Error::Parse("packed decl width overflow".to_string()))
    })
}

fn stride_after(dims: &[u32], dim_index: usize) -> Result<u32> {
    if dim_index + 1 >= dims.len() {
        Ok(1)
    } else {
        dims_width(&dims[dim_index + 1..])
    }
}

fn remaining_width_after(dims: &[u32], consumed_indices: usize) -> Result<u32> {
    if consumed_indices > dims.len() {
        return Err(Error::Parse(
            "too many packed indices for declaration".to_string(),
        ));
    }
    if consumed_indices == dims.len() {
        Ok(1)
    } else {
        dims_width(&dims[consumed_indices..])
    }
}

fn selection_dims(info: &DeclInfo) -> Vec<u32> {
    let mut dims = Vec::with_capacity(info.unpacked_dims.len() + info.packed_dims.len());
    dims.extend_from_slice(&info.unpacked_dims);
    dims.extend_from_slice(&info.packed_dims);
    dims
}

/// A range selects whole elements of the first remaining packed dimension.
fn slice_stride(info: &DeclInfo, depth: usize) -> Result<u32> {
    let Some(packed_depth) = depth.checked_sub(info.unpacked_dims.len()) else {
        return Err(Error::Parse(
            "unpacked array slices are not supported".into(),
        ));
    };
    stride_after(&info.packed_dims, packed_depth)
}

/// Convert element bounds [hi:lo] to bit bounds [hi*stride+stride-1:lo*stride].
fn scale_slice<T>(
    msb: T,
    lsb: T,
    stride: u32,
    mul: impl Fn(T, u32) -> T,
    add: impl Fn(T, u32) -> T,
) -> (T, T) {
    if stride == 1 {
        return (msb, lsb);
    }
    (add(mul(msb, stride), stride - 1), mul(lsb, stride))
}

fn checked_packed_offset(dims: &[u32], indices: &[u32]) -> Result<u32> {
    let mut offset = 0u32;
    for (dim_index, index) in indices.iter().copied().enumerate() {
        let dim_width = dims
            .get(dim_index)
            .copied()
            .ok_or_else(|| Error::Parse("too many packed indices for declaration".to_string()))?;
        if index >= dim_width {
            return Err(Error::Parse(format!(
                "packed index {index} out of bounds for dimension {dim_index} (size {dim_width})"
            )));
        }
        let stride = stride_after(dims, dim_index)?;
        let term = index
            .checked_mul(stride)
            .ok_or_else(|| Error::Parse("packed index offset overflow".to_string()))?;
        offset = offset
            .checked_add(term)
            .ok_or_else(|| Error::Parse("packed index offset overflow".to_string()))?;
    }
    Ok(offset)
}

fn checked_packed_offset_if_in_bounds(dims: &[u32], indices: &[u32]) -> Result<Option<u32>> {
    let mut offset = 0u32;
    for (dim_index, index) in indices.iter().copied().enumerate() {
        let dim_width = dims
            .get(dim_index)
            .copied()
            .ok_or_else(|| Error::Parse("too many packed indices for declaration".to_string()))?;
        if index >= dim_width {
            return Ok(None);
        }
        let stride = stride_after(dims, dim_index)?;
        let term = index
            .checked_mul(stride)
            .ok_or_else(|| Error::Parse("packed index offset overflow".to_string()))?;
        offset = offset
            .checked_add(term)
            .ok_or_else(|| Error::Parse("packed index offset overflow".to_string()))?;
    }
    Ok(Some(offset))
}

fn literal_u32(value: u32) -> Expr {
    Expr::Literal(
        Value4::parse_numeric_token(32, Signedness::Unsigned, &value.to_string()).unwrap(),
    )
}

fn literal_u32_spanned(value: u32, span: Span) -> SpannedExpr {
    SpannedExpr {
        span,
        kind: SpannedExprKind::Literal(
            Value4::parse_numeric_token(32, Signedness::Unsigned, &value.to_string()).unwrap(),
        ),
    }
}

/// Evaluate the subscript at its own width, then reserve enough high bits for
/// the stride so an oversized index cannot wrap back into the array.
fn mul_expr(index: Expr, factor: u32) -> Expr {
    Expr::Binary {
        op: BinaryOp::Mul,
        lhs: Box::new(Expr::Concat(vec![literal_u32(0), index])),
        rhs: Box::new(literal_u32(factor)),
    }
}

fn mul_expr_spanned(index: SpannedExpr, factor: u32, span: Span) -> SpannedExpr {
    let lhs = SpannedExpr {
        span: index.span,
        kind: SpannedExprKind::Concat(vec![literal_u32_spanned(0, span), index]),
    };
    SpannedExpr {
        span,
        kind: SpannedExprKind::Binary {
            op: BinaryOp::Mul,
            lhs: Box::new(lhs),
            rhs: Box::new(literal_u32_spanned(factor, span)),
        },
    }
}

fn add_expr(lhs: Expr, rhs: Expr) -> Expr {
    Expr::Binary {
        op: BinaryOp::Add,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

fn add_expr_spanned(lhs: SpannedExpr, rhs: SpannedExpr, span: Span) -> SpannedExpr {
    SpannedExpr {
        span,
        kind: SpannedExprKind::Binary {
            op: BinaryOp::Add,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
    }
}

/// Find the declaration and number of dimensions selected before flattening.
fn index_chain(mut expr: &Expr) -> Option<(&str, usize)> {
    let mut depth = 0;
    while let Expr::Index { expr: inner, .. } = expr {
        depth += 1;
        expr = inner;
    }
    match expr {
        Expr::Ident(name) => Some((name, depth)),
        _ => None,
    }
}

/// The spanned tree retains the original identifier span during flattening.
fn spanned_index_chain(mut expr: &SpannedExpr) -> Option<(&str, usize)> {
    let mut depth = 0;
    while let SpannedExprKind::Index { expr: inner, .. } = &expr.kind {
        depth += 1;
        expr = inner;
    }
    match &expr.kind {
        SpannedExprKind::Ident(name) => Some((name, depth)),
        _ => None,
    }
}

/// Result type for selections that need more than an unsigned bit read.
struct ElementSelect {
    width: u32,
    signed: bool,
}

impl ElementSelect {
    /// Preserve signed unpacked elements even when used as subscripts.
    fn lower<T>(
        self,
        array: T,
        index: T,
        literal: impl FnOnce(u32) -> T,
        call: impl Fn(&str, Vec<T>) -> T,
    ) -> T {
        let element = call(PACKED_SELECT, vec![array, index, literal(self.width)]);
        if self.signed {
            call("$signed", vec![element])
        } else {
            element
        }
    }
}

/// The last unpacked subscript yields the declared element type. Further
/// packed selections are unsigned (IEEE 1800-2023 §§7.4.6 and 11.8.1).
fn element_select(
    name: &str,
    depth: usize,
    decls: &dyn DeclLookup,
) -> Result<Option<ElementSelect>> {
    let Some(info) = decls.get(name) else {
        return Ok(None);
    };
    let dims = selection_dims(info);
    if depth > dims.len() {
        return Err(Error::Parse(format!("too many indices for `{name}`")));
    }
    let width = remaining_width_after(&dims, depth)?;
    let signed = depth == info.unpacked_dims.len() && info.signedness == Signedness::Signed;
    Ok((width > 1 || signed).then_some(ElementSelect { width, signed }))
}

/// Lower one dimension at a time (IEEE 1800-2023 §§7.4.5 and 11.5.1).
/// For `d[0][i]`, select row zero first so `i` cannot reach the next row.
/// The pre-order visitor sees the original dimensions before lowering the
/// operand of each selection.
pub(crate) fn rewrite_packed_expr(mut expr: Expr, decls: &dyn DeclLookup) -> Result<Expr> {
    expr.try_visit_mut(|node| -> Result<()> {
        if let Expr::Slice { expr, msb, lsb } = node
            && let Some((name, depth)) = index_chain(expr)
            && let Some(info) = decls.get(name)
        {
            let stride = slice_stride(info, depth)?;
            if stride != 1 {
                (**msb, **lsb) = scale_slice(msb.take(), lsb.take(), stride, mul_expr, |a, n| {
                    add_expr(a, literal_u32(n))
                });
            }
        } else if let Expr::Index { expr, index } = node
            && let Some((name, depth)) = index_chain(expr)
            && let Some(select) = element_select(name, depth + 1, decls)?
        {
            *node = select.lower(expr.take(), index.take(), literal_u32, |name, args| {
                Expr::Call {
                    name: name.into(),
                    args,
                }
            });
        }
        Ok(())
    })?;
    Ok(expr)
}

/// Keep the same dimension boundaries and subscript spans during coverage.
pub(crate) fn rewrite_packed_spanned_expr(
    mut expr: SpannedExpr,
    decls: &dyn DeclLookup,
) -> Result<SpannedExpr> {
    expr.try_visit_mut(|node| -> Result<()> {
        let span = node.span;
        if let SpannedExprKind::Slice { expr, msb, lsb } = &mut node.kind
            && let Some((name, depth)) = spanned_index_chain(expr)
            && let Some(info) = decls.get(name)
        {
            let stride = slice_stride(info, depth)?;
            if stride != 1 {
                (**msb, **lsb) = scale_slice(
                    msb.take(),
                    lsb.take(),
                    stride,
                    |a, n| mul_expr_spanned(a, n, span),
                    |a, n| add_expr_spanned(a, literal_u32_spanned(n, span), span),
                );
            }
        } else if let SpannedExprKind::Index { expr, index } = &mut node.kind
            && let Some((name, depth)) = spanned_index_chain(expr)
            && let Some(select) = element_select(name, depth + 1, decls)?
        {
            *node = select.lower(
                expr.take(),
                index.take(),
                |width| literal_u32_spanned(width, span),
                |name, args| SpannedExpr {
                    span,
                    kind: SpannedExprKind::Call {
                        name: name.into(),
                        args,
                    },
                },
            );
        }
        Ok(())
    })?;
    Ok(expr)
}

pub fn rewrite_packed_lhs(lhs: Lhs, decls: &BTreeMap<String, DeclInfo>) -> Result<Lhs> {
    match lhs {
        Lhs::Ident(_) | Lhs::OutOfBounds { .. } => Ok(lhs),
        Lhs::Index { base, index } => Ok(Lhs::Index {
            base,
            index: rewrite_packed_expr(index, decls)?,
        }),
        Lhs::PackedIndex { base, indices } => {
            let mut out = Vec::with_capacity(indices.len());
            for index in indices {
                out.push(rewrite_packed_expr(index, decls)?);
            }
            Ok(Lhs::PackedIndex { base, indices: out })
        }
        Lhs::Slice {
            base,
            mut indices,
            msb,
            lsb,
        } => {
            let info = decls
                .get(&base)
                .ok_or_else(|| Error::Parse(format!("no decl for {base}")))?;
            let (msb, lsb) = if indices.is_empty() {
                let stride = slice_stride(info, 0)?;
                scale_slice(
                    rewrite_packed_expr(msb, decls)?,
                    rewrite_packed_expr(lsb, decls)?,
                    stride,
                    mul_expr,
                    |a, n| add_expr(a, literal_u32(n)),
                )
            } else {
                // An invalid prefix selects no bits (IEEE 1800-2023 §§7.4.5
                // and 11.5.1). Use row zero only to validate the endpoints
                // and determine the RHS width in that case.
                let in_bounds = packed_index_selection_if_in_bounds(info, &indices)?.is_some();
                if !in_bounds {
                    indices.fill(0);
                }
                let mut endpoint = |bound: &Expr| {
                    let index = eval_ast(bound, &crate::Env::new(), None)?
                        .to_u32_if_known()
                        .ok_or_else(|| {
                            Error::Parse("expected constant packed slice bound".into())
                        })?;
                    indices.push(index);
                    let selection = packed_index_selection(info, &indices);
                    indices.pop();
                    selection
                };
                let (hi, width) = endpoint(&msb)?;
                let (lo, _) = endpoint(&lsb)?;
                let hi = hi + width - 1;
                if !in_bounds {
                    return Ok(Lhs::OutOfBounds {
                        base,
                        width: hi.checked_sub(lo).map(|n| n + 1),
                    });
                }
                (literal_u32(hi), literal_u32(lo))
            };
            Ok(Lhs::Slice {
                base,
                indices: vec![],
                msb,
                lsb,
            })
        }
    }
}

pub fn rewrite_packed_stmt(stmt: Stmt, decls: &BTreeMap<String, DeclInfo>) -> Result<Stmt> {
    match stmt {
        Stmt::Begin(stmts) => {
            let mut out = Vec::with_capacity(stmts.len());
            for stmt in stmts {
                out.push(rewrite_packed_stmt(stmt, decls)?);
            }
            Ok(Stmt::Begin(out))
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => Ok(Stmt::If {
            cond: rewrite_packed_expr(cond, decls)?,
            then_branch: Box::new(rewrite_packed_stmt(*then_branch, decls)?),
            else_branch: match else_branch {
                Some(stmt) => Some(Box::new(rewrite_packed_stmt(*stmt, decls)?)),
                None => None,
            },
        }),
        Stmt::NbaAssign { lhs, rhs } => Ok(Stmt::NbaAssign {
            lhs: rewrite_packed_lhs(lhs, decls)?,
            rhs: rewrite_packed_expr(rhs, decls)?,
        }),
        Stmt::Display { fmt, args } => {
            let mut out = Vec::with_capacity(args.len());
            for arg in args {
                out.push(rewrite_packed_expr(arg, decls)?);
            }
            Ok(Stmt::Display { fmt, args: out })
        }
        Stmt::Empty => Ok(Stmt::Empty),
    }
}

pub fn packed_index_selection(info: &DeclInfo, indices: &[u32]) -> Result<(u32, u32)> {
    if indices.is_empty() {
        return Ok((0, info.width));
    }
    let dims = selection_dims(info);
    if indices.len() > dims.len() {
        return Err(Error::Parse("too many indices for declaration".to_string()));
    }
    let offset = checked_packed_offset(&dims, indices)?;
    let width = remaining_width_after(&dims, indices.len())?;
    Ok((offset, width))
}

pub fn packed_index_selection_if_in_bounds(
    info: &DeclInfo,
    indices: &[u32],
) -> Result<Option<(u32, u32)>> {
    if indices.is_empty() {
        return Ok(Some((0, info.width)));
    }
    let dims = selection_dims(info);
    if indices.len() > dims.len() {
        return Err(Error::Parse("too many indices for declaration".to_string()));
    }
    let Some(offset) = checked_packed_offset_if_in_bounds(&dims, indices)? else {
        return Ok(None);
    };
    let width = remaining_width_after(&dims, indices.len())?;
    Ok(Some((offset, width)))
}
