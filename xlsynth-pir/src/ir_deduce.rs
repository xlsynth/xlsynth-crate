// SPDX-License-Identifier: Apache-2.0

//! Deduce result types for IR nodes from their payloads and operand types.
//!
//! This module provides a best-effort type deduction routine for a clear
//! subset of XLS IR operations where result types are unambiguous from the
//! operand types and payload attributes. Operations that require package-
//! level context (e.g. `invoke`) or richer semantics may return `Ok(None)`
//! to indicate deduction is not presently implemented.

use crate::ir::{ArrayTypeData, Binop, NaryOp, NodeGraph, NodePayload, Type, Unop};
use crate::ir_utils::operands;
use crate::math::ceil_log2;

#[derive(Debug, PartialEq, Eq)]
pub enum DeduceError {
    MissingOperand(&'static str),
    ExpectedTuple(Type),
    TupleIndexOutOfBounds {
        index: usize,
        tuple_len: usize,
    },
    ExpectedBits(&'static str),
    ExpectedBitsWidth {
        ctx: &'static str,
        expected: usize,
        got: usize,
    },
    WidthMismatch {
        ctx: &'static str,
        lhs: usize,
        rhs: usize,
    },
    ExpectedArray(&'static str),
    ArrayEmpty,
    ArrayElementsNotSameType,
    ArrayConcatElementTypeMismatch,
    ArrayIndexNonArray,
    ConcatRequiresBits,
    SizeOverflow(&'static str),
    SelectRequiresCaseOrDefault,
    SelectOperandListTooShort,
    SelectCasesNotSameType,
}

impl std::fmt::Display for DeduceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DeduceError::MissingOperand(ctx) => write!(f, "missing operand: {}", ctx),
            DeduceError::ExpectedTuple(got) => write!(f, "expected tuple operand, got {}", got),
            DeduceError::TupleIndexOutOfBounds { index, tuple_len } => write!(
                f,
                "tuple_index out of bounds: index={} tuple_len={}",
                index, tuple_len
            ),
            DeduceError::ExpectedBits(ctx) => write!(f, "expected bits operand for {}", ctx),
            DeduceError::ExpectedBitsWidth { ctx, expected, got } => {
                write!(
                    f,
                    "expected bits[{}] for {}, got bits[{}]",
                    expected, ctx, got
                )
            }
            DeduceError::WidthMismatch { ctx, lhs, rhs } => {
                write!(
                    f,
                    "width mismatch for {}: lhs bits[{}] vs rhs bits[{}]",
                    ctx, lhs, rhs
                )
            }
            DeduceError::ExpectedArray(ctx) => write!(f, "expected array operand for {}", ctx),
            DeduceError::ArrayEmpty => {
                write!(f, "cannot deduce array type from empty element list")
            }
            DeduceError::ArrayElementsNotSameType => {
                write!(f, "array elements must all have identical types")
            }
            DeduceError::ArrayConcatElementTypeMismatch => {
                write!(f, "array_concat element type mismatch")
            }
            DeduceError::ArrayIndexNonArray => {
                write!(f, "array_index indexing into non-array type")
            }
            DeduceError::ConcatRequiresBits => write!(f, "concat requires bits operands"),
            DeduceError::SizeOverflow(ctx) => write!(f, "result size overflows usize for {ctx}"),
            DeduceError::SelectRequiresCaseOrDefault => {
                write!(f, "select requires at least one case or default")
            }
            DeduceError::SelectOperandListTooShort => write!(f, "select operand list too short"),
            DeduceError::SelectCasesNotSameType => {
                write!(f, "select cases must have identical types")
            }
        }
    }
}

/// Attempts to deduce the result type for `payload` given the ordered
/// `operand_types` list (matching `ir_utils::operands(payload)`).
///
/// Returns Ok(Some(Type)) if deduction is supported for the payload, Ok(None)
/// if deduction is intentionally not implemented for the payload, and Err on
/// invalid/contradictory operand types for otherwise supported payloads.
pub fn deduce_result_type(
    payload: &NodePayload,
    operand_types: &[Type],
) -> Result<Option<Type>, DeduceError> {
    // Backwards-compatible entry point: no callee resolution provided.
    deduce_result_type_with(payload, operand_types, |_| None)
}

/// Like `deduce_result_type` but allows callers to provide a resolver for
/// callee return types (e.g., to deduce `invoke` result types with package
/// context available).
pub fn deduce_result_type_with<F>(
    payload: &NodePayload,
    operand_types: &[Type],
    resolve_callee_ret_ty: F,
) -> Result<Option<Type>, DeduceError>
where
    F: FnMut(&str) -> Option<Type>,
{
    deduce_result_type_with_registers(payload, operand_types, resolve_callee_ret_ty, |_| None)
}

/// Deduce from graph operands, borrowing types for array construction and
/// single-operand operations such as tuple projections.
pub(crate) fn deduce_graph_result_type(
    graph: &NodeGraph,
    payload: &NodePayload,
    resolve_callee_ret_ty: impl FnMut(&str) -> Option<Type>,
    resolve_register_ty: impl FnMut(&str) -> Option<Type>,
) -> Result<Option<Type>, DeduceError> {
    if let NodePayload::Array(elements) = payload {
        return deduce_array_type(elements.iter().map(|&r| graph.get_node_ty(r)));
    }
    let refs = operands(payload);
    let gathered;
    let types = match refs.as_slice() {
        [only] => std::slice::from_ref(graph.get_node_ty(*only)),
        other => {
            gathered = other
                .iter()
                .map(|r| graph.get_node_ty(*r).clone())
                .collect::<Vec<_>>();
            &gathered
        }
    };
    deduce_result_type_with_registers(payload, types, resolve_callee_ret_ty, resolve_register_ty)
}

/// A homogeneous array owns one element type even when many operands repeat
/// the same graph node.
fn deduce_array_type<'a>(
    mut elements: impl ExactSizeIterator<Item = &'a Type>,
) -> Result<Option<Type>, DeduceError> {
    let count = elements.len();
    let Some(first) = elements.next() else {
        // An empty array's declared type supplies its element type.
        return Ok(None);
    };
    if elements.any(|ty| !std::ptr::eq(ty, first) && ty != first) {
        return Err(DeduceError::ArrayElementsNotSameType);
    }
    Ok(Some(Type::new_array(first.clone(), count)))
}

/// Like `deduce_result_type_with` but also allows resolving register types
/// by name for `register_read`.
pub fn deduce_result_type_with_registers<F, R>(
    payload: &NodePayload,
    operand_types: &[Type],
    mut resolve_callee_ret_ty: F,
    mut resolve_register_ty: R,
) -> Result<Option<Type>, DeduceError>
where
    F: FnMut(&str) -> Option<Type>,
    R: FnMut(&str) -> Option<Type>,
{
    match payload {
        NodePayload::Nil => Ok(Some(Type::nil())),
        NodePayload::Param | NodePayload::InputPort { .. } => Ok(None),
        NodePayload::ExtInoutRead { .. } => Ok(None),
        NodePayload::OutputPort { .. }
        | NodePayload::ExtInstantiationInout { .. }
        | NodePayload::ExtInoutPort { .. }
        | NodePayload::ExtInoutDrive { .. } => Ok(Some(Type::nil())),

        NodePayload::Tuple(_) => {
            let mut elems: Vec<Box<Type>> = Vec::with_capacity(operand_types.len());
            for t in operand_types.iter() {
                elems.push(Box::new(t.clone()));
            }
            Ok(Some(Type::Tuple(elems)))
        }
        NodePayload::Array(_) => deduce_array_type(operand_types.iter()),
        NodePayload::TupleIndex { tuple: _, index } => {
            let tuple_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("tuple_index.tuple"))?;
            match tuple_ty {
                Type::Tuple(members) => {
                    if *index >= members.len() {
                        return Err(DeduceError::TupleIndexOutOfBounds {
                            index: *index,
                            tuple_len: members.len(),
                        });
                    }
                    Ok(Some(members[*index].as_ref().clone()))
                }
                _ => Err(DeduceError::ExpectedTuple(tuple_ty.clone())),
            }
        }

        NodePayload::ArrayConcat(_) => {
            let first_ty = operand_types
                .first()
                .ok_or(DeduceError::MissingOperand("array_concat.operand"))?;
            let Type::Array(first) = first_ty else {
                return Err(DeduceError::ExpectedArray("array_concat"));
            };
            let mut element_count = 0usize;
            for operand_ty in operand_types {
                let Type::Array(array) = operand_ty else {
                    return Err(DeduceError::ExpectedArray("array_concat"));
                };
                if array.element_type != first.element_type {
                    return Err(DeduceError::ArrayConcatElementTypeMismatch);
                }
                element_count = element_count
                    .checked_add(array.element_count)
                    .ok_or(DeduceError::SizeOverflow("array_concat"))?;
            }
            Ok(Some(Type::Array(ArrayTypeData {
                element_type: first.element_type.clone(),
                element_count,
            })))
        }

        NodePayload::Binop(binop, _, _) => match binop {
            // Arithmetic/logical ops that preserve lhs width.
            Binop::Add | Binop::Sub | Binop::Shll | Binop::Shrl | Binop::Shra => {
                let lhs_ty = operand_types
                    .get(0)
                    .ok_or(DeduceError::MissingOperand("binop.lhs"))?;
                match lhs_ty {
                    Type::Bits(w) => Ok(Some(Type::Bits(*w))),
                    _ => Err(DeduceError::ExpectedBits("binop.lhs")),
                }
            }
            // Partial-product multiplies have an explicit result width in XLS
            // IR; it need not be derivable from either operand width.
            Binop::Smulp | Binop::Umulp => {
                let lhs_ty = operand_types
                    .get(0)
                    .ok_or(DeduceError::MissingOperand("mulp.lhs"))?;
                let rhs_ty = operand_types
                    .get(1)
                    .ok_or(DeduceError::MissingOperand("mulp.rhs"))?;
                match (lhs_ty, rhs_ty) {
                    (Type::Bits(_), Type::Bits(_)) => Ok(None),
                    _ => Err(DeduceError::ExpectedBits("smulp/umulp")),
                }
            }
            // Comparisons (signed/unsigned) and equality produce bits[1].
            Binop::Eq
            | Binop::Ne
            | Binop::Uge
            | Binop::Ugt
            | Binop::Ult
            | Binop::Ule
            | Binop::Sgt
            | Binop::Sge
            | Binop::Slt
            | Binop::Sle => Ok(Some(Type::Bits(1))),
            // Division/modulus produce result with lhs width.
            Binop::Sdiv | Binop::Udiv | Binop::Umod | Binop::Smod => {
                let lhs_ty = operand_types
                    .get(0)
                    .ok_or(DeduceError::MissingOperand("binop.lhs"))?;
                match lhs_ty {
                    Type::Bits(w) => Ok(Some(Type::Bits(*w))),
                    _ => Err(DeduceError::ExpectedBits("binop.lhs")),
                }
            }

            // Leave other binops for future implementation.
            _ => Ok(None),
        },

        NodePayload::Unop(unop, _) => match unop {
            // Width-preserving unops: identity, not, reverse, neg
            Unop::Identity | Unop::Not | Unop::Reverse | Unop::Neg => {
                let arg_ty = operand_types
                    .get(0)
                    .ok_or(DeduceError::MissingOperand("unop.arg"))?;
                Ok(Some(arg_ty.clone()))
            }
            // Reductions yield a single bit.
            Unop::OrReduce | Unop::AndReduce | Unop::XorReduce => Ok(Some(Type::Bits(1))),
        },

        NodePayload::Literal(value) => {
            // Only support bits-typed literals for now.
            match value.bit_count() {
                Ok(w) => Ok(Some(Type::Bits(w))),
                Err(_) => Ok(None),
            }
        }

        NodePayload::SignExt {
            arg: _,
            new_bit_count,
        }
        | NodePayload::ZeroExt {
            arg: _,
            new_bit_count,
        } => Ok(Some(Type::Bits(*new_bit_count))),

        NodePayload::ArrayUpdate {
            array: _,
            value: _,
            indices: _,
            ..
        } => {
            let array_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("array_update.array"))?;
            // We could validate value/index types in the future; for now, pass
            // through.
            match array_ty {
                Type::Array(_) => Ok(Some(array_ty.clone())),
                _ => Err(DeduceError::ExpectedArray("array_update")),
            }
        }
        NodePayload::ArrayIndex {
            array: _, indices, ..
        } => {
            let mut cur = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("array_index.array"))?
                .clone();
            let index_depth = indices.len();
            for _ in 0..index_depth {
                match cur {
                    Type::Array(ArrayTypeData {
                        ref element_type, ..
                    }) => {
                        cur = *element_type.clone();
                    }
                    _ => {
                        return Err(DeduceError::ArrayIndexNonArray);
                    }
                }
            }
            Ok(Some(cur))
        }

        NodePayload::ArraySlice {
            array: _,
            start: _,
            width,
        } => {
            let array_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("array_slice.array"))?;
            match array_ty {
                Type::Array(ArrayTypeData { element_type, .. }) => {
                    Ok(Some(Type::Array(ArrayTypeData {
                        element_type: element_type.clone(),
                        element_count: *width,
                    })))
                }
                _ => Err(DeduceError::ExpectedArray("array_slice")),
            }
        }

        NodePayload::RegisterRead { register } => {
            if let Some(ty) = resolve_register_ty(register) {
                Ok(Some(ty))
            } else {
                Ok(None)
            }
        }
        NodePayload::InstantiationInput { .. } => Ok(Some(Type::nil())),
        NodePayload::InstantiationOutput { .. } => Ok(None),
        NodePayload::RegisterWrite { .. } => Ok(Some(Type::nil())),

        NodePayload::DynamicBitSlice { width, .. } | NodePayload::BitSlice { width, .. } => {
            Ok(Some(Type::Bits(*width)))
        }
        NodePayload::BitSliceUpdate {
            arg: _,
            start: _,
            update_value: _,
        } => {
            let arg_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("bit_slice_update.arg"))?;
            Ok(Some(arg_ty.clone()))
        }
        NodePayload::ExtCarryOut { .. } => {
            let lhs_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("ext_carry_out.lhs"))?;
            let rhs_ty = operand_types
                .get(1)
                .ok_or(DeduceError::MissingOperand("ext_carry_out.rhs"))?;
            let c_in_ty = operand_types
                .get(2)
                .ok_or(DeduceError::MissingOperand("ext_carry_out.c_in"))?;

            let (lw, rw) = match (lhs_ty, rhs_ty) {
                (Type::Bits(lw), Type::Bits(rw)) => (*lw, *rw),
                _ => return Err(DeduceError::ExpectedBits("ext_carry_out.lhs/rhs")),
            };
            if lw != rw {
                return Err(DeduceError::WidthMismatch {
                    ctx: "ext_carry_out",
                    lhs: lw,
                    rhs: rw,
                });
            }
            match c_in_ty {
                Type::Bits(1) => Ok(Some(Type::Bits(1))),
                Type::Bits(got) => Err(DeduceError::ExpectedBitsWidth {
                    ctx: "ext_carry_out.c_in",
                    expected: 1,
                    got: *got,
                }),
                _ => Err(DeduceError::ExpectedBits("ext_carry_out.c_in")),
            }
        }
        NodePayload::ExtPrioEncode { .. } => {
            let arg_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("ext_prio_encode.arg"))?;
            match arg_ty {
                Type::Bits(n) => Ok(Some(Type::Bits(ceil_log2(n.saturating_add(1))))),
                _ => Err(DeduceError::ExpectedBits("ext_prio_encode.arg")),
            }
        }
        NodePayload::ExtClz { new_bit_count, .. } => {
            let arg_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("ext_clz.arg"))?;
            match arg_ty {
                Type::Bits(_) => Ok(Some(Type::Bits(*new_bit_count))),
                _ => Err(DeduceError::ExpectedBits("ext_clz.arg")),
            }
        }
        NodePayload::ExtNormalizeLeft {
            normalized_bit_count,
            clz_bit_count,
            ..
        } => {
            let arg_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("ext_normalize_left.arg"))?;
            match arg_ty {
                Type::Bits(_) => Ok(Some(crate::ir::ext_normalize_left_result_type(
                    *normalized_bit_count,
                    *clz_bit_count,
                ))),
                _ => Err(DeduceError::ExpectedBits("ext_normalize_left.arg")),
            }
        }
        NodePayload::ExtMaskLow { .. } => {
            let count_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("ext_mask_low.count"))?;
            match count_ty {
                Type::Bits(_) => Ok(None),
                _ => Err(DeduceError::ExpectedBits("ext_mask_low.count")),
            }
        }
        NodePayload::ExtNaryAdd { .. } => {
            for operand_ty in operand_types.iter() {
                if !matches!(operand_ty, Type::Bits(_)) {
                    return Err(DeduceError::ExpectedBits("ext_nary_add"));
                }
            }
            Ok(None)
        }

        NodePayload::Assert { .. } | NodePayload::Trace { .. } | NodePayload::AfterAll(_) => {
            Ok(Some(Type::Token))
        }

        NodePayload::Nary(op, _) => match op {
            // Bitwise n-ary ops preserve width.
            NaryOp::And | NaryOp::Or | NaryOp::Xor | NaryOp::Nand | NaryOp::Nor => {
                let first = operand_types
                    .get(0)
                    .ok_or(DeduceError::MissingOperand("n-ary.first"))?;
                match first {
                    Type::Bits(w) => Ok(Some(Type::Bits(*w))),
                    _ => Err(DeduceError::ExpectedBits("n-ary")),
                }
            }
            // Concatenation sums bit widths.
            NaryOp::Concat => {
                let mut total: usize = 0;
                for t in operand_types.iter() {
                    match t {
                        Type::Bits(w) => {
                            total = total
                                .checked_add(*w)
                                .ok_or(DeduceError::SizeOverflow("concat"))?;
                        }
                        _ => return Err(DeduceError::ConcatRequiresBits),
                    }
                }
                Ok(Some(Type::Bits(total)))
            }
        },
        // Selection family and enc/dec/one_hot.
        NodePayload::OneHot { .. } => {
            let arg_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("one_hot.arg"))?;
            match arg_ty {
                Type::Bits(w) => Ok(Some(Type::Bits(
                    w.checked_add(1)
                        .ok_or(DeduceError::SizeOverflow("one_hot"))?,
                ))),
                _ => Err(DeduceError::ExpectedBits("one_hot")),
            }
        }
        NodePayload::Sel { cases, default, .. }
        | NodePayload::PrioritySel { cases, default, .. } => {
            if cases.is_empty() && default.is_none() {
                return Err(DeduceError::SelectRequiresCaseOrDefault);
            }
            // operand_types: [selector, case0.., maybe default]
            let first_case_ty = operand_types
                .get(1)
                .or_else(|| operand_types.last())
                .ok_or(DeduceError::MissingOperand("select.case_or_default"))?;
            for (j, _) in cases.iter().enumerate() {
                let ty = operand_types
                    .get(1 + j)
                    .ok_or(DeduceError::SelectOperandListTooShort)?;
                if ty != first_case_ty {
                    return Err(DeduceError::SelectCasesNotSameType);
                }
            }
            Ok(Some(first_case_ty.clone()))
        }
        NodePayload::OneHotSel { cases, .. } => {
            if cases.is_empty() {
                return Err(DeduceError::SelectRequiresCaseOrDefault);
            }
            // operand_types: [selector, case0..]
            let first_case_ty = operand_types
                .get(1)
                .ok_or(DeduceError::MissingOperand("one_hot_sel.first_case"))?;
            for (j, _) in cases.iter().enumerate() {
                let ty = operand_types
                    .get(1 + j)
                    .ok_or(DeduceError::SelectOperandListTooShort)?;
                if ty != first_case_ty {
                    return Err(DeduceError::SelectCasesNotSameType);
                }
            }
            Ok(Some(first_case_ty.clone()))
        }
        NodePayload::Decode { width, .. } => Ok(Some(Type::Bits(*width))),
        NodePayload::Encode { .. } => {
            let arg_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("encode.arg"))?;
            match arg_ty {
                Type::Bits(w) => Ok(Some(Type::Bits(ceil_log2(*w)))),
                _ => Err(DeduceError::ExpectedBits("encode")),
            }
        }
        NodePayload::CountedFor { .. } => {
            let init_ty = operand_types
                .get(0)
                .ok_or(DeduceError::MissingOperand("counted_for.init"))?;
            Ok(Some(init_ty.clone()))
        }
        NodePayload::Cover { .. } => Ok(Some(Type::nil())),
        // Call result types depend on the callee signature.
        NodePayload::Map { to_apply, .. } => {
            let [Type::Array(array)] = operand_types else {
                return Err(DeduceError::ExpectedArray("map"));
            };
            Ok(resolve_callee_ret_ty(to_apply).map(|ty| Type::new_array(ty, array.element_count)))
        }
        NodePayload::Invoke { to_apply, .. } => {
            if let Some(ret_ty) = resolve_callee_ret_ty(to_apply.as_str()) {
                Ok(Some(ret_ty))
            } else {
                Ok(None)
            }
        }
    }
}
