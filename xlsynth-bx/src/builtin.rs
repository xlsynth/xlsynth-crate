// SPDX-License-Identifier: Apache-2.0

//! Pure DSLX builtin operations shared by IR lowering and constexpr evaluation.

use std::sync::Arc;
use xlsynth_pir::ir::{self, Type};
use xlsynth_pir::ir_builder::{BValue, Builder, BuilderError, BuilderState, FnBuilder};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn};
use xlsynth_pir::ir_value_utils::ir_bits_to_usize_in_range;
use xlsynth_pir::{IrBits, IrValue};

use crate::typed::constant_work;

/// An operation with all type arguments and constexpr controls resolved.
#[derive(Clone, Debug)]
pub enum BuiltinOp {
    Rev,
    /// Pack a derived struct in declaration order. The checker counts the
    /// projections so constexpr evaluation can charge the same expansion.
    ToBits {
        work: usize,
    },
    /// Unpack into the concrete struct layout. Constant evaluation runs
    /// without a struct table, so it shares this layout with IR lowering.
    FromBits {
        layout: Arc<Type>,
        /// Type nodes owned by the slices and aggregate constructors.
        work: usize,
        /// Materialization units for the unpacked result.
        value_work: usize,
    },
    Clz,
    Ctz,
    AndReduce,
    OrReduce,
    XorReduce,
    Encode,
    Decode {
        width: usize,
    },
    OneHot {
        lsb_priority: bool,
    },
    OneHotSel,
    PrioritySel,
    Gate,
    BitSliceUpdate,
    Signex {
        width: usize,
    },
    Umulp {
        width: usize,
    },
    Smulp {
        width: usize,
    },
    CheckedCast {
        source_signed: bool,
        target_signed: bool,
        width: usize,
    },
    ArrayRev {
        work: usize,
    },
    ArraySlice {
        width: usize,
        /// Materialization units for the checked result type.
        value_work: usize,
    },
    /// Update at the tuple of indices in the second operand.
    ArrayUpdate {
        index_count: usize,
    },
    Zip {
        /// Type nodes owned by the IR operations that construct the pairs.
        work: usize,
        /// Materialization units for the checked array of pairs.
        value_work: usize,
    },
}

impl BuiltinOp {
    /// Emit the hardware operation for a checked builtin in either builder.
    pub(crate) fn emit<S: BuilderState>(
        &self,
        builder: &mut Builder<S>,
        args: &[BValue],
    ) -> Result<BValue, BuilderError> {
        match *self {
            Self::ToBits { .. } => {
                let layout = builder.get_type(args[0])?.clone();
                let mut leaves = Vec::new();
                collect_bit_leaves(builder, args[0], &layout, &mut leaves)?;
                match leaves.as_slice() {
                    [] => builder.literal(IrValue::Bits(IrBits::zero(0))),
                    [leaf] => Ok(*leaf),
                    _ => builder.concat(&leaves),
                }
            }
            Self::FromBits { ref layout, .. } => {
                let mut remaining = builder.get_type(args[0])?.bit_count();
                let result = unpack_bits(builder, args[0], layout, &mut remaining)?;
                debug_assert_eq!(remaining, 0);
                Ok(result)
            }
            Self::Rev => builder.rev(args[0]),
            Self::Clz => builder.clz(args[0]),
            Self::Ctz => builder.ctz(args[0]),
            Self::AndReduce => builder.and_reduce(args[0]),
            Self::OrReduce => builder.or_reduce(args[0]),
            Self::XorReduce => builder.xor_reduce(args[0]),
            Self::Encode => builder.encode(args[0]),
            Self::Decode { width } => {
                let input_width = builder.get_type(args[0])?.bit_count();
                let decoded_width = if input_width < usize::BITS as usize {
                    (1usize << input_width).min(width)
                } else {
                    width
                };
                let decoded = builder.decode(args[0], Some(decoded_width))?;
                if decoded_width == width {
                    Ok(decoded)
                } else {
                    builder.zero_extend(decoded, width)
                }
            }
            Self::OneHot { lsb_priority } => builder.one_hot(args[0], lsb_priority),
            Self::OneHotSel | Self::PrioritySel => {
                let cases = array_elements(builder, args[1])?;
                if cases.is_empty() {
                    return if matches!(self, Self::OneHotSel) {
                        let width = array_type(builder, args[1])?.element_type.bit_count();
                        builder.literal(IrValue::Bits(IrBits::zero(width)))
                    } else {
                        Ok(args[2])
                    };
                }
                if matches!(self, Self::OneHotSel) {
                    builder.one_hot_select(args[0], &cases)
                } else {
                    builder.priority_select(args[0], &cases, args[2])
                }
            }
            Self::Gate => builder.gate(args[0], args[1]),
            Self::BitSliceUpdate => builder.bit_slice_update(args[0], args[1], args[2]),
            Self::Signex { width } => resize(builder, args[0], true, width),
            Self::Umulp { width } => builder.umulp(args[0], args[1], width),
            Self::Smulp { width } => builder.smulp(args[0], args[1], width),
            Self::CheckedCast {
                source_signed,
                width,
                ..
            } => resize(builder, args[0], source_signed, width),
            Self::ArrayRev { .. } => {
                let element = *array_type(builder, args[0])?.element_type;
                let mut values = array_elements(builder, args[0])?;
                values.reverse();
                builder.array(element, &values)
            }
            Self::ArraySlice { width: 0, .. } => {
                let element = *array_type(builder, args[0])?.element_type;
                builder.array(element, &[])
            }
            Self::ArraySlice { width, .. } => builder.array_slice(args[0], args[1], width),
            Self::ArrayUpdate { index_count: 0 } => Ok(args[2]),
            Self::ArrayUpdate { index_count } => {
                let indices = (0..index_count)
                    .map(|i| builder.tuple_index(args[1], i))
                    .collect::<Result<Vec<_>, _>>()?;
                builder.array_update(args[0], args[2], &indices)
            }
            Self::Zip { .. } => {
                let lhs = array_type(builder, args[0])?;
                let rhs = array_type(builder, args[1])?;
                let element = Type::Tuple(vec![lhs.element_type, rhs.element_type]);
                let mut pairs = Vec::with_capacity(lhs.element_count);
                for i in 0..lhs.element_count {
                    let index = builder.literal(IrValue::u32(i as u32))?;
                    let a = builder.array_index(args[0], index)?;
                    let b = builder.array_index(args[1], index)?;
                    pairs.push(builder.tuple(&[a, b])?);
                }
                builder.array(element, &pairs)
            }
        }
    }

    /// Account for temporary IR used to evaluate builtins that expand
    /// aggregates.
    pub(crate) fn evaluation_work(&self, args: &[IrValue]) -> usize {
        match *self {
            Self::ToBits { work }
            | Self::FromBits { work, .. }
            | Self::ArrayRev { work }
            | Self::Zip { work, .. } => work,
            // Selector cases are scalar. Each lane emits an index and a
            // projection, followed by a single scalar selection result.
            Self::OneHotSel | Self::PrioritySel => args[1]
                .get_element_count()
                .unwrap_or_default()
                .saturating_mul(2)
                .saturating_add(1),
            _ => 1,
        }
    }

    /// Measure concrete aggregate results before constructing temporary IR
    /// or copying any values. Array dimensions remain compact during costing.
    pub(crate) fn aggregate_result_work(
        &self,
        args: &[IrValue],
        charge_all: bool,
    ) -> Option<usize> {
        match (self, args) {
            (
                Self::ArraySlice { value_work, .. }
                | Self::FromBits { value_work, .. }
                | Self::Zip { value_work, .. },
                _,
            ) => Some(*value_work),
            // Ordinary straight-line folding keeps its existing allowance
            // for the remaining operations on bounded operands.
            _ if !charge_all => None,
            (Self::ArrayRev { .. } | Self::ArrayUpdate { .. }, [array, ..]) => {
                Some(constant_work(array))
            }
            (Self::Gate, [_, value @ (IrValue::Tuple(_) | IrValue::Array(_))]) => {
                Some(constant_work(value))
            }
            (Self::Umulp { width } | Self::Smulp { width }, _) => {
                Some(1 + 2 * width.div_ceil(64).max(1))
            }
            _ => None,
        }
    }

    /// Evaluate the same checked operations at compile time. DSLX constexpr
    /// update and cast reject inputs for which hardware still has a value.
    pub(crate) fn evaluate(&self, args: &[IrValue]) -> Option<IrValue> {
        match *self {
            Self::ArrayUpdate { index_count } => {
                let mut indexed = &args[0];
                for index in args[1].as_elements().ok()?.iter().take(index_count) {
                    let values = indexed.as_elements().ok()?;
                    let i = ir_bits_to_usize_in_range(index.as_bits().ok()?, values.len())?;
                    indexed = &values[i];
                }
            }
            Self::CheckedCast {
                source_signed,
                target_signed,
                width,
            } if !cast_fits(args[0].as_bits().ok()?, source_signed, target_signed, width) => {
                return None;
            }
            _ => { /* The hardware result is also the constexpr result. */ }
        }
        let mut builder = FnBuilder::new("bx_builtin");
        let operands = args
            .iter()
            .enumerate()
            .map(|(i, value)| builder.param(&format!("arg{i}"), value.type_()))
            .collect::<Result<Vec<_>, _>>()
            .ok()?;
        let result = self.emit(&mut builder, &operands).ok()?;
        let function = builder.build(result).ok()?;
        match eval_fn(&function, args) {
            FnEvalResult::Success(result) => Some(result.value),
            FnEvalResult::Failure(_) => None,
        }
    }
}

/// Consume the most significant remaining bits first, mirroring the traversal
/// of `collect_bit_leaves`. Empty fields still need their own typed IR values.
fn unpack_bits<S: BuilderState>(
    builder: &mut Builder<S>,
    input: BValue,
    ty: &Type,
    remaining: &mut usize,
) -> Result<BValue, BuilderError> {
    match ty {
        Type::Bits(width) => {
            *remaining -= width;
            builder.bit_slice(input, *remaining, *width)
        }
        Type::Tuple(fields) => {
            let values = fields
                .iter()
                .map(|field| unpack_bits(builder, input, field, remaining))
                .collect::<Result<Vec<_>, _>>()?;
            builder.tuple(&values)
        }
        Type::Array(array) => {
            let values = (0..array.element_count)
                .map(|_| unpack_bits(builder, input, &array.element_type, remaining))
                .collect::<Result<Vec<_>, _>>()?;
            builder.array((*array.element_type).clone(), &values)
        }
        Type::Token => Err(BuilderError::InvalidOperation(
            "cannot unpack a token".into(),
        )),
    }
}

/// Visit packed fields most-significant first, including array index zero.
fn collect_bit_leaves<S: BuilderState>(
    builder: &mut Builder<S>,
    value: BValue,
    ty: &Type,
    leaves: &mut Vec<BValue>,
) -> Result<(), BuilderError> {
    match ty {
        Type::Bits(_) => leaves.push(value),
        Type::Tuple(fields) => {
            for (i, field) in fields.iter().enumerate() {
                if field.bit_count() != 0 {
                    let member = builder.tuple_index(value, i)?;
                    collect_bit_leaves(builder, member, field, leaves)?;
                }
            }
        }
        Type::Array(array) if array.element_type.bit_count() != 0 => {
            for i in 0..array.element_count {
                let index = builder.literal(IrValue::u32(i as u32))?;
                let element = builder.array_index(value, index)?;
                collect_bit_leaves(builder, element, &array.element_type, leaves)?;
            }
        }
        Type::Array(_) => { /* Zero-width elements contribute no bits. */ }
        Type::Token => return Err(BuilderError::InvalidOperation("cannot pack a token".into())),
    }
    Ok(())
}

/// Resize a bit pattern, choosing the extension independently of its BX type.
fn resize<S: BuilderState>(
    builder: &mut Builder<S>,
    arg: BValue,
    signed: bool,
    width: usize,
) -> Result<BValue, BuilderError> {
    let source_width = builder.get_type(arg)?.bit_count();
    if width == source_width {
        Ok(arg)
    } else if width < source_width {
        builder.bit_slice(arg, 0, width)
    } else if signed && source_width > 0 {
        builder.sign_extend(arg, width)
    } else {
        builder.zero_extend(arg, width)
    }
}

/// Read a checked array's IR layout for builtin expansion.
fn array_type<S: BuilderState>(
    builder: &Builder<S>,
    array: BValue,
) -> Result<ir::ArrayTypeData, BuilderError> {
    let Type::Array(ty) = builder.get_type(array)? else {
        return Err(BuilderError::InvalidOperation(
            "builtin requires an array".into(),
        ));
    };
    Ok(ty.clone())
}

/// Index each element once in declaration order.
fn array_elements<S: BuilderState>(
    builder: &mut Builder<S>,
    array: BValue,
) -> Result<Vec<BValue>, BuilderError> {
    (0..array_type(builder, array)?.element_count)
        .map(|i| {
            let index = builder.literal(IrValue::u32(i as u32))?;
            builder.array_index(array, index)
        })
        .collect()
}

/// Check representability without restricting either operand to machine width.
fn cast_fits(bits: &IrBits, source_signed: bool, target_signed: bool, width: usize) -> bool {
    let source_width = bits.get_bit_count();
    let negative = source_signed
        && source_width > 0
        && bits.get_bit(source_width - 1).expect("source sign bit");
    if negative && (!target_signed || width == 0) {
        return false;
    }
    let payload = width.saturating_sub(usize::from(target_signed));
    (payload..source_width).all(|i| bits.get_bit(i).expect("source bit") == negative)
}
