// SPDX-License-Identifier: Apache-2.0

//! Native arithmetic for standard-library binary32 and binary64 APFloat values.

use cranelift_codegen::ir::condcodes::FloatCC;
use cranelift_codegen::ir::{InstBuilder, MemFlags, Type as ClifType, Value, types};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{self, Type};

use crate::{NativeValueLayout, ScalarLayout, mask_value, resize_unsigned};

/// Preserve the sign when flushing input and output subnormals to zero.
pub(crate) fn flush(builder: &mut FunctionBuilder<'_>, x: Value) -> Value {
    let (min, zero) = match builder.func.dfg.value_type(x) {
        types::F32 => (
            builder.ins().f32const(f32::MIN_POSITIVE),
            builder.ins().f32const(0.0),
        ),
        types::F64 => (
            builder.ins().f64const(f64::MIN_POSITIVE),
            builder.ins().f64const(0.0),
        ),
        _ => unreachable!("expected a native float"),
    };
    let magnitude = builder.ins().fabs(x);
    let tiny = builder.ins().fcmp(FloatCC::LessThan, magnitude, min);
    let signed_zero = builder.ins().fcopysign(zero, x);
    builder.ins().select(tiny, signed_zero, x)
}

/// APFloat emits a positive quiet NaN with no payload, including for invalid
/// operations.
pub(crate) fn canonicalize_nan(builder: &mut FunctionBuilder<'_>, x: Value) -> Value {
    let nan = match builder.func.dfg.value_type(x) {
        types::F32 => builder.ins().f32const(f32::from_bits(0x7fc0_0000)),
        types::F64 => builder
            .ins()
            .f64const(f64::from_bits(0x7ff8_0000_0000_0000)),
        _ => unreachable!("expected a native float"),
    };
    let unordered = builder.ins().fcmp(FloatCC::Unordered, x, x);
    builder.ins().select(unordered, nan, x)
}

pub(crate) fn finish(builder: &mut FunctionBuilder<'_>, x: Value) -> Value {
    let result = flush(builder, x);
    canonicalize_nan(builder, result)
}

/// Apply the standard library's denormal and NaN conventions locally to each
/// operation.
pub(crate) fn binary(builder: &mut FunctionBuilder<'_>, op: &str, lhs: Value, rhs: Value) -> Value {
    let lhs = flush(builder, lhs);
    let rhs = flush(builder, rhs);
    let result = match op {
        "add" => builder.ins().fadd(lhs, rhs),
        "sub" => builder.ins().fsub(lhs, rhs),
        "mul" => builder.ins().fmul(lhs, rhs),
        _ => unreachable!("expected add, sub or mul"),
    };
    finish(builder, result)
}

/// One recognized stdlib function with an exact binary floating-point
/// signature.
#[derive(Clone, Copy)]
pub(super) struct Operation {
    op: &'static str,
    ty: ClifType,
}

pub(super) fn operation(function: &ir::Fn) -> Option<Operation> {
    let (op, ty) = match function.name.as_str() {
        "__float32__add__0" | "__apfloat__add__8_23_0" => ("add", types::F32),
        "__float32__sub__0" | "__apfloat__sub__8_23_0" => ("sub", types::F32),
        "__float32__mul" | "__apfloat__mul__8_23" => ("mul", types::F32),
        "__float64__add__0" | "__apfloat__add__11_52_0" => ("add", types::F64),
        "__float64__sub__0" | "__apfloat__sub__11_52_0" => ("sub", types::F64),
        "__float64__mul" | "__apfloat__mul__11_52" => ("mul", types::F64),
        _ => return None,
    };
    let Type::Tuple(fields) = &function.ret_ty else {
        return None;
    };
    let (exp, fraction) = if ty == types::F32 { (8, 23) } else { (11, 52) };
    (fields
        .iter()
        .map(Box::as_ref)
        .eq([&Type::Bits(1), &Type::Bits(exp), &Type::Bits(fraction)])
        && function.params.len() == 2
        && function
            .param_nodes()
            .all(|param| param.ty == function.ret_ty))
    .then_some(Operation { op, ty })
}

impl Operation {
    /// Pack the three fields of each APFloat tuple into a native register,
    /// then unpack the result into the compiler's C-compatible tuple layout.
    pub(super) fn lower(
        self,
        builder: &mut FunctionBuilder<'_>,
        layout: &NativeValueLayout,
        pointer_type: ClifType,
        inputs: Value,
        output: Value,
    ) {
        let NativeValueLayout::Tuple { fields, .. } = layout else {
            unreachable!()
        };
        let packed = ScalarLayout {
            bit_count: self.ty.bits() as usize,
            byte_count: self.ty.bytes() as usize,
        };
        let parts = || {
            fields.iter().map(|field| {
                let NativeValueLayout::Scalar(layout) = *field.layout else {
                    unreachable!()
                };
                (layout, field.offset as i32)
            })
        };
        let [lhs, rhs] = [0, pointer_type.bytes() as i32].map(|offset| {
            let pointer = builder
                .ins()
                .load(pointer_type, MemFlags::new(), inputs, offset);
            let mut bits = builder.ins().iconst(packed.clif_type(), 0);
            for (field, offset) in parts() {
                let raw = builder
                    .ins()
                    .load(field.clif_type(), MemFlags::new(), pointer, offset);
                let masked = mask_value(builder, raw, field);
                let value = resize_unsigned(builder, masked, field, packed);
                bits = builder.ins().ishl_imm(bits, field.bit_count as i64);
                bits = builder.ins().bor(bits, value);
            }
            builder.ins().bitcast(self.ty, MemFlags::new(), bits)
        });
        let result = binary(builder, self.op, lhs, rhs);
        let mut bits = builder
            .ins()
            .bitcast(packed.clif_type(), MemFlags::new(), result);
        for (field, offset) in parts().rev() {
            let raw = resize_unsigned(builder, bits, packed, field);
            let value = mask_value(builder, raw, field);
            builder.ins().store(MemFlags::new(), value, output, offset);
            bits = builder.ins().ushr_imm(bits, field.bit_count as i64);
        }
        let success = builder.ins().iconst(types::I32, 0);
        builder.ins().return_(&[success]);
    }
}
