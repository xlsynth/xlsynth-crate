// SPDX-License-Identifier: Apache-2.0
//! SIMD across independent invocations of a pure bit-vector function.
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, condcodes::IntCC, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use std::collections::HashMap;

use xlsynth_pir::ir::{Binop as B, Fn, NaryOp as N, NodePayload as P, NodeRef, Type, Unop as U};

#[path = "columns.rs"]
mod columns;
pub(super) type Batch = unsafe extern "C" fn(*const u32, *mut u32);

pub(super) fn width(f: &Fn, n: NodeRef) -> usize {
    match f.get_node(n).ty {
        Type::Bits(w) => w,
        _ => 0,
    }
}
fn mask(w: usize) -> u32 {
    u32::MAX >> (32 - w)
}
fn constant(b: &mut FunctionBuilder<'_>, n: u32) -> Value {
    let bytes = n.to_le_bytes().repeat(4);
    let c = b.func.dfg.constants.insert(bytes.into());
    b.ins().vconst(types::I32X4, c)
}
fn trim(b: &mut FunctionBuilder<'_>, a: Value, w: usize) -> Value {
    if w == 32 {
        return a;
    }
    let m = constant(b, mask(w));
    b.ins().band(a, m)
}

/// Restrict the lowering to whole-limb returns and subword intermediate nodes.
pub(super) fn eligible(f: &Fn) -> bool {
    let ret = f.ret_node_ref.unwrap();
    if !matches!(f.get_node(ret).payload, P::Nary(N::Concat, _)) {
        return false;
    }
    let x = f.params[1];
    for n in f.node_refs() {
        let node = f.get_node(n);
        if matches!(node.payload, P::Param | P::Nil) || n == ret {
            continue;
        }
        if !(1..=32).contains(&width(f, n)) {
            return false;
        }
        if !matches!(
            node.payload,
            P::Literal(_)
                | P::BitSlice { .. }
                | P::SignExt { .. }
                | P::ZeroExt { .. }
                | P::Nary(..)
                | P::Binop(
                    B::Umul | B::Add | B::Sub | B::Eq | B::Ne | B::Ult | B::Ule | B::Ugt | B::Uge,
                    _,
                    _
                )
                | P::Unop(
                    U::Identity | U::Neg | U::Not | U::AndReduce | U::OrReduce,
                    _
                )
                | P::Sel { .. }
        ) {
            return false;
        }
        if let P::Sel {
            selector,
            cases,
            default,
        } = &node.payload
        {
            if width(f, *selector) != 1 || cases.len() != 2 || default.is_some() {
                return false;
            }
        }
        if let P::BitSlice { arg, start, width } = node.payload {
            if arg == x && (start % 32 + width) > 32 {
                return false;
            }
        }
    }
    for n in f.node_refs() {
        let node = f.get_node(n);
        for op in xlsynth_pir::ir_utils::operands(&node.payload) {
            if op == ret
                || op == f.params[0]
                || (op == x && !matches!(node.payload, P::BitSlice { .. }))
            {
                return false;
            }
        }
    }
    true
}

/// One SIMD lane represents one call. Keep every narrow result zero-extended.
fn emit(f: &Fn, b: &mut FunctionBuilder<'_>, input: Value, output: Value) {
    let ret = f.ret_node_ref.unwrap();
    let mut values = HashMap::new();
    let zero = constant(b, 0);
    for n in xlsynth_pir::ir_eval::evaluation_order(f) {
        let node = f.get_node(n);
        if n == ret || matches!(node.payload, P::Nil | P::Param) {
            continue;
        }
        let w = width(f, n);
        let v = |arg: &NodeRef| values[arg];
        let value = match &node.payload {
            P::Literal(l) => constant(b, l.as_bits().unwrap().limbs()[0] as u32),
            P::BitSlice { arg, start, .. } => {
                let a = if *arg == f.params[1] {
                    b.ins().load(
                        types::I32X4,
                        MemFlags::new(),
                        input,
                        (start / 32 * 16) as i32,
                    )
                } else {
                    v(arg)
                };
                let a = if start % 32 == 0 {
                    a
                } else {
                    b.ins().ushr_imm(a, (start % 32) as i64)
                };
                trim(b, a, w)
            }
            P::ZeroExt { arg, .. } | P::Unop(U::Identity, arg) => v(arg),
            P::SignExt { arg, .. } => {
                let d = 32 - width(f, *arg);
                let a = if d == 31 {
                    b.ins().isub(zero, v(arg))
                } else {
                    let t = b.ins().ishl_imm(v(arg), d as i64);
                    b.ins().sshr_imm(t, d as i64)
                };
                trim(b, a, w)
            }
            P::Unop(U::Not, arg) => {
                let m = constant(b, mask(w));
                b.ins().bxor(v(arg), m)
            }
            P::Unop(U::Neg, arg) => {
                let a = b.ins().isub(zero, v(arg));
                trim(b, a, w)
            }
            P::Unop(op, arg) => {
                let a = if *op == U::OrReduce {
                    b.ins().icmp(IntCC::NotEqual, v(arg), zero)
                } else {
                    let m = constant(b, mask(width(f, *arg)));
                    b.ins().icmp(IntCC::Equal, v(arg), m)
                };
                trim(b, a, 1)
            }
            P::Binop(op, l, r) => {
                let (l, r) = (v(l), v(r));
                let a = match op {
                    B::Add => b.ins().iadd(l, r),
                    B::Sub => b.ins().isub(l, r),
                    B::Umul => b.ins().imul(l, r),
                    _ => {
                        let cc = match op {
                            B::Eq => IntCC::Equal,
                            B::Ne => IntCC::NotEqual,
                            B::Ult => IntCC::UnsignedLessThan,
                            B::Ule => IntCC::UnsignedLessThanOrEqual,
                            B::Ugt => IntCC::UnsignedGreaterThan,
                            B::Uge => IntCC::UnsignedGreaterThanOrEqual,
                            _ => unreachable!(),
                        };
                        b.ins().icmp(cc, l, r)
                    }
                };
                trim(b, a, w)
            }
            P::Nary(op, terms) => {
                let mut value = v(&terms[0]);
                for next in terms.iter().skip(1) {
                    let rhs = v(next);
                    value = match op {
                        N::Concat => {
                            let a = b.ins().ishl_imm(value, width(f, *next) as i64);
                            b.ins().bor(a, rhs)
                        }
                        N::And | N::Nand => b.ins().band(value, rhs),
                        N::Or | N::Nor => b.ins().bor(value, rhs),
                        N::Xor => b.ins().bxor(value, rhs),
                    };
                }
                if matches!(op, N::Nand | N::Nor) {
                    let m = constant(b, mask(w));
                    value = b.ins().bxor(value, m)
                }
                value
            }
            P::Sel {
                selector, cases, ..
            } => {
                let m = b.ins().isub(zero, v(selector));
                b.ins().bitselect(m, v(&cases[1]), v(&cases[0]))
            }
            _ => unreachable!(),
        };
        values.insert(n, value);
    }
    let P::Nary(N::Concat, fields) = &f.get_node(ret).payload else {
        unreachable!()
    };
    let mut accum = zero;
    let mut offset = 0;
    for field in fields.iter().rev() {
        let shift = offset % 32;
        let word = values[field];
        let shifted = if shift == 0 {
            word
        } else {
            b.ins().ishl_imm(word, shift as i64)
        };
        accum = b.ins().bor(accum, shifted);
        let w = width(f, *field);
        if shift + w >= 32 {
            b.ins()
                .store(MemFlags::new(), accum, output, (offset / 32 * 16) as i32);
            accum = if shift + w == 32 {
                zero
            } else {
                b.ins().ushr_imm(word, (32 - shift) as i64)
            };
        }
        offset += w;
    }
    assert_eq!(offset, width(f, ret));
    b.ins().return_(&[]);
}

/// Compile one of the two supported lane layouts. Keep its code alongside the
/// block.
pub(super) fn compile(f: &Fn, bits: bool) -> Option<(Batch, JITModule)> {
    let mut m = JITModule::new(
        JITBuilder::with_flags(&[("opt_level", "speed")], default_libcall_names()).ok()?,
    );
    let mut c = m.make_context();
    let ty = m.target_config().pointer_type();
    c.func.signature.params.extend([AbiParam::new(ty); 2]);
    let entry = m
        .declare_function("batch", Linkage::Local, &c.func.signature)
        .ok()?;
    let mut fc = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut c.func, &mut fc);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    b.seal_block(block);
    let (x, y) = (b.block_params(block)[0], b.block_params(block)[1]);
    if bits {
        columns::emit(f, &mut b, x, y)
    } else {
        emit(f, &mut b, x, y)
    };
    b.finalize();
    m.define_function(entry, &mut c).ok()?;
    m.finalize_definitions().ok()?;
    let ptr = m.get_finalized_function(entry);
    // SAFETY: The native signature is two pointers and no results. QueueCode
    // owns this JITModule throughout all calls.
    Some((unsafe { std::mem::transmute::<*const u8, Batch>(ptr) }, m))
}
