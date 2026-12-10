// SPDX-License-Identifier: Apache-2.0
//! SIMD across independent invocations of a pure bit-vector function.
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, condcodes::IntCC, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::Argument;
use std::collections::HashMap;

use xlsynth_pir::ir::{Binop as B, Fn, NaryOp as N, NodePayload as P, NodeRef, Type, Unop as U};

mod columns;
pub(super) type Batch = unsafe extern "C" fn(*const u32, *mut u32);

pub(super) fn width(f: &Fn, n: NodeRef) -> usize {
    match f.get_node(n).ty {
        Type::Bits(w) => w,
        _ => 0,
    }
}
/// Native vectors or a transposed circuit with one bit for each invocation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Quads,
    Pairs,
    Columns,
}

impl Mode {
    pub(super) fn minimum(self) -> usize {
        match self {
            Self::Columns => 32,
            Self::Pairs | Self::Quads => 4,
        }
    }
}

/// Validate the entire callee, including unused effects. A parameter used
/// solely by slices need not fit a lane. Concat results may span many lanes.
pub(super) fn choose(f: &Fn, count: usize, words: usize) -> Option<Mode> {
    let ret = f.ret_node_ref?;
    if matches!(f.get_node(ret).payload, P::Param | P::Nil) {
        return None;
    }
    let mut bits = 0;
    let mut narrow = 0;
    let mut work = 0;
    let mut nodes = 0;
    let mut column_cost = 0;
    let mut require_columns = false;
    let mut multiply = false;
    for n in f.node_refs() {
        let node = f.get_node(n);
        if matches!(node.payload, P::Nil | P::Param) {
            continue;
        }
        let w = width(f, n);
        if w == 0 || w > 4096 {
            return None;
        }
        nodes += 1;
        work += usize::from(!matches!(
            node.payload,
            P::Literal(..) | P::BitSlice { .. } | P::Nary(N::Concat, _) | P::ZeroExt { .. }
        ));
        narrow += usize::from(w == 1);
        column_cost += w;
        if n != ret || !matches!(node.payload, P::Nary(N::Concat, _)) {
            bits = bits.max(w)
        }
        match &node.payload {
            P::Literal(_)
            | P::SignExt { .. }
            | P::ZeroExt { .. }
            | P::Unop(..)
            | P::Binop(
                B::Add
                | B::Sub
                | B::Eq
                | B::Ne
                | B::Ult
                | B::Ule
                | B::Ugt
                | B::Uge
                | B::Slt
                | B::Sle
                | B::Sgt
                | B::Sge,
                _,
                _,
            ) => {}
            P::Nary(_, terms) if !terms.is_empty() => {}
            P::BitSlice { .. } => continue,
            P::Binop(B::Umul | B::Smul, _, _) => {
                multiply = true;
                column_cost += w * w;
            }
            P::Sel {
                selector,
                cases,
                default: None,
            } if width(f, *selector) == 1 && cases.len() == 2 => {}
            _ => return None,
        }
        require_columns |= matches!(node.payload, P::Unop(U::Reverse, _));
        for op in xlsynth_pir::ir_utils::operands(&node.payload) {
            bits = bits.max(width(f, op))
        }
    }
    // Moving the inputs and scattering the results costs more than a
    // handful of scalar operations. Leave small callees on the scalar path.
    // Count useful operations per word, ignoring wiring. These thresholds
    // affect profitability only. They are independent of the caller.
    if work < 12 || work < words * 3 {
        return None;
    }
    // Keep bit expansion bounded for wide arithmetic, particularly products.
    let columns = bits > 64 || require_columns || (multiply && bits > 32);
    if count >= 64 && (columns || narrow * 2 >= nodes) && column_cost <= 100_000 {
        Some(Mode::Columns)
    } else if columns {
        None
    } else if bits > 32 {
        Some(Mode::Pairs)
    } else {
        Some(Mode::Quads)
    }
}

fn mask(w: usize) -> u64 {
    u64::MAX >> (64 - w)
}

/// Sign-extend the low w bits of each lane to the native lane width.
fn signed(b: &mut FunctionBuilder<'_>, value: Value, w: usize, lane: usize) -> Value {
    let shift = (lane - w) as i64;
    if shift == 0 {
        return value;
    }
    let x = b.ins().ishl_imm(value, shift);
    b.ins().sshr_imm(x, shift)
}

/// SIMD lanes have a zero-extended invariant even for non-native bit widths.
fn emit(
    f: &Fn,
    args: &[Argument],
    mode: Mode,
    b: &mut FunctionBuilder<'_>,
    input: Value,
    output: Value,
) {
    let ret = f.ret_node_ref.expect("eligible batch has a return value");
    let mut values = HashMap::new();
    let mut bases = HashMap::new();
    let (ty, lane) = if mode == Mode::Pairs {
        (types::I64X2, 64usize)
    } else {
        (types::I32X4, 32usize)
    };
    let constant = |b: &mut FunctionBuilder<'_>, value: u64| {
        let bytes = value.to_le_bytes()[..lane / 8].repeat(128 / lane);
        let c = b.func.dfg.constants.insert(bytes.into());
        b.ins().vconst(ty, c)
    };
    let trim = |b: &mut FunctionBuilder<'_>, a: Value, w: usize| {
        if w == lane {
            return a;
        }
        let m = constant(b, mask(w));
        b.ins().band(a, m)
    };
    let zero = constant(b, 0);
    let load = |b: &mut FunctionBuilder<'_>, i: usize| {
        b.ins().load(ty, MemFlags::new(), input, (i * 16) as i32)
    };
    for a in args {
        let n = f.params[a.index];
        let base = a.word * (64 / lane);
        bases.insert(n, base);
        if width(f, n) <= lane {
            values.insert(n, load(b, base));
        }
    }
    for n in xlsynth_pir::ir_eval::evaluation_order(f) {
        let node = f.get_node(n);
        if matches!(node.payload, P::Nil | P::Param)
            || (n == ret && matches!(node.payload, P::Nary(N::Concat, _)))
        {
            continue;
        }
        let w = width(f, n);
        let v = |arg: &NodeRef| values[arg];
        let value = match &node.payload {
            P::Literal(l) => constant(b, l.as_bits().unwrap().limbs()[0]),
            P::BitSlice { arg, start, .. } => {
                let shift = start % lane;
                let mut x = if let Some(&base) = bases.get(arg) {
                    load(b, base + start / lane)
                } else {
                    v(arg)
                };
                if shift != 0 {
                    x = b.ins().ushr_imm(x, shift as i64);
                    if shift + w > lane {
                        let hi = load(b, bases[arg] + start / lane + 1);
                        let hi = b.ins().ishl_imm(hi, (lane - shift) as i64);
                        x = b.ins().bor(x, hi);
                    }
                }
                trim(b, x, w)
            }
            P::ZeroExt { arg, .. } | P::Unop(U::Identity, arg) => v(arg),
            P::SignExt { arg, .. } => {
                let x = signed(b, v(arg), width(f, *arg), lane);
                trim(b, x, w)
            }
            P::Unop(U::XorReduce, arg) => {
                let mut a = v(arg);
                let mut shift = 1;
                while shift < width(f, *arg) {
                    let upper = b.ins().ushr_imm(a, shift as i64);
                    a = b.ins().bxor(a, upper);
                    shift *= 2;
                }
                trim(b, a, 1)
            }
            P::Unop(U::Not, arg) => {
                let m = constant(b, mask(w));
                b.ins().bxor(v(arg), m)
            }
            P::Unop(U::Neg, arg) => {
                let a = b.ins().isub(zero, v(arg));
                trim(b, a, w)
            }
            P::Unop(op @ (U::OrReduce | U::AndReduce), arg) => {
                let a = if *op == U::OrReduce {
                    b.ins().icmp(IntCC::NotEqual, v(arg), zero)
                } else {
                    let m = constant(b, mask(width(f, *arg)));
                    b.ins().icmp(IntCC::Equal, v(arg), m)
                };
                trim(b, a, 1)
            }
            P::Binop(op, l, r) => {
                let (l, r) = if matches!(op, B::Smul | B::Slt | B::Sle | B::Sgt | B::Sge) {
                    (
                        signed(b, v(l), width(f, *l), lane),
                        signed(b, v(r), width(f, *r), lane),
                    )
                } else {
                    (v(l), v(r))
                };
                let a = match op {
                    B::Add => b.ins().iadd(l, r),
                    B::Sub => b.ins().isub(l, r),
                    B::Umul | B::Smul => b.ins().imul(l, r),
                    _ => {
                        let cc = match op {
                            B::Eq => IntCC::Equal,
                            B::Ne => IntCC::NotEqual,
                            B::Slt => IntCC::SignedLessThan,
                            B::Sle => IntCC::SignedLessThanOrEqual,
                            B::Sgt => IntCC::SignedGreaterThan,
                            B::Sge => IntCC::SignedGreaterThanOrEqual,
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
    let fields = match &f.get_node(ret).payload {
        P::Nary(N::Concat, fields) => fields.as_slice(),
        _ => std::slice::from_ref(&ret),
    };
    let mut accum = zero;
    let mut offset = 0;
    for field in fields.iter().rev() {
        let shift = offset % lane;
        let word = values[field];
        let shifted = if shift == 0 {
            word
        } else {
            b.ins().ishl_imm(word, shift as i64)
        };
        accum = b.ins().bor(accum, shifted);
        let w = width(f, *field);
        if shift + w >= lane {
            b.ins()
                .store(MemFlags::new(), accum, output, (offset / lane * 16) as i32);
            accum = if shift + w == lane {
                zero
            } else {
                b.ins().ushr_imm(word, (lane - shift) as i64)
            };
        }
        offset += w;
    }
    if offset % lane != 0 {
        b.ins()
            .store(MemFlags::new(), accum, output, (offset / lane * 16) as i32);
    }
    assert_eq!(offset, width(f, ret));
    b.ins().return_(&[]);
}

/// Compile one of the supported lane layouts. Keep its code alongside the
/// block.
pub(super) fn compile(f: &Fn, args: &[Argument], mode: Mode) -> Option<(Batch, JITModule)> {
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
    if mode == Mode::Columns {
        columns::emit(f, args, &mut b, x, y)
    } else {
        emit(f, args, mode, &mut b, x, y)
    };
    b.finalize();
    m.define_function(entry, &mut c).ok()?;
    m.finalize_definitions().ok()?;
    let ptr = m.get_finalized_function(entry);
    // SAFETY: The native signature is two pointers and no results. Kernel
    // owns this JITModule throughout all calls.
    Some((unsafe { std::mem::transmute::<*const u8, Batch>(ptr) }, m))
}
