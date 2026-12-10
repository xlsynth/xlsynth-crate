// SPDX-License-Identifier: Apache-2.0
//! SIMD across independent invocations of a pure bit-vector function.

mod columns;

use std::collections::HashMap;

use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlags, Value, condcodes::IntCC, types};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};
use xlsynth_pir::ir::{Binop, Fn, NaryOp, NodePayload as P, NodeRef, Type, Unop};

use super::Argument;
use crate::{PlannedFunction, comparison};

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
pub(super) fn choose(callee: &PlannedFunction<'_>, count: usize, words: usize) -> Option<Mode> {
    let f = callee.function;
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
    for &n in &callee.order {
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
            P::Literal(..) | P::BitSlice { .. } | P::Nary(NaryOp::Concat, _) | P::ZeroExt { .. }
        ));
        narrow += usize::from(w == 1);
        column_cost += w;
        if n != ret || !matches!(node.payload, P::Nary(NaryOp::Concat, _)) {
            bits = bits.max(w)
        }
        let supported = match &node.payload {
            P::BitSlice { .. } => continue, // A slice can read part of a wide parameter.
            P::Literal(_) | P::SignExt { .. } | P::ZeroExt { .. } | P::Unop(..) => true,
            P::Binop(Binop::Umul | Binop::Smul, _, _) => {
                multiply = true;
                column_cost += w * w;
                true
            }
            P::Binop(op, _, _) => {
                matches!(op, Binop::Add | Binop::Sub) || comparison(*op).is_some()
            }
            P::Nary(_, terms) => !terms.is_empty(),
            P::Sel {
                selector,
                cases,
                default: None,
            } => width(f, *selector) == 1 && cases.len() == 2,
            _ => false,
        };
        if !supported {
            return None;
        }
        require_columns |= matches!(node.payload, P::Unop(Unop::Reverse, _));
        for op in xlsynth_pir::ir_utils::operands(&node.payload) {
            bits = bits.max(width(f, op))
        }
    }
    // Amortize packing over at least three non-wiring operations per word.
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
    callee: &PlannedFunction<'_>,
    args: &[Argument],
    mode: Mode,
    b: &mut FunctionBuilder<'_>,
    input: Value,
    output: Value,
) {
    let f = callee.function;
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
    for &n in &callee.order {
        let node = f.get_node(n);
        if matches!(node.payload, P::Nil | P::Param)
            || (n == ret && matches!(node.payload, P::Nary(NaryOp::Concat, _)))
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
            P::ZeroExt { arg, .. } | P::Unop(Unop::Identity, arg) => v(arg),
            P::SignExt { arg, .. } => {
                let x = signed(b, v(arg), width(f, *arg), lane);
                trim(b, x, w)
            }
            P::Unop(Unop::XorReduce, arg) => {
                let mut a = v(arg);
                let mut shift = 1;
                while shift < width(f, *arg) {
                    let upper = b.ins().ushr_imm(a, shift as i64);
                    a = b.ins().bxor(a, upper);
                    shift *= 2;
                }
                trim(b, a, 1)
            }
            P::Unop(Unop::Not, arg) => {
                let m = constant(b, mask(w));
                b.ins().bxor(v(arg), m)
            }
            P::Unop(Unop::Neg, arg) => {
                let a = b.ins().isub(zero, v(arg));
                trim(b, a, w)
            }
            P::Unop(op @ (Unop::OrReduce | Unop::AndReduce), arg) => {
                let a = if *op == Unop::OrReduce {
                    b.ins().icmp(IntCC::NotEqual, v(arg), zero)
                } else {
                    let m = constant(b, mask(width(f, *arg)));
                    b.ins().icmp(IntCC::Equal, v(arg), m)
                };
                trim(b, a, 1)
            }
            P::Binop(op, l, r) => {
                let (l, r) = if matches!(
                    op,
                    Binop::Smul | Binop::Slt | Binop::Sle | Binop::Sgt | Binop::Sge
                ) {
                    (
                        signed(b, v(l), width(f, *l), lane),
                        signed(b, v(r), width(f, *r), lane),
                    )
                } else {
                    (v(l), v(r))
                };
                let a = match op {
                    Binop::Add => b.ins().iadd(l, r),
                    Binop::Sub => b.ins().isub(l, r),
                    Binop::Umul | Binop::Smul => b.ins().imul(l, r),
                    _ => b
                        .ins()
                        .icmp(comparison(*op).expect("checked SIMD comparison"), l, r),
                };
                trim(b, a, w)
            }
            P::Nary(op, terms) => {
                let mut value = v(&terms[0]);
                for next in terms.iter().skip(1) {
                    let rhs = v(next);
                    value = match op {
                        NaryOp::Concat => {
                            let a = b.ins().ishl_imm(value, width(f, *next) as i64);
                            b.ins().bor(a, rhs)
                        }
                        NaryOp::And | NaryOp::Nand => b.ins().band(value, rhs),
                        NaryOp::Or | NaryOp::Nor => b.ins().bor(value, rhs),
                        NaryOp::Xor => b.ins().bxor(value, rhs),
                    };
                }
                if matches!(op, NaryOp::Nand | NaryOp::Nor) {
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
        P::Nary(NaryOp::Concat, fields) => fields.as_slice(),
        _ => std::slice::from_ref(&ret),
    };
    // Pack the return from low to high. A field fits in one lane but may
    // straddle two output lanes. The runner reads full, zero-padded words.
    let mut packed = vec![zero; width(f, ret).next_multiple_of(64) / lane];
    let mut offset = 0;
    for field in fields.iter().rev() {
        let (i, shift) = (offset / lane, offset % lane);
        let word = values[field];
        let w = width(f, *field);
        if shift == 0 {
            packed[i] = word;
        } else {
            let low = b.ins().ishl_imm(word, shift as i64);
            packed[i] = b.ins().bor(packed[i], low);
            if shift + w > lane {
                packed[i + 1] = b.ins().ushr_imm(word, (lane - shift) as i64);
            }
        }
        offset += w;
    }
    for (i, word) in packed.into_iter().enumerate() {
        b.ins()
            .store(MemFlags::new(), word, output, (i * 16) as i32);
    }
    b.ins().return_(&[]);
}

/// Define the vector function in the same module as its caller. Failure to
/// lower a candidate leaves the scalar calls in place.
pub(super) fn compile(
    module: &mut JITModule,
    callee: &PlannedFunction<'_>,
    args: &[Argument],
    mode: Mode,
) -> Option<FuncId> {
    let mut context = module.make_context();
    let pointer = module.target_config().pointer_type();
    context
        .func
        .signature
        .params
        .extend([AbiParam::new(pointer); 2]);
    let id = module
        .declare_anonymous_function(&context.func.signature)
        .ok()?;
    let mut builder_context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut context.func, &mut builder_context);
    let block = b.create_block();
    b.append_block_params_for_function_params(block);
    b.switch_to_block(block);
    b.seal_block(block);
    let input = b.block_params(block)[0];
    let output = b.block_params(block)[1];
    match mode {
        Mode::Columns => columns::emit(callee, args, &mut b, input, output),
        Mode::Pairs | Mode::Quads => emit(callee, args, mode, &mut b, input, output),
    }
    b.finalize();
    module.define_function(id, &mut context).ok()?;
    Some(id)
}
