// SPDX-License-Identifier: Apache-2.0
//! Evaluate a Boolean circuit on 64 independent inputs with one bit per call.
use std::collections::HashMap;

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value, condcodes::IntCC, types};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{Binop, NaryOp, NodePayload as P, NodeRef, Unop};

use crate::{PlannedFunction, comparison};

/// One Cranelift value per bit position, least significant bit first.
type Word = Vec<Value>;

/// Add two equally wide words, dropping the final carry.
fn sum(b: &mut FunctionBuilder<'_>, lhs: &[Value], rhs: &[Value], mut carry: Value) -> Word {
    debug_assert_eq!(lhs.len(), rhs.len());
    // Bit i in every column belongs to call i. A native integer add
    // would carry into a neighboring call. Propagate each carry to the
    // same lane in the next column instead.
    let mut out = Vec::with_capacity(lhs.len());
    for (&x, &y) in lhs.iter().zip(rhs) {
        let propagate = b.ins().bxor(x, y);
        out.push(b.ins().bxor(propagate, carry));
        if out.len() < lhs.len() {
            let generate = b.ins().band(x, y);
            let pass = b.ins().band(propagate, carry);
            carry = b.ins().bor(generate, pass);
        }
    }
    out
}

fn resize(bits: &[Value], width: usize, signed: bool, zero: Value) -> Word {
    let fill = if signed { bits[bits.len() - 1] } else { zero };
    let mut word = bits.to_vec();
    word.resize(width, fill);
    word
}

fn invert(b: &mut FunctionBuilder<'_>, v: &[Value]) -> Word {
    v.iter().map(|x| b.ins().bnot(*x)).collect()
}

/// Scan from low to high. The last differing bit determines the result.
/// Starting with all ones includes equality.
fn less(b: &mut FunctionBuilder<'_>, l: &[Value], r: &[Value], mut lt: Value) -> Value {
    for (&a, &d) in l.iter().zip(r) {
        let diff = b.ins().bxor(a, d);
        // Where the bits differ, lhs is smaller exactly when rhs is 1.
        // Equal bits leave the comparison of lower bits intact.
        lt = b.ins().bitselect(diff, d, lt);
    }
    lt
}

/// Slices, concatenation and sign extension become references to existing
/// wires.
pub(super) fn emit(
    callee: &PlannedFunction<'_>,
    b: &mut FunctionBuilder<'_>,
    input: Value,
    output: Value,
) {
    let f = callee.graph.unfused_function().expect("eligible map body");
    let mut values: HashMap<NodeRef, Word> = HashMap::new();
    // Broadcast one PIR bit to every lane. A one in all 64 calls is
    // the all-ones mask, so it also supplies the +1 in two's complement.
    let z = b.ins().iconst(types::I64, 0);
    let o = b.ins().iconst(types::I64, -1);
    {
        let n = f.params[0];
        values.insert(
            n,
            (0..f.get_node_ty(n).bit_count())
                .map(|i| {
                    b.ins()
                        .load(types::I64, MemFlags::new(), input, (i * 8) as i32)
                })
                .collect(),
        );
    }
    for &op in &callee.order {
        let n = callee.graph.pir_node_ref(op).expect("unfused map body");
        let node = f.get_node(n);
        let w = node.ty.bit_count();
        let v = |arg: &NodeRef| values[arg].as_slice();
        let value = match &node.payload {
            P::Nil | P::Param => continue,
            P::Literal(l) => {
                let words = l.as_bits().unwrap().limbs();
                (0..w)
                    .map(|i| {
                        if (words[i / 64] >> (i % 64)) & 1 == 0 {
                            z
                        } else {
                            o
                        }
                    })
                    .collect()
            }
            P::BitSlice { arg, start, .. } => v(arg)[*start..*start + w].to_vec(),
            P::Unop(Unop::Reverse, arg) => v(arg).iter().rev().copied().collect(),
            P::Unop(Unop::XorReduce, arg) => {
                vec![v(arg).iter().fold(z, |acc, &bit| b.ins().bxor(acc, bit))]
            }
            P::SignExt { arg, .. } => resize(v(arg), w, true, z),
            P::ZeroExt { arg, .. } => resize(v(arg), w, false, z),
            P::Unop(Unop::Identity, arg) => v(arg).to_vec(),
            P::Unop(Unop::Not, arg) => invert(b, v(arg)),
            P::Unop(Unop::Neg, arg) => {
                let rhs = invert(b, v(arg));
                sum(b, &vec![z; w], &rhs, o)
            }
            P::Unop(op @ (Unop::OrReduce | Unop::AndReduce), arg) => {
                let a = if *op == Unop::OrReduce {
                    v(arg).iter().fold(z, |a, &x| b.ins().bor(a, x))
                } else {
                    v(arg).iter().fold(o, |a, &x| b.ins().band(a, x))
                };
                vec![a]
            }
            P::Binop(op, l, r) => {
                let (l, r) = (v(l), v(r));
                match op {
                    Binop::Add => sum(b, l, r, z),
                    Binop::Sub => {
                        let rhs = invert(b, r);
                        sum(b, l, &rhs, o)
                    }
                    Binop::Umul | Binop::Smul => {
                        // Only the low w bits of the product survive. Once both
                        // operands have been extended or truncated to w bits,
                        // signed and unsigned products agree modulo 2^w.
                        let signed = *op == Binop::Smul;
                        let l = resize(l, w, signed, z);
                        let r = resize(r, w, signed, z);
                        let mut accum = vec![z; w];
                        for (i, &a) in l.iter().enumerate() {
                            let mut row = vec![z; i];
                            row.extend(r.iter().take(w - i).map(|&x| b.ins().band(a, x)));
                            accum = sum(b, &accum, &row, z);
                        }
                        accum
                    }
                    Binop::Eq | Binop::Ne => {
                        let neq = l.iter().zip(r).fold(z, |acc, (&a, &d)| {
                            let neq = b.ins().bxor(a, d);
                            b.ins().bor(acc, neq)
                        });
                        vec![if *op == Binop::Eq {
                            b.ins().bnot(neq)
                        } else {
                            neq
                        }]
                    }
                    _ => {
                        // Use the same low-to-high scan for all orderings.
                        // Swap operands for > and >=. The initial result only
                        // survives in lanes where every bit compared equal.
                        let cc = comparison(*op).expect("validated comparison");
                        let (l, r) = if cc.unsigned().without_equal() == IntCC::UnsignedGreaterThan
                        {
                            (r, l)
                        } else {
                            (l, r)
                        };
                        let init = if cc == cc.without_equal() { z } else { o };
                        let mut result = less(b, l, r, init);
                        if cc != cc.unsigned() {
                            // Opposite signs reverse unsigned ordering.
                            let signs = b.ins().bxor(l[l.len() - 1], r[r.len() - 1]);
                            result = b.ins().bxor(result, signs);
                        }
                        vec![result]
                    }
                }
            }
            P::Nary(NaryOp::Concat, terms) => terms
                .iter()
                .rev()
                .flat_map(|n| v(n).iter().copied())
                .collect(),
            P::Nary(op, terms) => {
                let mut word = v(&terms[0]).to_vec();
                for next in terms.iter().skip(1) {
                    for (a, &rhs) in word.iter_mut().zip(v(next)) {
                        *a = match op {
                            NaryOp::And | NaryOp::Nand => b.ins().band(*a, rhs),
                            NaryOp::Or | NaryOp::Nor => b.ins().bor(*a, rhs),
                            NaryOp::Xor => b.ins().bxor(*a, rhs),
                            _ => unreachable!(),
                        };
                    }
                }
                if matches!(op, NaryOp::Nand | NaryOp::Nor) {
                    word = invert(b, &word)
                }
                word
            }
            P::Sel {
                selector, cases, ..
            } => {
                // One selector bit per call lets different lanes take
                // different cases in the same bitselect.
                let m = v(selector)[0];
                v(&cases[0])
                    .iter()
                    .zip(v(&cases[1]))
                    .map(|(&l, &r)| b.ins().bitselect(m, r, l))
                    .collect()
            }
            _ => unreachable!(),
        };
        assert_eq!(value.len(), w);
        values.insert(n, value);
    }
    let ret = f.ret_node_ref.expect("eligible batch has a return value");
    for (i, &val) in values[&ret].iter().enumerate() {
        b.ins().store(MemFlags::new(), val, output, (i * 8) as i32);
    }
    let w = f.get_node_ty(ret).bit_count();
    // run() transposes complete tiles back into scalar storage. Clear
    // the unused columns so a 13-bit result has zeroes in bits 13..16
    // of its u16 carrier, even when we reuse the output buffer.
    for i in w..w.next_multiple_of(64) {
        b.ins().store(MemFlags::new(), z, output, (i * 8) as i32);
    }
    b.ins().return_(&[]);
}
