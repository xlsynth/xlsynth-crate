// SPDX-License-Identifier: Apache-2.0
//! Evaluate a Boolean circuit on 64 independent inputs with one bit per call.
use std::collections::HashMap;

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value, types};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{Binop as B, Fn, NaryOp as N, NodePayload as P, NodeRef, Unop as U};

use super::{Argument, width};

/// One Cranelift value per bit position, least significant bit first.
type Word = Vec<Value>;
fn sum(
    b: &mut FunctionBuilder<'_>,
    l: &[Value],
    r: &[Value],
    mut carry: Value,
    w: usize,
    z: Value,
) -> Word {
    let mut out = Vec::with_capacity(w);
    for i in 0..w {
        let a = l.get(i).copied().unwrap_or(z);
        let d = r.get(i).copied().unwrap_or(z);
        let p = b.ins().bxor(a, d);
        out.push(b.ins().bxor(p, carry));
        if i + 1 < w {
            let g = b.ins().band(a, d);
            let h = b.ins().band(p, carry);
            carry = b.ins().bor(g, h);
        }
    }
    out
}
fn invert(b: &mut FunctionBuilder<'_>, v: &[Value]) -> Word {
    v.iter().map(|x| b.ins().bnot(*x)).collect()
}
/// Scan from low to high. The last differing bit determines the result.
/// Starting with all ones includes equality.
fn less(b: &mut FunctionBuilder<'_>, l: &[Value], r: &[Value], mut lt: Value) -> Value {
    for (&a, &d) in l.iter().zip(r) {
        let diff = b.ins().bxor(a, d);
        lt = b.ins().bitselect(diff, d, lt);
    }
    lt
}
/// Slices, concatenation and sign extension become references to existing
/// wires.
pub(super) fn emit(
    f: &Fn,
    args: &[Argument],
    b: &mut FunctionBuilder<'_>,
    input: Value,
    output: Value,
) {
    let mut values: HashMap<NodeRef, Word> = HashMap::new();
    let z = b.ins().iconst(types::I64, 0);
    let o = b.ins().iconst(types::I64, -1);
    for a in args {
        let n = f.params[a.index];
        values.insert(
            n,
            (0..width(f, n))
                .map(|i| {
                    b.ins().load(
                        types::I64,
                        MemFlags::new(),
                        input,
                        ((64 * a.word + i) * 8) as i32,
                    )
                })
                .collect(),
        );
    }
    for n in xlsynth_pir::ir_eval::evaluation_order(f) {
        let node = f.get_node(n);
        let w = width(f, n);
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
            P::Unop(U::Reverse, arg) => v(arg).iter().rev().copied().collect(),
            P::Unop(U::XorReduce, arg) => {
                vec![v(arg).iter().fold(z, |acc, &bit| b.ins().bxor(acc, bit))]
            }
            P::SignExt { arg, .. } | P::ZeroExt { arg, .. } => {
                let mut word = v(arg).to_vec();
                let fill = if matches!(node.payload, P::SignExt { .. }) {
                    *word.last().unwrap()
                } else {
                    z
                };
                word.resize(w, fill);
                word
            }
            P::Unop(U::Identity, arg) => v(arg).to_vec(),
            P::Unop(U::Not, arg) => invert(b, v(arg)),
            P::Unop(U::Neg, arg) => {
                let rhs = invert(b, v(arg));
                sum(b, &[], &rhs, o, w, z)
            }
            P::Unop(op @ (U::OrReduce | U::AndReduce), arg) => {
                let a = if *op == U::OrReduce {
                    v(arg).iter().fold(z, |a, &x| b.ins().bor(a, x))
                } else {
                    v(arg).iter().fold(o, |a, &x| b.ins().band(a, x))
                };
                vec![a]
            }
            P::Binop(op, l, r) => {
                let (l, r) = (v(l), v(r));
                match op {
                    B::Add => sum(b, l, r, z, w, z),
                    B::Sub => {
                        let rhs = invert(b, r);
                        sum(b, l, &rhs, o, w, z)
                    }
                    B::Slt | B::Sle | B::Sgt | B::Sge => {
                        let (l, r) = if matches!(op, B::Slt | B::Sle) {
                            (l, r)
                        } else {
                            (r, l)
                        };
                        let init = if matches!(op, B::Sle | B::Sge) { o } else { z };
                        let unsigned = less(b, l, r, init);
                        let different = b.ins().bxor(*l.last().unwrap(), *r.last().unwrap());
                        vec![b.ins().bxor(unsigned, different)]
                    }
                    B::Umul | B::Smul => {
                        let ext = |v: &[Value]| {
                            let mut word = v.to_vec();
                            word.resize(
                                w,
                                if *op == B::Smul {
                                    *v.last().unwrap()
                                } else {
                                    z
                                },
                            );
                            word
                        };
                        let (l, r) = (ext(l), ext(r));
                        let mut accum = vec![z; w];
                        for (i, &a) in l.iter().take(w).enumerate() {
                            let mut row = vec![z; i];
                            row.extend(r.iter().take(w - i).map(|&x| b.ins().band(a, x)));
                            accum = sum(b, &accum, &row, z, w, z);
                        }
                        accum
                    }
                    B::Eq | B::Ne => {
                        let neq = l.iter().zip(r).fold(z, |acc, (&a, &d)| {
                            let neq = b.ins().bxor(a, d);
                            b.ins().bor(acc, neq)
                        });
                        vec![if *op == B::Eq { b.ins().bnot(neq) } else { neq }]
                    }
                    B::Ult => vec![less(b, l, r, z)],
                    B::Ule => vec![less(b, l, r, o)],
                    B::Ugt => vec![less(b, r, l, z)],
                    B::Uge => vec![less(b, r, l, o)],
                    _ => unreachable!(),
                }
            }
            P::Nary(N::Concat, terms) => terms
                .iter()
                .rev()
                .flat_map(|n| v(n).iter().copied())
                .collect(),
            P::Nary(op, terms) => {
                let mut word = v(&terms[0]).to_vec();
                for next in terms.iter().skip(1) {
                    for (a, &rhs) in word.iter_mut().zip(v(next)) {
                        *a = match op {
                            N::And | N::Nand => b.ins().band(*a, rhs),
                            N::Or | N::Nor => b.ins().bor(*a, rhs),
                            N::Xor => b.ins().bxor(*a, rhs),
                            _ => unreachable!(),
                        };
                    }
                }
                if matches!(op, N::Nand | N::Nor) {
                    word = invert(b, &word)
                }
                word
            }
            P::Sel {
                selector, cases, ..
            } => {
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
    let w = width(f, ret);
    for i in w..w.next_multiple_of(64) {
        b.ins().store(MemFlags::new(), z, output, (i * 8) as i32);
    }
    b.ins().return_(&[]);
}
