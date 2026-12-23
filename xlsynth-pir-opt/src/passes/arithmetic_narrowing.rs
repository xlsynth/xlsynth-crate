// SPDX-License-Identifier: Apache-2.0

//! Narrow modular arithmetic when doing so saves at least one native limb.

use super::{append_operation, rebuild_graph_with_insertions};
use crate::analysis::demanded_bits::compute_demanded_bit_widths;
use crate::analysis::ir_range_info::bit_len_unsigned;
use crate::analysis::range_analysis::{self, IntervalSet};
use xlsynth_pir::IrBits;
use xlsynth_pir::ir::{Binop, NodeGraph, NodePayload as P, NodeRef, PosData, Type};

const WORD_BITS: usize = u64::BITS as usize;

/// Width to compute and how to restore the original type at its users.
#[derive(Clone, Copy)]
struct Narrowing {
    width: usize,
    sign_extend: bool,
}

/// Width including the sign bit, e.g. -128 and 127 both fit in eight bits.
fn signed_width(value: &IrBits) -> usize {
    1 + if value.is_negative() {
        bit_len_unsigned(&value.not())
    } else {
        bit_len_unsigned(value)
    }
}

/// Round to a native word to avoid introducing unnecessary masks.
fn round_width(width: usize) -> usize {
    width.max(1).div_ceil(WORD_BITS).saturating_mul(WORD_BITS)
}

/// The low bits of sums, differences and products depend only on the same
/// low bits of the operands. If higher bits matter, recover them only when
/// the *result* range proves they must be zero or copies of the sign.
fn choose_width(needed: usize, range: Option<&IntervalSet>) -> Narrowing {
    let mut plan = Narrowing {
        width: round_width(needed),
        sign_extend: false,
    };
    if let Some(range) = range {
        if let Some(max) = range.unsigned_max() {
            plan.width = plan.width.min(round_width(bit_len_unsigned(max)));
        }
        if plan.width > WORD_BITS
            && let (Some(lo), Some(hi)) = (range.signed_min(), range.signed_max())
        {
            let signed = round_width(signed_width(&lo).max(signed_width(&hi)));
            if signed < plan.width {
                plan.width = signed;
                plan.sign_extend = true;
            }
        }
    }
    plan
}

/// Truncate a wide operand. Shorter multiply operands keep their original
/// widths and signedness. Bypass or shorten an existing extension so that
/// chains of narrowed operators do not materialize any intermediate limbs.
fn truncate(
    g: &mut NodeGraph,
    arg: NodeRef,
    width: usize,
    pos: &Option<PosData>,
    last_id: &mut usize,
) -> NodeRef {
    if g.get_node_ty(arg).bit_count() <= width {
        return arg;
    }
    let new_bit_count = width;
    let payload = match g.get_node(arg).payload {
        P::ZeroExt { arg: src, .. } | P::SignExt { arg: src, .. }
            if g.get_node_ty(src).bit_count() == width =>
        {
            return src;
        }
        P::ZeroExt { arg: src, .. } if g.get_node_ty(src).bit_count() < width => P::ZeroExt {
            arg: src,
            new_bit_count,
        },
        P::SignExt { arg: src, .. } if g.get_node_ty(src).bit_count() < width => P::SignExt {
            arg: src,
            new_bit_count,
        },
        _ => P::BitSlice {
            arg,
            start: 0,
            width,
        },
    };
    append_operation(g, Type::Bits(width), payload, pos, last_id)
}

/// Reduce limb counts in a verified, dependency-ordered function or block
/// graph. Supply every external result, including register writes. Remap the
/// signature in place and leave unused extensions for the next DCE pass.
pub fn narrow_arithmetic(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    last_id: &mut usize,
) -> bool {
    let mut candidates = Vec::new();
    for (index, node) in g.nodes.iter().enumerate() {
        *last_id = (*last_id).max(node.text_id);
        if let P::Binop(Binop::Add | Binop::Sub | Binop::Umul | Binop::Smul, a, b) = node.payload
            && (node.ty.bit_count() > WORD_BITS
                || g.get_node_ty(a).bit_count() > WORD_BITS
                || g.get_node_ty(b).bit_count() > WORD_BITS)
        {
            candidates.push(NodeRef { index });
        }
    }
    if candidates.is_empty() {
        return false;
    }
    let Some(demand) = compute_demanded_bit_widths(g, results) else {
        return false;
    };
    // Solve only the scalar cones for which demand alone cannot reach a
    // single limb. Never materialize range data for register arrays.
    let roots: Vec<_> = candidates
        .iter()
        .copied()
        .filter(|r| demand[r.index] > WORD_BITS)
        .collect();
    let ranges = if roots.is_empty() {
        None
    } else {
        range_analysis::analyze_scalar_cones(g, &roots).ok()
    };
    let mut plans = vec![None; g.nodes.len()];
    let mut count = 0usize;
    for r in candidates {
        let P::Binop(_, a, b) = g.get_node(r).payload else {
            unreachable!()
        };
        let plan = choose_width(
            demand[r.index],
            ranges.as_ref().and_then(|ranges| ranges.bits(r)),
        );
        if [r, a, b]
            .iter()
            .any(|&arg| g.get_node_ty(arg).bit_count() > plan.width)
        {
            plans[r.index] = Some(plan);
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    rebuild_graph_with_insertions(g, params, results, count, |g, i, node, _| {
        if let Some(plan) = plans[i] {
            let P::Binop(op, a, b) = node.payload else {
                unreachable!()
            };
            let a = truncate(g, a, plan.width, &node.pos, last_id);
            let b = truncate(g, b, plan.width, &node.pos, last_id);
            let narrowed = P::Binop(op, a, b);
            let new_bit_count = node.ty.bit_count();
            if new_bit_count > plan.width {
                let arg = append_operation(g, Type::Bits(plan.width), narrowed, &node.pos, last_id);
                node.replace_payload(if plan.sign_extend {
                    P::SignExt { arg, new_bit_count }
                } else {
                    P::ZeroExt { arg, new_bit_count }
                });
            } else {
                node.payload = narrowed;
            }
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use xlsynth_pir::{
        IrValue,
        ir::Fn,
        ir_eval::{FnEvalResult, eval_fn},
        ir_parser::Parser,
        ir_verify::verify_function,
    };

    /// Check original vs narrowed evaluation on boundary patterns and a mix
    /// of independently signed, full-width operands.
    fn check(source: &str) -> Fn {
        let original = Parser::new(source).parse_fn().unwrap();
        let mut f = original.clone();
        let mut last_id = 0;
        assert!(narrow_arithmetic(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut last_id
        ));
        verify_function(&f).unwrap();
        let mut rng = StdRng::seed_from_u64(1234);
        for sample in 0..32 {
            let inputs: Vec<_> = original
                .params
                .iter()
                .map(|&r| {
                    let width = original.get_node_ty(r).bit_count();
                    IrValue::Bits(match sample {
                        0 => IrBits::zero(width),
                        1 => IrBits::all_ones(width),
                        2 => IrBits::signed_min_value(width),
                        3 => IrBits::signed_max_value(width),
                        _ => IrBits::from_lsb_fn(width, |_| rng.gen_bool(0.5)),
                    })
                })
                .collect();
            let expected = eval_fn(&original, &inputs);
            assert!(matches!(expected, FnEvalResult::Success(_)));
            assert_eq!(eval_fn(&f, &inputs), expected, "inputs: {inputs:?}");
        }
        f
    }

    #[test]
    fn both_halves_observed_but_high_two_product_bits_unused() {
        let f = check(
            r#"fn f(x: bits[33] id=1, y: bits[33] id=2) -> (bits[32], bits[32]) {
  xw: bits[66] = sign_ext(x, new_bit_count=66, id=3)
  yw: bits[66] = sign_ext(y, new_bit_count=66, id=4)
  z: bits[66] = smul(xw, yw, id=5)
  hi: bits[32] = bit_slice(z, start=32, width=32, id=6)
  lo: bits[32] = bit_slice(z, start=0, width=32, id=7)
  ret out: (bits[32], bits[32]) = tuple(lo, hi, id=8)
}"#,
        );
        let product = f
            .nodes
            .iter()
            .find(|n| matches!(n.payload, P::Binop(Binop::Smul, ..)))
            .unwrap();
        let P::Binop(_, a, b) = product.payload else {
            unreachable!()
        };
        assert_eq!(product.ty, Type::Bits(64));
        assert_eq!(f.get_node_ty(a), &Type::Bits(64));
        assert_eq!(f.get_node_ty(b), &Type::Bits(64));
    }

    #[test]
    fn truncate_wide_operands_even_when_result_already_fits() {
        for op in ["umul", "smul"] {
            let f = check(&format!(
                r#"fn f(x: bits[129] id=1, y: bits[27] id=2) -> bits[61] {{
  ret product: bits[61] = {op}(x, y, id=3)
}}"#
            ));
            let P::Binop(_, a, b) = f.get_node(f.ret_node_ref.unwrap()).payload else {
                unreachable!()
            };
            assert_eq!(f.get_node_ty(a), &Type::Bits(64));
            assert_eq!(f.get_node_ty(b), &Type::Bits(27));
        }
    }

    #[test]
    fn propagate_carry_demand_across_two_limbs() {
        let f = check(
            r#"fn f(x: bits[192] id=1, y: bits[192] id=2) -> bits[64] {
  a: bits[192] = add(x, y, id=3)
  b: bits[192] = sub(a, y, id=4)
  c: bits[192] = umul(a, b, id=5)
  ret hi: bits[64] = bit_slice(c, start=64, width=64, id=6)
}"#,
        );
        let widths: Vec<_> = f
            .nodes
            .iter()
            .filter(|n| matches!(n.payload, P::Binop(..)))
            .map(|n| n.ty.bit_count())
            .collect();
        assert_eq!(widths, [128, 128, 128]);
    }

    #[test]
    fn preserve_negative_and_positive_full_width_results() {
        let f = check(
            r#"fn f(x: bits[32] id=1, y: bits[32] id=2) -> (bits[128], bits[128]) {
  xw: bits[128] = zero_ext(x, new_bit_count=128, id=3)
  yw: bits[128] = zero_ext(y, new_bit_count=128, id=4)
  a: bits[128] = sub(xw, yw, id=5)
  b: bits[128] = umul(xw, yw, id=6)
  ret out: (bits[128], bits[128]) = tuple(a, b, id=7)
}"#,
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            unreachable!()
        };
        assert!(matches!(f.get_node(fields[0]).payload, P::SignExt { .. }));
        assert!(matches!(f.get_node(fields[1]).payload, P::ZeroExt { .. }));
    }

    #[test]
    fn accumulated_single_bits_stay_in_one_word() {
        let mut source = String::from(
            "fn f(x: bits[128] id=1) -> bits[256] {\n  sum0: bits[256] = literal(value=0, id=2)\n",
        );
        for bit in 0..128 {
            let index = bit + 1;
            let id = index * 3;
            let prefix = if index == 128 { "ret " } else { "" };
            source.push_str(&format!(
                r#"  b{index}: bits[1] = bit_slice(x, start={bit}, width=1, id={id})
  w{index}: bits[256] = zero_ext(b{index}, new_bit_count=256, id={})
  {prefix}sum{index}: bits[256] = add(sum{bit}, w{index}, id={})
"#,
                id + 1,
                id + 2
            ));
        }
        source.push('}');
        let f = check(&source);
        assert_eq!(
            f.nodes
                .iter()
                .filter(|n| matches!(n.payload, P::Binop(Binop::Add, ..)) && n.ty == Type::Bits(64))
                .count(),
            128
        );
    }

    #[test]
    fn full_width_sum_can_overflow_a_word() {
        let mut f = Parser::new(
            r#"fn f(x: bits[64] id=1, y: bits[64] id=2) -> bits[64] {
  xw: bits[65] = zero_ext(x, new_bit_count=65, id=3)
  yw: bits[65] = zero_ext(y, new_bit_count=65, id=4)
  a: bits[65] = add(xw, yw, id=5)
  ret out: bits[64] = bit_slice(a, start=0, width=64, id=6)
}"#,
        )
        .parse_fn()
        .unwrap();
        let mut outputs = [f.ret_node_ref.unwrap(), NodeRef { index: 5 }];
        assert!(!narrow_arithmetic(
            &mut f.graph,
            &mut f.params,
            &mut outputs,
            &mut 0
        ));
        assert!(narrow_arithmetic(
            &mut f.graph,
            &mut f.params,
            &mut outputs[..1],
            &mut 0
        ));
    }
}
