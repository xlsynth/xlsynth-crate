// SPDX-License-Identifier: Apache-2.0

//! Recognize priority encoders and leading-zero counts in PIR.

use crate::ir_match::{bits_width, try_collect_nary_operands};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Binop, NaryOp as N, Node, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::math::ceil_log2;

/// Match the operand of an `encode` and return an equivalent bit scan.
/// LSB priority counts trailing zeros, or leading zeros on a reversed input.
/// MSB priority returns the highest set bit's index. All three return the
/// input width for zero. Callers decide whether a shared one-hot is eligible.
pub fn match_encoded_one_hot(g: &NodeGraph, input: NodeRef, result_ty: &Type) -> Option<P> {
    let P::OneHot { arg, lsb_prio } = g.get_node(input).payload else {
        return None;
    };
    let width = bits_width(g.get_node_ty(arg))?;
    let new_bit_count = ceil_log2(width.saturating_add(1));
    if bits_width(result_ty)? != new_bit_count {
        return None;
    }
    if lsb_prio && let P::Unop(Unop::Reverse, x) = g.get_node(arg).payload {
        return Some(P::ExtClz {
            arg: x,
            offset: 0,
            new_bit_count,
        });
    }
    Some(P::ExtPrioEncode { arg, lsb_prio })
}

fn match_concat(g: &NodeGraph, node: NodeRef) -> Option<[NodeRef; 2]> {
    let P::Nary(N::Concat, parts) = &g.get_node(node).payload else {
        return None;
    };
    parts.as_slice().try_into().ok()
}

fn is_literal(g: &NodeGraph, node: NodeRef, value: u64) -> bool {
    matches!(&g.get_node(node).payload, P::Literal(v) if v.bits_equals_u64_value(value))
}

/// For a half of width 2^k, bit k of its count means it was empty.
/// When k is zero, the top-bit slice may already be gone.
fn match_count_test(g: &NodeGraph, test: NodeRef, k: usize, empty: bool) -> Option<NodeRef> {
    let P::Binop(Binop::Eq, a, b) = g.get_node(test).payload else {
        return None;
    };
    let bit = [(a, b), (b, a)]
        .into_iter()
        .find_map(|(bit, value)| is_literal(g, value, u64::from(empty)).then_some(bit))?;
    match g.get_node(bit).payload {
        P::BitSlice {
            arg,
            start,
            width: 1,
        } if start == k => Some(arg),
        _ if k == 0 => Some(bit),
        _ => None,
    }
}

/// Recover the low count from high_empty && (low_empty == expected).
fn match_low_count(
    g: &NodeGraph,
    test: NodeRef,
    high: NodeRef,
    k: usize,
    expected: bool,
) -> Option<NodeRef> {
    let args = try_collect_nary_operands(g, test, N::And, 2, Some)?;
    let &[a, b] = args.as_slice() else {
        return None;
    };
    [(a, b), (b, a)].into_iter().find_map(|(h, l)| {
        if match_count_test(g, h, k, true)? != high {
            return None;
        }
        match_count_test(g, l, k, expected)
    })
}

/// Recover the common operand of a pair of counts on adjacent halves.
/// A one-bit leaf computes its count with a bitwise NOT.
fn match_half(g: &NodeGraph, count: NodeRef, start: usize, width: usize) -> Option<NodeRef> {
    let input = match g.get_node(count).payload {
        P::ExtClz { arg, offset: 0, .. } => arg,
        P::Unop(Unop::Not, arg) if width == 1 => arg,
        _ => return None,
    };
    let P::BitSlice {
        arg,
        start: lo,
        width: len,
    } = g.get_node(input).payload
    else {
        return None;
    };
    (lo == start && len == width).then_some(arg)
}

/// Match `std::clzt`'s combine logic. For two H-bit halves with H = 2^k,
/// two empty halves give `high_count ++ 0` (2H). If just the high half is
/// empty we get `01 ++ low_count[0:k]` (H + low_count). A nonempty high
/// half gives `0 ++ high_count`.
fn match_count_tree(
    g: &NodeGraph,
    selector: NodeRef,
    cases: &[NodeRef],
    default: NodeRef,
    result_width: usize,
) -> Option<NodeRef> {
    let &[both_empty, high_empty] = cases else {
        return None;
    };
    let k = result_width.checked_sub(2)?;
    let half = 1usize.checked_shl(k.try_into().ok()?)?;
    let [high, suffix] = match_concat(g, both_empty)?;
    let [zero, fallback] = match_concat(g, default)?;
    let [high_only, both] = match_concat(g, selector)?;
    let low = match_low_count(g, both, high, k, true)?;
    if high != fallback
        || g.get_node_ty(high).bit_count() != k + 1
        || g.get_node_ty(low).bit_count() != k + 1
        || !is_literal(g, suffix, 0)
        || !is_literal(g, zero, 0)
        || match_low_count(g, high_only, high, k, false)? != low
    {
        return None;
    }
    // At the leaves, 01 ++ low_count[0:0] folds to the literal 1.
    if k != 0 || !is_literal(g, high_empty, 1) {
        let [prefix, low_bits] = match_concat(g, high_empty)?;
        if !is_literal(g, prefix, 1)
            || g.get_node(low_bits).payload
                != (P::BitSlice {
                    arg: low,
                    start: 0,
                    width: k,
                })
        {
            return None;
        }
    }
    let arg = match_half(g, high, half, half)?;
    (match_half(g, low, 0, half)? == arg
        && g.get_node_ty(arg).bit_count() == half.checked_mul(2)?)
    .then_some(arg)
}

/// Recognize one scan, including each combine step of an inlined DSLX
/// counting tree. Narrow results must still represent the all-zero count.
fn match_bit_scan(g: &NodeGraph, node: &Node) -> Option<P> {
    let new_bit_count = bits_width(&node.ty)?;
    let arg = match &node.payload {
        P::Encode { arg } => return match_encoded_one_hot(g, *arg, &node.ty),
        P::PrioritySel {
            selector,
            cases,
            default: Some(default),
        } => match_count_tree(g, *selector, cases, *default, new_bit_count)?,
        // std::clzt pads non-power-of-two widths on the right with ones.
        // Empty padding is an identity. Otherwise its top bit must be set
        // to preserve the count for an all-zero input.
        P::ExtClz { arg, offset: 0, .. } => {
            let [input, pad] = match_concat(g, *arg)?;
            let P::Literal(IrValue::Bits(v)) = &g.get_node(pad).payload else {
                return None;
            };
            (v.get_bit_count() == 0 || v.msb()).then_some(input)?
        }
        _ => return None,
    };
    let width = g.get_node_ty(arg).bit_count();
    if width == 0 || new_bit_count < (usize::BITS - width.leading_zeros()) as usize {
        return None;
    }
    Some(P::ExtClz {
        arg,
        offset: 0,
        new_bit_count,
    })
}

/// Replace scans in dependency order. The JIT can use a native bit scan
/// even if another consumer needs the one-hot value. DCE removes dead wiring.
pub(super) fn recognize_bit_scans(g: &mut NodeGraph) -> bool {
    let mut changed = false;
    for i in 0..g.nodes.len() {
        if let Some(scan) = match_bit_scan(g, &g.nodes[i]) {
            g.nodes[i].replace_payload(scan);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::simplify::optimize_graph;
    use xlsynth_pir::{ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    /// Check the optimized expression on all small inputs or every one-hot
    /// position and the all-zero sentinel for larger widths.
    fn check(source: &str) -> Fn {
        let original = Parser::new(source).parse_fn().unwrap();
        let mut f = original.clone();
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut 0,
        );
        let width = f.get_node_ty(f.params[0]).bit_count();
        let cases = if width <= 8 { 1 << width } else { width + 1 };
        for i in 0..cases {
            let x = xlsynth_pir::IrBits::from_lsb_fn(width, |j| {
                if width <= 8 {
                    (i >> j) & 1 != 0
                } else {
                    i == j
                }
            });
            let args = [IrValue::Bits(x)];
            assert_eq!(eval_fn(&original, &args), eval_fn(&f, &args), "{i}");
        }
        f
    }

    #[test]
    fn encode_reversed_priority_preserves_the_zero_sentinel() {
        for n in [1usize, 4, 9, 64, 129] {
            let k = n.ilog2() + 1;
            let source = format!(
                r#"fn f(x: bits[{n}] id=1) -> bits[{k}] {{
  rev: bits[{n}] = reverse(x, id=2)
  hot: bits[{hot}] = one_hot(rev, lsb_prio=true, id=3)
  ret c: bits[{k}] = encode(hot, id=4)
}}"#,
                hot = n + 1
            );
            let f = check(&source);
            assert_eq!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::ExtClz {
                    arg: f.params[0],
                    offset: 0,
                    new_bit_count: k as usize,
                }
            );
            let other = check(&source.replace("lsb_prio=true", "lsb_prio=false"));
            assert!(!matches!(
                other.get_node(other.ret_node_ref.unwrap()).payload,
                P::ExtClz { .. }
            ));
        }
    }

    #[test]
    fn share_identical_scans_and_keep_other_one_hot_uses() {
        let f = check(
            r#"fn f(x: bits[7] id=1) -> (bits[8], bits[3], bits[3], bits[3]) {
  low: bits[8] = one_hot(x, lsb_prio=true, id=2)
  high: bits[8] = one_hot(x, lsb_prio=false, id=3)
  trailing: bits[3] = encode(low, id=4)
  highest: bits[3] = encode(high, id=5)
  again: bits[3] = encode(low, id=6)
  ret result: (bits[8], bits[3], bits[3], bits[3]) = tuple(low, trailing, highest, again, id=7)
}"#,
        );
        let P::Tuple(outputs) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected a tuple of the one-hot value and scans");
        };
        let arg = f.params[0];
        assert_eq!(
            f.get_node(outputs[0]).payload,
            P::OneHot {
                arg,
                lsb_prio: true
            }
        );
        for (index, lsb_prio) in [(1, true), (2, false)] {
            assert_eq!(
                f.get_node(outputs[index]).payload,
                P::ExtPrioEncode { arg, lsb_prio }
            );
        }
        assert_eq!(outputs[1], outputs[3]);
    }

    /// One level of the counting tree, with swapped operands in two
    /// commutative comparisons. The leaf counts are one-bit inversions.
    fn combine_counts(k: usize) -> String {
        let half = 1usize << k;
        let width = 2 * half;
        let count = |x, id| {
            if k == 0 {
                format!("not({x}, id={id})")
            } else {
                format!("ext_clz({x}, offset=0, new_bit_count={}, id={id})", k + 1)
            }
        };
        format!(
            r#"fn f(x: bits[{width}] id=1) -> bits[{out}] {{
  a: bits[{half}] = bit_slice(x, start={half}, width={half}, id=2)
  b: bits[{half}] = bit_slice(x, start=0, width={half}, id=3)
  hi: bits[{cw}] = {high}
  lo: bits[{cw}] = {low}
  h: bits[1] = bit_slice(hi, start={k}, width=1, id=6)
  l: bits[1] = bit_slice(lo, start={k}, width=1, id=7)
  one: bits[1] = literal(value=1, id=8)
  zero: bits[1] = literal(value=0, id=9)
  he: bits[1] = eq(h, one, id=10)
  le: bits[1] = eq(one, l, id=11)
  ln: bits[1] = eq(zero, l, id=12)
  both: bits[1] = and(he, le, id=13)
  upper: bits[1] = and(ln, he, id=14)
  s: bits[2] = concat(upper, both, id=15)
  prefix: bits[2] = literal(value=1, id=16)
  rest: bits[{k}] = bit_slice(lo, start=0, width={k}, id=17)
  full: bits[{out}] = concat(hi, zero, id=18)
  lower: bits[{out}] = concat(prefix, rest, id=19)
  normal: bits[{out}] = concat(zero, hi, id=20)
  ret total: bits[{out}] = priority_sel(s, cases=[full, lower], default=normal, id=21)
}}"#,
            high = count("a", 4),
            low = count("b", 5),
            cw = k + 1,
            out = k + 2
        )
    }

    #[test]
    fn collapse_counted_halves_only_when_both_flags_and_branches_match() {
        for k in 0..=3 {
            let source = combine_counts(k);
            let f = check(&source);
            assert_eq!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::ExtClz {
                    arg: f.params[0],
                    offset: 0,
                    new_bit_count: k + 2,
                }
            );
            for wrong in [
                source.replace("eq(zero, l,", "eq(one, l,"),
                source.replace("concat(upper, both,", "concat(both, upper,"),
                source.replace("concat(hi, zero,", "concat(hi, one,"),
                source.replace("concat(zero, hi,", "concat(zero, lo,"),
            ] {
                let f = check(&wrong);
                assert!(!matches!(
                    f.get_node(f.ret_node_ref.unwrap()).payload,
                    P::ExtClz { .. }
                ));
            }
        }
    }

    #[test]
    fn recognize_count_tree_after_folding_empty_suffix() {
        let source = combine_counts(0).replace("concat(prefix, rest,", "literal(value=1,");
        let f = check(&source);
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::ExtClz { .. }
        ));
        for wrong in [
            source.replace("literal(value=1, id=19)", "literal(value=2, id=19)"),
            source.replace("eq(zero, l,", "eq(one, l,"),
        ] {
            let f = check(&wrong);
            assert!(!matches!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::ExtClz { .. }
            ));
        }
    }

    #[test]
    fn empty_right_padding_is_an_identity() {
        let f = check(
            r#"fn f(x: bits[5] id=1) -> bits[3] {
  pad: bits[0] = literal(value=0, id=2)
  padded: bits[5] = concat(x, pad, id=3)
  ret c: bits[3] = ext_clz(padded, offset=0, new_bit_count=3, id=4)
}"#,
        );
        assert_eq!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::ExtClz {
                arg: f.params[0],
                offset: 0,
                new_bit_count: 3,
            }
        );
    }

    #[test]
    fn nonempty_right_padding_preserves_zero_count_only_if_it_starts_with_one() {
        let source = r#"fn f(x: bits[5] id=1) -> bits[4] {
  pad: bits[3] = literal(value=4, id=2)
  padded: bits[8] = concat(x, pad, id=3)
  ret c: bits[4] = ext_clz(padded, offset=0, new_bit_count=4, id=4)
}"#;
        let f = check(source);
        assert_eq!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::ExtClz {
                arg: f.params[0],
                offset: 0,
                new_bit_count: 4,
            }
        );
        let f = check(&source.replace("value=4", "value=3"));
        assert!(
            matches!(f.get_node(f.ret_node_ref.unwrap()).payload, P::ExtClz { arg, .. } if arg != f.params[0])
        );
    }
}
