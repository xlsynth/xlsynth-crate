// SPDX-License-Identifier: Apache-2.0

use super::specialize_conditions;
use crate::passes::simplify::optimize_graph;
use xlsynth_pir::{
    IrValue,
    ir::{Binop as B, Fn, NodePayload as P},
    ir_eval::eval_fn,
    ir_parser::Parser,
    ir_verify::verify_function,
};

/// Check every assignment, including reported events, before and after cleanup.
fn check(source: &str) -> Fn {
    let original = Parser::new(source).parse_fn().unwrap();
    let mut f = original.clone();
    assert!(specialize_conditions(
        &mut f.graph,
        f.ret_node_ref.as_slice()
    ));
    let verify = |f: &Fn| {
        verify_function(f).unwrap();
        let width = original.get_node_ty(original.params[0]).bit_count();
        for value in 0..(1 << width) {
            let args = [IrValue::make_ubits(width, value).unwrap()];
            assert_eq!(eval_fn(&original, &args), eval_fn(f, &args), "x = {value}");
        }
    };
    verify(&f);
    optimize_graph(
        &mut f.graph,
        &mut f.params,
        f.ret_node_ref.as_mut_slice(),
        &mut 0,
    );
    verify(&f);
    f
}

/// Count ordinary selects left after specialization and dead code elimination.
fn count_selects(f: &Fn) -> usize {
    f.nodes
        .iter()
        .filter(|n| matches!(n.payload, P::Sel { .. }))
        .count()
}

#[test]
fn nonzero_arm_has_no_wrapping_highest_bit() {
    // For x == 0 the subtraction wraps. The returned comparison must
    // retain that case even as the nested branch becomes redundant.
    let f = check(
        r#"fn f(x: bits[5] id=1) -> (bits[5], bits[1]) {
  sign: bits[1] = bit_slice(x, start=4, width=1, id=2)
  negated: bits[5] = neg(x, id=3)
  mag: bits[5] = sel(sign, cases=[x, negated], id=4)
  count: bits[3] = ext_clz(mag, offset=2, new_bit_count=3, id=5)
  wide: bits[130] = zero_ext(count, new_bit_count=130, id=6)
  max: bits[130] = literal(value=6, id=7)
  highest: bits[130] = sub(max, wide, id=8)
  fits: bits[1] = ule(highest, max, id=9)
  zero: bits[5] = literal(value=0, id=10)
  empty: bits[1] = eq(zero, x, id=11)
  fallback: bits[5] = literal(value=31, id=12)
  inner: bits[5] = sel(fits, cases=[fallback, x], id=13)
  out: bits[5] = sel(empty, cases=[inner, zero], id=14)
  ret result: (bits[5], bits[1]) = tuple(out, fits, id=15)
}"#,
    );
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!()
    };
    assert_eq!(fields[0], f.params[0]);
    assert!(matches!(
        f.get_node(fields[1]).payload,
        P::Binop(B::Ule, ..)
    ));
}

#[test]
fn count_intervals_respect_signed_comparisons_and_wrap() {
    let f = check(
        r#"fn f(x: bits[6] id=1) -> bits[1] {
  count: bits[3] = ext_clz(x, offset=0, new_bit_count=3, id=2)
  wide: bits[4] = zero_ext(count, new_bit_count=4, id=3)
  one: bits[4] = literal(value=1, id=4)
  diff: bits[4] = sub(wide, one, id=5)
  bound: bits[4] = literal(value=6, id=6)
  ret test: bits[1] = sgt(bound, diff, id=7)
}"#,
    );
    assert_eq!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Literal(IrValue::bool(true))
    );
}

#[test]
fn unsigned_remainder_bounds_hold_without_guards() {
    let f = check(
        r#"fn f(x: bits[8] id=1) -> bits[1] {
  ten: bits[8] = literal(value=10, id=2)
  remainder: bits[8] = umod(x, ten, id=3)
  ret fits: bits[1] = ult(remainder, ten, id=4)
}"#,
    );
    assert_eq!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Literal(IrValue::bool(true))
    );
}

#[test]
fn zero_extension_limits_an_unconstrained_input() {
    let f = check(
        r#"fn f(x: bits[1] id=1) -> bits[1] {
  wide: bits[32] = zero_ext(x, new_bit_count=32, id=2)
  two: bits[32] = literal(value=2, id=3)
  ret matches: bits[1] = eq(wide, two, id=4)
}"#,
    );
    assert_eq!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Literal(IrValue::bool(false))
    );
}

#[test]
fn outer_guards_eliminate_a_priority_decoder() {
    let f = check(
        r#"fn f(x: bits[4] id=1) -> bits[4] {
  lo: bits[4] = literal(value=0, id=2)
  hi: bits[4] = literal(value=15, id=3)
  a: bits[1] = eq(x, lo, id=4)
  b: bits[1] = eq(x, hi, id=5)
  c: bits[1] = bit_slice(x, start=2, width=1, id=6)
  bc: bits[1] = and(c, b, id=7)
  tag: bits[2] = concat(bc, a, id=8)
  inner: bits[4] = priority_sel(tag, cases=[lo, hi], default=x, id=9)
  special: bits[1] = or(b, a, id=10)
  ret out: bits[4] = sel(special, cases=[inner, hi], id=11)
}"#,
    );
    assert!(
        !f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::PrioritySel { .. }))
    );
}

#[test]
fn unguarded_event_keeps_its_condition() {
    let f = check(
        r#"fn f(x: bits[3] id=1) -> bits[1] {
  flag: bits[1] = bit_slice(x, start=0, width=1, id=2)
  other: bits[1] = bit_slice(x, start=1, width=1, id=3)
  last: bits[1] = bit_slice(x, start=2, width=1, id=4)
  inner: bits[1] = sel(flag, cases=[other, last], id=5)
  tok: token = after_all(id=6)
  check: token = assert(tok, inner, message="check", label="event", id=7)
  ret out: bits[1] = sel(flag, cases=[inner, other], id=8)
}"#,
    );
    assert!(
        f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::Assert { .. }))
    );
}

#[test]
fn call_arguments_are_evaluated_even_in_an_unselected_arm() {
    let mut f = Parser::new(
        r#"fn f(x: bits[3] id=1) -> bits[1] {
  flag: bits[1] = bit_slice(x, start=0, width=1, id=2)
  other: bits[1] = bit_slice(x, start=1, width=1, id=3)
  last: bits[1] = bit_slice(x, start=2, width=1, id=4)
  inner: bits[1] = sel(flag, cases=[other, last], id=5)
  call: bits[1] = invoke(inner, to_apply=helper, id=6)
  ret out: bits[1] = sel(flag, cases=[call, other], id=7)
}"#,
    )
    .parse_fn()
    .unwrap();
    assert!(!specialize_conditions(
        &mut f.graph,
        f.ret_node_ref.as_slice()
    ));
}

#[test]
fn shared_branch_can_be_bypassed_at_each_use() {
    // Neither value of flag can be assumed for inner globally. Each
    // consumer can nevertheless bypass inner in a different direction.
    let f = check(
        r#"fn f(x: bits[3] id=1) -> (bits[1], bits[1]) {
  flag: bits[1] = bit_slice(x, start=0, width=1, id=2)
  other: bits[1] = bit_slice(x, start=1, width=1, id=3)
  last: bits[1] = bit_slice(x, start=2, width=1, id=4)
  inner: bits[1] = sel(flag, cases=[other, last], id=5)
  left: bits[1] = sel(flag, cases=[inner, other], id=6)
  right: bits[1] = sel(flag, cases=[last, inner], id=7)
  ret result: (bits[1], bits[1]) = tuple(left, right, id=8)
}"#,
    );
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!()
    };
    assert_eq!(count_selects(&f), 0);
    assert!(
        fields
            .iter()
            .all(|&r| matches!(f.get_node(r).payload, P::BitSlice { .. }))
    );
}

#[test]
fn nonwrapping_increment_in_guarded_arm() {
    // x + 1 may wrap globally, but ranges from 1 to 4 in the true arm.
    let f = check(
        r#"fn f(x: bits[4] id=1) -> bits[4] {
  one: bits[4] = literal(value=1, id=2)
  four: bits[4] = literal(value=4, id=3)
  small: bits[1] = ult(x, four, id=4)
  next: bits[4] = add(x, one, id=5)
  fits: bits[1] = ule(next, four, id=6)
  inner: bits[4] = sel(fits, cases=[one, next], id=7)
  ret out: bits[4] = sel(small, cases=[four, inner], id=8)
}"#,
    );
    assert_eq!(count_selects(&f), 1);
    assert!(
        !f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::Binop(B::Ule, ..)))
    );
}

#[test]
fn constrained_slice_preserves_unrelated_bits() {
    let f = check(
        r#"fn f(x: bits[5] id=1) -> bits[5] {
  middle: bits[2] = bit_slice(x, start=1, width=2, id=2)
  two: bits[2] = literal(value=2, id=3)
  matches: bits[1] = eq(middle, two, id=4)
  bit: bits[1] = bit_slice(x, start=2, width=1, id=5)
  zero: bits[5] = literal(value=0, id=6)
  inner: bits[5] = sel(bit, cases=[zero, x], id=7)
  ret out: bits[5] = sel(matches, cases=[zero, inner], id=8)
}"#,
    );
    assert_eq!(count_selects(&f), 1);
}

#[test]
fn multiway_select_constrains_cases_and_default() {
    let f = check(
        r#"fn f(x: bits[3] id=1) -> bits[3] {
  zero: bits[3] = literal(value=0, id=2)
  two: bits[3] = literal(value=2, id=3)
  match_two: bits[1] = eq(x, two, id=4)
  large: bits[1] = ugt(x, two, id=5)
  third: bits[3] = sel(match_two, cases=[zero, x], id=6)
  rest: bits[3] = sel(large, cases=[x, two], id=7)
  ret out: bits[3] = sel(x, cases=[two, zero, third], default=rest, id=8)
}"#,
    );
    assert_eq!(count_selects(&f), 1);
}

#[test]
fn priority_arms_clear_lower_bits_and_default_clears_all() {
    let f = check(
        r#"fn f(x: bits[2] id=1) -> bits[2] {
  zero: bits[2] = literal(value=0, id=2)
  one: bits[2] = literal(value=1, id=3)
  lo: bits[1] = bit_slice(x, start=0, width=1, id=4)
  empty: bits[1] = eq(x, zero, id=5)
  second: bits[2] = sel(lo, cases=[one, zero], id=6)
  rest: bits[2] = sel(empty, cases=[zero, one], id=7)
  ret out: bits[2] = priority_sel(x, cases=[zero, second], default=rest, id=8)
}"#,
    );
    // Both nested selects disappear. The remaining priority select
    // [zero, one], default=one reduces to a single test of bit zero.
    assert_eq!(count_selects(&f), 1);
    let P::Sel {
        selector,
        cases,
        default: None,
    } = &f.get_node(f.ret_node_ref.unwrap()).payload
    else {
        panic!("expected only the low-bit select")
    };
    assert!(
        matches!(f.get_node(*selector).payload, P::BitSlice { arg, start: 0, width: 1 } if arg == f.params[0])
    );
    assert!(
        cases
            .iter()
            .all(|&r| matches!(f.get_node(r).payload, P::Literal(_)))
    );
}

#[test]
fn one_hot_arms_can_be_active_together() {
    // When x == 3 the second arm contributes both bits. Assuming the
    // lower selector bit is clear as for priority_sel loses the high bit.
    let f = check(
        r#"fn f(x: bits[2] id=1) -> bits[2] {
  zero: bits[2] = literal(value=0, id=2)
  one: bits[2] = literal(value=1, id=3)
  lo: bits[1] = bit_slice(x, start=0, width=1, id=4)
  first: bits[2] = sel(lo, cases=[zero, one], id=5)
  second: bits[2] = sel(lo, cases=[zero, x], id=6)
  ret out: bits[2] = one_hot_sel(x, cases=[first, second], id=7)
}"#,
    );
    assert_eq!(count_selects(&f), 1);
}

#[test]
fn boolean_siblings_cannot_assume_each_other_away() {
    // A guarded select may be bypassed. Replacing *both* copies of flag
    // with the identity of their parent would change the result.
    let f = check(
        r#"fn f(x: bits[3] id=1) -> (bits[1], bits[1], bits[1], bits[1]) {
  flag: bits[1] = bit_slice(x, start=0, width=1, id=2)
  a: bits[1] = bit_slice(x, start=1, width=1, id=3)
  b: bits[1] = bit_slice(x, start=2, width=1, id=4)
  inner: bits[1] = sel(flag, cases=[a, b], id=5)
  both: bits[1] = and(flag, inner, id=6)
  either: bits[1] = or(flag, inner, id=7)
  repeated_and: bits[1] = and(flag, flag, id=8)
  repeated_or: bits[1] = or(flag, flag, id=9)
  ret result: (bits[1], bits[1], bits[1], bits[1]) = tuple(both, either, repeated_and, repeated_or, id=10)
}"#,
    );
    assert_eq!(count_selects(&f), 0);
}

#[test]
fn only_in_bounds_updates_observe_the_written_value() {
    // Both values of a one-bit index fit. Truncating the largest valid
    // index (2) to one bit would unsoundly constrain low to 0.
    let f = check(
        r#"fn f(x: bits[2] id=1) -> (bits[2][3], bits[2][3]) {
  zero: bits[2] = literal(value=0, id=2)
  size: bits[2] = literal(value=3, id=3)
  base: bits[2][3] = array(zero, zero, zero, id=4)
  valid: bits[1] = ult(x, size, id=5)
  data: bits[2] = sel(valid, cases=[zero, x], id=6)
  wide: bits[2][3] = array_update(base, data, indices=[x], id=7)
  low: bits[1] = bit_slice(x, start=0, width=1, id=8)
  selected: bits[2] = sel(low, cases=[size, zero], id=9)
  narrow: bits[2][3] = array_update(base, selected, indices=[low], id=10)
  ret result: (bits[2][3], bits[2][3]) = tuple(wide, narrow, id=11)
}"#,
    );
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!()
    };
    let P::ArrayUpdate { value, .. } = f.get_node(fields[0]).payload else {
        panic!()
    };
    assert_eq!(value, f.params[0]);
}

#[test]
fn shared_value_keeps_only_the_common_assumption() {
    // Both uses of t imply x < 4. Only the second implies x == 0.
    let f = check(
        r#"fn f(x: bits[4] id=1) -> (bits[4], bits[4]) {
  zero: bits[4] = literal(value=0, id=2)
  one: bits[4] = literal(value=1, id=3)
  four: bits[4] = literal(value=4, id=4)
  p: bits[1] = ult(x, four, id=5)
  q: bits[1] = eq(x, zero, id=6)
  pq: bits[1] = and(p, q, id=7)
  next: bits[4] = add(x, one, id=8)
  fits: bits[1] = ule(next, four, id=9)
  t: bits[4] = sel(fits, cases=[zero, next], id=10)
  a: bits[4] = sel(p, cases=[zero, t], id=11)
  b: bits[4] = sel(pq, cases=[zero, t], id=12)
  ret pair: (bits[4], bits[4]) = tuple(a, b, id=13)
}"#,
    );
    assert!(
        !f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::Binop(B::Ule, ..)))
    );
}
