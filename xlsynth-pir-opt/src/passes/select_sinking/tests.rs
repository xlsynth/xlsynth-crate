// SPDX-License-Identifier: Apache-2.0

use super::sink_tuple_projections;
use crate::passes::simplify::optimize_graph;
use xlsynth_pir::{
    IrValue,
    ir::{Binop, Fn, NodePayload as P, Type, Unop},
    ir_eval::{FnEvalResult, eval_fn},
    ir_parser::Parser,
    ir_verify::verify_function,
};

/// Check the complete truth table before and after optimization.
fn check(source: &str, expected: &[u64]) -> Fn {
    let original = Parser::new(source).parse_fn().unwrap();
    let mut f = original.clone();
    optimize_graph(
        &mut f.graph,
        &mut f.params,
        f.ret_node_ref.as_mut_slice(),
        &mut 0,
    );
    verify_function(&f).unwrap();
    let width = original.get_node_ty(original.params[0]).bit_count();
    assert_eq!(expected.len(), 1 << width);
    for (x, &want) in expected.iter().enumerate() {
        let args = [IrValue::make_ubits(width, x as u64).unwrap()];
        let actual = eval_fn(&f, &args);
        assert_eq!(actual, eval_fn(&original, &args), "x = {x} in {source}");
        let FnEvalResult::Success(result) = actual else {
            panic!("evaluation failed for x = {x} in {source}")
        };
        let want = IrValue::make_ubits(f.ret_ty.bit_count(), want).unwrap();
        assert_eq!(result.value, want, "x = {x} in {source}");
    }
    f
}

#[test]
fn fold_each_literal_arm_at_the_operation_width() {
    for (width, op, args, expected) in [
        (4, "not", "tag", [14, 12, 8, 3]),
        (4, "add", "tag, nine", [10, 12, 0, 5]),
        (4, "xor", "nine, tag", [8, 10, 14, 5]),
        (2, "bit_slice", "tag, start=1, width=2", [0, 1, 3, 2]),
    ] {
        let f = check(
            &format!(
                r#"fn f(s: bits[2] id=1) -> bits[{width}] {{
  a: bits[4] = literal(value=1, id=2)
  b: bits[4] = literal(value=3, id=3)
  c: bits[4] = literal(value=7, id=4)
  d: bits[4] = literal(value=12, id=5)
  nine: bits[4] = literal(value=9, id=6)
  tag: bits[4] = sel(s, cases=[a, b, c, d], id=7)
  ret out: bits[{width}] = {op}({args}, id=8)
}}"#
            ),
            &expected,
        );
        let P::Sel { cases, .. } = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected a select of folded {op} results")
        };
        assert!(
            cases
                .iter()
                .all(|&r| matches!(f.get_node(r).payload, P::Literal(_)))
        );
    }
}

#[test]
fn zip_matching_selects_including_defaults() {
    let f = check(
        r#"fn f(s: bits[2] id=1) -> bits[4] {
  a: bits[4] = literal(value=5, id=2)
  b: bits[4] = literal(value=1, id=3)
  c: bits[4] = literal(value=11, id=4)
  d: bits[4] = literal(value=15, id=5)
  e: bits[4] = literal(value=9, id=6)
  g: bits[4] = literal(value=7, id=7)
  h: bits[4] = literal(value=2, id=8)
  lhs: bits[4] = sel(s, cases=[a, b, c], default=d, id=9)
  rhs: bits[4] = sel(s, cases=[b, e, g], default=h, id=10)
  ret diff: bits[4] = sub(lhs, rhs, id=11)
}"#,
        &[4, 8, 4, 13],
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Sel {
            default: Some(_),
            ..
        }
    ));
    assert_eq!(
        f.nodes
            .iter()
            .filter(|n| matches!(n.payload, P::Sel { .. }))
            .count(),
        1
    );
}

#[test]
fn matching_priority_default_and_shadowed_tag() {
    // At 0b110 the middle arm wins even though the high arm matches.
    // At 0b000 the default matches.
    let f = check(
        r#"fn f(s: bits[3] id=1) -> bits[1] {
  a: bits[4] = literal(value=5, id=2)
  b: bits[4] = literal(value=7, id=3)
  tag: bits[4] = priority_sel(s, cases=[a, b, a], default=a, id=4)
  ret hit: bits[1] = eq(a, tag, id=5)
}"#,
        &[1, 1, 0, 1, 1, 1, 0, 1],
    );
    // The original tag comparison folds. The only remaining comparison
    // checks that the low two selector bits equal 0b10.
    let P::Unop(Unop::Not, hit) = f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected the inverse of the exceptional case")
    };
    let P::Binop(Binop::Eq, lhs, rhs) = f.get_node(hit).payload else {
        panic!("expected a priority test")
    };
    assert_eq!(f.get_node_ty(lhs), &Type::Bits(2));
    assert_eq!(f.get_node_ty(rhs), &Type::Bits(2));
}

#[test]
fn keep_one_dynamic_operation_in_the_default_arm() {
    let f = check(
        r#"fn f(x: bits[3] id=1) -> bits[3] {
  s: bits[2] = bit_slice(x, start=0, width=2, id=2)
  one: bits[3] = literal(value=1, id=3)
  two: bits[3] = literal(value=2, id=4)
  three: bits[3] = literal(value=3, id=5)
  v: bits[3] = sel(s, cases=[one, two, three], default=x, id=6)
  ret out: bits[3] = add(v, two, id=7)
}"#,
        &[3, 4, 5, 5, 3, 4, 5, 1],
    );
    let P::Sel {
        cases,
        default: Some(default),
        ..
    } = &f.get_node(f.ret_node_ref.unwrap()).payload
    else {
        panic!("expected the dynamic add in the default arm")
    };
    assert!(matches!(
        f.get_node(*default).payload,
        P::Binop(Binop::Add, ..)
    ));
    assert!(
        cases
            .iter()
            .all(|&r| matches!(f.get_node(r).payload, P::Literal(_)))
    );
}

#[test]
fn avoid_duplicating_work_for_two_dynamic_arms() {
    let f = check(
        r#"fn f(x: bits[3] id=1) -> bits[3] {
  s: bits[2] = bit_slice(x, start=0, width=2, id=2)
  one: bits[3] = literal(value=1, id=3)
  flipped: bits[3] = not(x, id=4)
  v: bits[3] = sel(s, cases=[x, flipped, one, one], id=5)
  ret out: bits[3] = add(v, one, id=6)
}"#,
        &[1, 7, 2, 2, 5, 3, 2, 2],
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Binop(Binop::Add, ..)
    ));
}

#[test]
fn only_sink_through_a_shared_select_when_all_results_fold() {
    for (arm, expected) in [
        ("x", [1, 10, 19, 10, 37, 10, 55, 10]),
        ("two", [19, 10, 19, 10, 19, 10, 19, 10]),
    ] {
        let f = check(
            &format!(
                r#"fn f(x: bits[3] id=1) -> bits[6] {{
  s: bits[1] = bit_slice(x, start=0, width=1, id=2)
  one: bits[3] = literal(value=1, id=3)
  two: bits[3] = literal(value=2, id=4)
  v: bits[3] = sel(s, cases=[{arm}, one], id=5)
  next: bits[3] = add(v, one, id=6)
  ret out: bits[6] = concat(v, next, id=7)
}}"#
            ),
            &expected,
        );
        let has_add = f
            .nodes
            .iter()
            .any(|n| matches!(n.payload, P::Binop(Binop::Add, ..)));
        assert_eq!(has_add, arm == "x");
    }
}

#[test]
fn keep_different_selectors_independent() {
    let f = check(
        r#"fn f(x: bits[2] id=1) -> bits[3] {
  lo: bits[1] = bit_slice(x, start=0, width=1, id=2)
  hi: bits[1] = bit_slice(x, start=1, width=1, id=3)
  a: bits[3] = literal(value=3, id=4)
  b: bits[3] = literal(value=1, id=5)
  c: bits[3] = literal(value=5, id=6)
  d: bits[3] = literal(value=7, id=7)
  lhs: bits[3] = sel(lo, cases=[a, b], id=8)
  rhs: bits[3] = sel(hi, cases=[c, d], id=9)
  ret out: bits[3] = sub(lhs, rhs, id=10)
}"#,
        &[6, 4, 4, 2],
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Binop(Binop::Sub, ..)
    ));
}

#[test]
fn one_hot_select_can_match_only_after_combining_arms() {
    let f = check(
        r#"fn f(s: bits[2] id=1) -> bits[1] {
  a: bits[2] = literal(value=1, id=2)
  b: bits[2] = literal(value=2, id=3)
  c: bits[2] = literal(value=3, id=4)
  tag: bits[2] = one_hot_sel(s, cases=[a, b], id=5)
  ret hit: bits[1] = eq(tag, c, id=6)
}"#,
        &[0, 0, 0, 1],
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Binop(Binop::Eq, ..)
    ));
}

#[test]
fn keep_widening_outside_the_select() {
    let f = check(
        r#"fn f(s: bits[1] id=1) -> bits[65] {
  a: bits[3] = literal(value=3, id=2)
  b: bits[3] = literal(value=5, id=3)
  tag: bits[3] = sel(s, cases=[a, b], id=4)
  ret out: bits[65] = zero_ext(tag, new_bit_count=65, id=5)
}"#,
        &[3, 5],
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::ZeroExt { .. }
    ));
}

#[test]
fn select_kind_is_part_of_the_match() {
    // At selector 0b11 an ordinary select takes the default, while a priority
    // select takes its first case. Both selectors use the same two bits.
    let f = check(
        r#"fn f(s: bits[2] id=1) -> bits[4] {
  a: bits[4] = literal(value=2, id=2)
  b: bits[4] = literal(value=5, id=3)
  c: bits[4] = literal(value=8, id=4)
  x: bits[4] = sel(s, cases=[a, b], default=c, id=5)
  y: bits[4] = priority_sel(s, cases=[a, b], default=c, id=6)
  ret result: bits[4] = add(x, y, id=7)
}"#,
        &[10, 7, 13, 10],
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Binop(Binop::Add, ..)
    ));
}

#[test]
fn count_the_default_when_limiting_sinks_through_a_shared_decoder() {
    // Eight cases times eight uses fits the limit of 64 exactly. Including
    // the default would require folding 72 arms, so keep one shared decoder.
    let f = check(
        r#"fn f(s: bits[8] id=1) -> bits[8] {
  a: bits[4] = literal(value=0, id=2)
  b: bits[4] = literal(value=1, id=3)
  c: bits[4] = literal(value=2, id=4)
  d: bits[4] = literal(value=3, id=5)
  e: bits[4] = literal(value=4, id=6)
  f: bits[4] = literal(value=5, id=7)
  g: bits[4] = literal(value=6, id=8)
  h: bits[4] = literal(value=7, id=9)
  i: bits[4] = literal(value=8, id=10)
  op: bits[4] = priority_sel(s, cases=[a, b, c, d, e, f, g, h], default=i, id=11)
  t0: bits[1] = eq(op, a, id=12)
  t1: bits[1] = eq(op, b, id=13)
  t2: bits[1] = eq(op, c, id=14)
  t3: bits[1] = eq(op, d, id=15)
  t4: bits[1] = eq(op, e, id=16)
  t5: bits[1] = eq(op, f, id=17)
  t6: bits[1] = eq(op, g, id=18)
  t7: bits[1] = eq(op, h, id=19)
  ret out: bits[8] = concat(t7, t6, t5, t4, t3, t2, t1, t0, id=20)
}"#,
        &(0..256u64)
            .map(|s| s & s.wrapping_neg())
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        f.nodes
            .iter()
            .filter(|n| matches!(n.payload, P::PrioritySel { .. }))
            .count(),
        1
    );
}

#[test]
fn combine_projected_priority_fields_before_simplifying_each_field() {
    // The fields indicate which case won. Their OR tests for any match,
    // including when both selector bits are set.
    let f = check(
        r#"fn f(s: bits[2] id=1) -> bits[1] {
  a: (bits[1], bits[1]) = literal(value=(1, 0), id=2)
  b: (bits[1], bits[1]) = literal(value=(0, 1), id=3)
  z: (bits[1], bits[1]) = literal(value=(0, 0), id=4)
  pick: (bits[1], bits[1]) = priority_sel(s, cases=[a, b], default=z, id=5)
  x: bits[1] = tuple_index(pick, index=0, id=6)
  y: bits[1] = tuple_index(pick, index=1, id=7)
  ret result: bits[1] = or(x, y, id=8)
}"#,
        &[0, 1, 1, 1],
    );
    assert_eq!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Unop(Unop::OrReduce, f.params[0])
    );
}

#[test]
fn combine_priority_selects_before_simplifying_boolean_prefixes() {
    for (op, first, rest, expected) in [
        ("or", 1, 0, [0, 1, 1, 1, 0, 1, 1, 1]),
        ("and", 0, 1, [1, 0, 0, 0, 1, 0, 0, 0]),
    ] {
        let f = check(
            &format!(
                r#"fn f(s: bits[3] id=1) -> bits[1] {{
  a: bits[1] = literal(value={first}, id=2)
  b: bits[1] = literal(value={rest}, id=3)
  x: bits[1] = priority_sel(s, cases=[a, b, b], default=b, id=4)
  y: bits[1] = priority_sel(s, cases=[b, a, b], default=b, id=5)
  ret result: bits[1] = {op}(x, y, id=6)
}}"#
            ),
            &expected,
        );
        assert!(
            !f.nodes
                .iter()
                .any(|n| matches!(n.payload, P::PrioritySel { .. }))
        );
    }
}

/// Include the priority collision (s=3) and the default arm (s=0).
fn check_tuple(source: &str) -> Fn {
    let before = Parser::new(source).parse_fn().unwrap();
    let mut f = before.clone();
    let mut id = 0;
    optimize_graph(
        &mut f.graph,
        &mut f.params,
        f.ret_node_ref.as_mut_slice(),
        &mut id,
    );
    for s in 0..4 {
        let inputs = [
            IrValue::make_ubits(2, s).unwrap(),
            IrValue::make_ubits(8, 42).unwrap(),
            IrValue::make_ubits(8, 107).unwrap(),
        ];
        assert_eq!(eval_fn(&before, &inputs), eval_fn(&f, &inputs));
    }
    f
}

#[test]
fn project_only_the_observed_nested_field() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[8] {
  ab: (bits[8], bits[8]) = tuple(a, b, id=4)
  ba: (bits[8], bits[8]) = tuple(b, a, id=5)
  x: (bits[8], (bits[8], bits[8])) = tuple(a, ab, id=6)
  y: (bits[8], (bits[8], bits[8])) = tuple(b, ba, id=7)
  z: (bits[8], (bits[8], bits[8])) = literal(value=(10, (11, 12)), id=8)
  pick: (bits[8], (bits[8], bits[8])) = priority_sel(s, cases=[x, y], default=z, id=9)
  pair: (bits[8], bits[8]) = tuple_index(pick, index=1, id=10)
  ret result: bits[8] = tuple_index(pair, index=0, id=11)
}"#,
    );
    // Node zero is the empty tuple sentinel.
    assert!(!f.nodes[1..].iter().any(|n| matches!(n.ty, Type::Tuple(_))));
    let P::PrioritySel { cases, .. } = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected a scalar priority select")
    };
    assert_eq!(cases, &f.params[1..]);
}

#[test]
fn full_result_forwards_common_fields_and_keeps_priority() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> (bits[8], bits[8]) {
  c: bits[8] = literal(value=9, id=4)
  aa: (bits[8], bits[8]) = tuple(a, a, id=5)
  ab: (bits[8], bits[8]) = tuple(a, b, id=6)
  ac: (bits[8], bits[8]) = tuple(a, c, id=7)
  ret result: (bits[8], bits[8]) = priority_sel(s, cases=[aa, ab], default=ac, id=8)
}"#,
    );
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected a tuple result")
    };
    assert_eq!(fields[0], f.params[1]);
    assert!(matches!(
        f.get_node(fields[1]).payload,
        P::PrioritySel { .. }
    ));
}

#[test]
fn sparse_fields_respect_overlapping_priority_bits_and_the_default() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> (bits[8], bits[8], bits[8]) {
  x: (bits[8], bits[8], bits[8]) = tuple(a, b, b, id=4)
  y: (bits[8], bits[8], bits[8]) = tuple(b, a, b, id=5)
  z: (bits[8], bits[8], bits[8]) = tuple(a, a, a, id=6)
  ret pick: (bits[8], bits[8], bits[8]) = priority_sel(s, cases=[x, y], default=z, id=7)
}"#,
    );
    assert!(
        !f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::PrioritySel { .. }))
    );
    assert!(
        f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::Binop(Binop::Eq, ..)))
    );
}

#[test]
fn split_returned_nested_tuples_when_the_default_reuses_an_arm() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> (bits[8], bits[8], bits[8], (bits[8], bits[8])) {
  aa: (bits[8], bits[8]) = tuple(a, a, id=4)
  ab: (bits[8], bits[8]) = tuple(a, b, id=5)
  bb: (bits[8], bits[8]) = tuple(b, b, id=6)
  x: (bits[8], bits[8], bits[8], (bits[8], bits[8])) = tuple(a, b, a, aa, id=7)
  y: (bits[8], bits[8], bits[8], (bits[8], bits[8])) = tuple(a, b, b, ab, id=8)
  z: (bits[8], bits[8], bits[8], (bits[8], bits[8])) = tuple(a, b, b, bb, id=9)
  pick: (bits[8], bits[8], bits[8], (bits[8], bits[8])) = priority_sel(s, cases=[x, y], default=x, id=10)
  one: bits[2] = literal(value=1, id=11)
  override: bits[1] = eq(s, one, id=12)
  ret result: (bits[8], bits[8], bits[8], (bits[8], bits[8])) = sel(override, cases=[pick, z], id=13)
}"#,
    );
    assert!(!f.nodes.iter().any(|n| {
        matches!(n.ty, Type::Tuple(_)) && matches!(n.payload, P::Sel { .. } | P::PrioritySel { .. })
    }));
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected a tuple result");
    };
    assert_eq!(&fields[..2], &f.params[1..]);
}

#[test]
fn merge_equivalent_arms_before_pricing_a_tuple_split() {
    // Each constructor is initially single-use. Once CSE reveals the two
    // repeated arms, separate selects would duplicate the dense case list.
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> (bits[8], bits[8]) {
  ab: (bits[8], bits[8]) = tuple(a, b, id=4)
  ba: (bits[8], bits[8]) = tuple(b, a, id=5)
  ab2: (bits[8], bits[8]) = tuple(a, b, id=6)
  ba2: (bits[8], bits[8]) = tuple(b, a, id=7)
  ret pick: (bits[8], bits[8]) = sel(s, cases=[ab, ba, ba2, ab2], id=8)
}"#,
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Sel { .. }
    ));
}

#[test]
fn project_multiple_fields_with_default() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> (bits[8], bits[8]) {
  aa: (bits[8], bits[8]) = tuple(a, a, id=4)
  ab: (bits[8], bits[8]) = tuple(a, b, id=5)
  pick: (bits[8], bits[8]) = sel(s, cases=[aa, ab], default=ab, id=6)
  x: bits[8] = tuple_index(pick, index=0, id=7)
  y: bits[8] = tuple_index(pick, index=1, id=8)
  ret result: (bits[8], bits[8]) = tuple(y, x, id=9)
}"#,
    );
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected a tuple result")
    };
    assert_eq!(fields[1], f.params[1]);
    assert!(matches!(f.get_node(fields[0]).payload, P::Sel { .. }));
}

#[test]
fn split_a_chain_of_exclusive_constructors_in_one_pass() {
    let mut f = Parser::new(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> (bits[8], bits[8]) {
  aa: (bits[8], bits[8]) = tuple(a, a, id=4)
  ab: (bits[8], bits[8]) = tuple(a, b, id=5)
  ba: (bits[8], bits[8]) = tuple(b, a, id=6)
  low: bits[1] = bit_slice(s, start=0, width=1, id=7)
  high: bits[1] = bit_slice(s, start=1, width=1, id=8)
  inner: (bits[8], bits[8]) = sel(low, cases=[aa, ab], id=9)
  ret outer: (bits[8], bits[8]) = sel(high, cases=[inner, ba], id=10)
}"#,
    )
    .parse_fn()
    .unwrap();
    let mut last_id = 10;
    let max_nodes = f.nodes.len() + 4;
    assert!(sink_tuple_projections(
        &mut f.graph,
        &mut f.params,
        f.ret_node_ref.as_mut_slice(),
        &mut last_id,
        max_nodes,
    ));
    assert!(f.nodes.len() <= max_nodes);
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Tuple(_)
    ));
}

#[test]
fn keep_a_single_projection_after_a_chain_of_selections() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[8] {
  aa: (bits[8], bits[8]) = tuple(a, a, id=4)
  ab: (bits[8], bits[8]) = tuple(a, b, id=5)
  low: bits[1] = bit_slice(s, start=0, width=1, id=6)
  high: bits[1] = bit_slice(s, start=1, width=1, id=7)
  inner: (bits[8], bits[8]) = sel(low, cases=[aa, ab], id=8)
  outer: (bits[8], bits[8]) = priority_sel(high, cases=[aa], default=inner, id=9)
  ret field: bits[8] = tuple_index(outer, index=1, id=10)
}"#,
    );
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::TupleIndex { index: 1, .. }
    ));
}

#[test]
fn keep_chained_selections_when_every_field_is_observed() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> bits[16] {
  aa: (bits[8], bits[8]) = tuple(a, a, id=4)
  ab: (bits[8], bits[8]) = tuple(a, b, id=5)
  low: bits[1] = bit_slice(s, start=0, width=1, id=6)
  high: bits[1] = bit_slice(s, start=1, width=1, id=7)
  inner: (bits[8], bits[8]) = sel(low, cases=[aa, ab], id=8)
  outer: (bits[8], bits[8]) = sel(high, cases=[inner, aa], id=9)
  x: bits[8] = tuple_index(outer, index=0, id=10)
  y: bits[8] = tuple_index(outer, index=1, id=11)
  ret result: bits[16] = concat(x, y, id=12)
}"#,
    );
    assert_eq!(
        f.nodes
            .iter()
            .filter(|n| matches!(n.ty, Type::Tuple(_)) && matches!(n.payload, P::Sel { .. }))
            .count(),
        2
    );
}

#[test]
fn preserve_selection_with_a_whole_tuple_user_and_shared_arms() {
    let f = check_tuple(
        r#"fn f(s: bits[2] id=1, a: bits[8] id=2, b: bits[8] id=3) -> ((bits[8], bits[8]), bits[8]) {
  aa: (bits[8], bits[8]) = tuple(a, a, id=4)
  ab: (bits[8], bits[8]) = tuple(a, b, id=5)
  pick: (bits[8], bits[8]) = sel(s, cases=[aa, ab], default=ab, id=6)
  x: bits[8] = tuple_index(pick, index=0, id=7)
  ret result: ((bits[8], bits[8]), bits[8]) = tuple(pick, x, id=8)
}"#,
    );
    assert!(
        f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::TupleIndex { .. }))
    );
}
