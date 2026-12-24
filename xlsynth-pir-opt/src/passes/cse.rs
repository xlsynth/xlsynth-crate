// SPDX-License-Identifier: Apache-2.0

//! Local common subexpression elimination for pure PIR operations.
//! Keep effectful and unresolved calls, events, parameters and state distinct.

use super::simplify::redirect_aliases;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Unop};

/// Order operands by node index after earlier aliases have been resolved.
fn canonicalize_commutative_operands(payload: &mut P) -> bool {
    match payload {
        P::Binop(op, lhs, rhs) if op.is_commutative() && lhs.index > rhs.index => {
            std::mem::swap(lhs, rhs);
        }
        P::Nary(op, args) if op.is_commutative() && !args.is_sorted_by_key(|r| r.index) => {
            args.sort_unstable_by_key(|r| r.index);
        }
        _ => return false,
    }
    true
}

/// Require an explicit CSE policy for every PIR operation.
fn is_cse_candidate(payload: &P, is_pure: &impl Fn(&str) -> bool) -> bool {
    match payload {
        P::Invoke { .. } | P::Map { .. } | P::CountedFor { .. } => {
            payload.callee_name().is_some_and(is_pure)
        }
        P::Literal(_)
        | P::BitSlice { .. }
        | P::TupleIndex { .. }
        | P::Nary(..)
        | P::Unop(..)
        | P::Binop(..)
        | P::ArrayIndex { .. }
        | P::ArrayUpdate { .. }
        | P::ZeroExt { .. }
        | P::SignExt { .. }
        | P::DynamicBitSlice { .. }
        | P::BitSliceUpdate { .. }
        | P::Tuple(..)
        | P::Array(..)
        | P::ArrayConcat(..)
        | P::ArraySlice { .. }
        | P::Sel { .. }
        | P::PrioritySel { .. }
        | P::Decode { .. }
        | P::Encode { .. }
        | P::ExtCarryOut { .. }
        | P::ExtClz { .. }
        | P::ExtPrioEncode { .. }
        | P::ExtNormalizeLeft { .. }
        | P::ExtMaskLow { .. }
        | P::ExtNaryAdd { .. }
        | P::OneHot { .. }
        | P::OneHotSel { .. } => true,
        P::Nil
        | P::Param
        | P::InputPort { .. }
        | P::OutputPort { .. }
        | P::ExtInoutPort { .. }
        | P::ExtInoutRead { .. }
        | P::ExtInoutDrive { .. }
        | P::ExtInstantiationInout { .. }
        | P::InstantiationInput { .. }
        | P::InstantiationOutput { .. }
        | P::RegisterRead { .. }
        | P::RegisterWrite { .. }
        | P::AfterAll(..)
        | P::Assert { .. }
        | P::Trace { .. }
        | P::Cover { .. } => false,
    }
}

/// Find candidate matches by hash, then confirm equality before forwarding.
fn compute_fingerprint(node: &Node) -> u64 {
    let mut h = DefaultHasher::new();
    node.ty.hash(&mut h);
    node.payload.hash(&mut h);
    h.finish()
}

/// Forward consumers to the earliest equivalent expression in node order.
pub(super) fn eliminate(
    g: &mut NodeGraph,
    roots: &mut [NodeRef],
    is_pure: &impl Fn(&str) -> bool,
) -> bool {
    let mut seen = HashMap::<u64, NodeRef>::new();
    let mut reordered = false;
    let redirected = redirect_aliases(g, roots, |g, r| {
        reordered |= canonicalize_commutative_operands(&mut g.get_node_mut(r).payload);
        let n = g.get_node(r);
        if let P::Unop(Unop::Identity, x) = n.payload {
            return Some(x);
        }
        if !is_cse_candidate(&n.payload, is_pure) {
            return None;
        }
        let prior = *seen.entry(compute_fingerprint(n)).or_insert(r);
        if prior == r {
            return None;
        }
        let other = g.get_node(prior);
        (other.ty == n.ty && other.payload == n.payload).then_some(prior)
    });
    reordered || redirected
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn merge_equal_array_and_tuple_literals() {
        let mut f = Parser::new(
            r#"fn f() -> (bits[4][2], bits[4][2], bits[4][2], (bits[4], bits[4]), (bits[4], bits[4])) {
  a: bits[4][2] = literal(value=[1, 2], id=1)
  b: bits[4][2] = literal(value=[1, 2], id=2)
  c: bits[4][2] = literal(value=[2, 1], id=3)
  x: (bits[4], bits[4]) = literal(value=(1, 2), id=4)
  y: (bits[4], bits[4]) = literal(value=(1, 2), id=5)
  ret out: (bits[4][2], bits[4][2], bits[4][2], (bits[4], bits[4]), (bits[4], bits[4])) = tuple(a, b, c, x, y, id=6)
}"#,
        )
        .parse_fn()
        .unwrap();
        eliminate(&mut f.graph, f.ret_node_ref.as_mut_slice(), &|_| false);
        let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected the result tuple")
        };
        assert_eq!(v[0], v[1]);
        assert_ne!(v[0], v[2]);
        assert_eq!(v[3], v[4]);
    }

    #[test]
    fn canonicalize_after_redirecting_commutative_operands() {
        let mut f = Parser::new(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> (bits[8], bits[8], bits[8], bits[8], bits[16], bits[16]) {
  x: bits[8] = add(b, a, id=3)
  ab: bits[8] = sub(a, b, id=4)
  y: bits[8] = add(a, b, id=5)
  ba: bits[8] = sub(b, a, id=6)
  p: bits[8] = xor(ab, x, a, id=7)
  q: bits[8] = xor(a, ab, y, id=8)
  u: bits[16] = concat(a, b, id=9)
  v: bits[16] = concat(b, a, id=10)
  ret out: (bits[8], bits[8], bits[8], bits[8], bits[16], bits[16]) = tuple(p, q, ab, ba, u, v, id=11)
}"#,
        )
        .parse_fn()
        .unwrap();
        eliminate(&mut f.graph, f.ret_node_ref.as_mut_slice(), &|_| false);
        let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected the result tuple")
        };
        // Redirecting y to x moves it before ab in the canonical order.
        assert_eq!(v[0], v[1]);
        assert_ne!(v[2], v[3]);
        assert_ne!(v[4], v[5]);
    }

    #[test]
    fn merge_matching_encodes_array_concats_and_extensions() {
        for (ty, op, args, other) in [
            ("bits[3]", "encode", "x", "y"),
            ("bits[8][4]", "array_concat", "a, b", "b, a"),
            ("bits[1]", "ext_carry_out", "x, y, cin", "x, x, cin"),
            (
                "bits[8]",
                "ext_normalize_left",
                "x, shift_offset=0, normalized_bit_count=8",
                "x, shift_offset=1, normalized_bit_count=8",
            ),
            ("bits[8]", "ext_mask_low", "x", "y"),
            (
                "bits[8]",
                "ext_nary_add",
                "x, signed=[false], negated=[false]",
                "x, signed=[false], negated=[true]",
            ),
        ] {
            let source = format!(
                r#"fn f(x: bits[8] id=1, y: bits[8] id=2, cin: bits[1] id=3, a: bits[8][2] id=4, b: bits[8][2] id=5) -> ({ty}, {ty}, {ty}) {{
  first: {ty} = {op}({args}, id=6)
  second: {ty} = {op}({args}, id=7)
  other: {ty} = {op}({other}, id=8)
  ret out: ({ty}, {ty}, {ty}) = tuple(first, second, other, id=9)
}}"#
            );
            let mut f = Parser::new(&source).parse_fn().unwrap();
            eliminate(&mut f.graph, f.ret_node_ref.as_mut_slice(), &|_| false);
            let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
                panic!("expected the result tuple")
            };
            assert_eq!(v[0], v[1], "{op}");
            assert_ne!(v[0], v[2], "{op}");
        }
    }

    #[test]
    fn merge_one_hot_nodes_with_matching_priority() {
        let mut f = Parser::new(
            r#"fn f(x: bits[4] id=1) -> (bits[5], bits[5], bits[5]) {
  a: bits[5] = one_hot(x, lsb_prio=true, id=2)
  b: bits[5] = one_hot(x, lsb_prio=false, id=3)
  c: bits[5] = one_hot(x, lsb_prio=false, id=4)
  ret out: (bits[5], bits[5], bits[5]) = tuple(a, b, c, id=5)
}"#,
        )
        .parse_fn()
        .unwrap();
        eliminate(&mut f.graph, f.ret_node_ref.as_mut_slice(), &|_| false);
        let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected the result tuple")
        };
        assert_ne!(v[0], v[1]);
        assert_eq!(v[1], v[2]);
    }

    #[test]
    fn match_operations_and_operands_but_preserve_unknown_calls() {
        let mut f = Parser::new(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> (bits[4], bits[4], bits[4], bits[8], bits[8]) {
  x: bits[8] = add(a, b, id=3)
  y: bits[8] = add(a, b, id=4)
  left: bits[4] = bit_slice(x, start=1, width=4, id=5)
  right: bits[4] = bit_slice(y, start=1, width=4, id=6)
  other: bits[4] = bit_slice(x, start=2, width=4, id=7)
  first: bits[8] = invoke(x, to_apply=helper, id=8)
  second: bits[8] = invoke(y, to_apply=helper, id=9)
  ret out: (bits[4], bits[4], bits[4], bits[8], bits[8]) = tuple(left, right, other, first, second, id=10)
}"#,
        )
        .parse_fn()
        .unwrap();
        eliminate(&mut f.graph, f.ret_node_ref.as_mut_slice(), &|_| false);
        let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected the result tuple")
        };
        assert_eq!(v[0], v[1]);
        assert_ne!(v[0], v[2]);
        assert_ne!(v[3], v[4]);
    }

    #[test]
    fn merge_only_equal_invokes_of_proven_pure_functions() {
        let mut f = Parser::new(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> (bits[8], bits[8], bits[8], bits[8], bits[8], bits[8]) {
  x: bits[8] = invoke(a, b, to_apply=helper, id=3)
  y: bits[8] = invoke(a, b, to_apply=helper, id=4)
  z: bits[8] = invoke(b, a, to_apply=helper, id=5)
  other: bits[8] = invoke(a, b, to_apply=other, id=6)
  first: bits[8] = invoke(a, b, to_apply=log, id=7)
  second: bits[8] = invoke(a, b, to_apply=log, id=8)
  ret out: (bits[8], bits[8], bits[8], bits[8], bits[8], bits[8]) = tuple(x, y, z, other, first, second, id=9)
}"#,
        ).parse_fn().unwrap();
        eliminate(&mut f.graph, f.ret_node_ref.as_mut_slice(), &|name| {
            matches!(name, "helper" | "other")
        });
        let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected the result tuple")
        };
        assert_eq!(v[0], v[1]);
        assert_ne!(v[0], v[2]);
        assert_ne!(v[0], v[3]);
        assert_ne!(v[4], v[5]);
    }
}
