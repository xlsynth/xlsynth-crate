// SPDX-License-Identifier: Apache-2.0

//! Simplify membership tests on tags produced by priority selects.

use smallvec::SmallVec;
use xlsynth_pir::ir::{Binop, NaryOp, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::{IrBits, IrValue};

// Bound the work per test even when many predicates share a large selector.
const MAX_ARMS: usize = 64;

/// Match either spelling of an equality with a literal tag.
fn match_tag_test(g: &NodeGraph, test: NodeRef) -> Option<(NodeRef, &IrBits)> {
    let P::Binop(Binop::Eq, a, b) = g.get_node(test).payload else {
        return None;
    };
    match (&g.get_node(a).payload, &g.get_node(b).payload) {
        (P::PrioritySel { .. }, P::Literal(IrValue::Bits(v))) => Some((a, v)),
        (P::Literal(IrValue::Bits(v)), P::PrioritySel { .. }) => Some((b, v)),
        _ => None,
    }
}

/// If the matching cases form a prefix in priority order, any one of their
/// predicates suffices. Later matches after a gap could be shadowed.
pub(super) fn simplify(g: &NodeGraph, args: &[NodeRef]) -> Option<P> {
    let (&first, rest) = args.split_first()?;
    let (tag, value) = match_tag_test(g, first)?;
    let P::PrioritySel {
        selector,
        cases,
        default: Some(default),
    } = &g.get_node(tag).payload
    else {
        return None;
    };
    let P::Nary(NaryOp::Concat, bits) = &g.get_node(*selector).payload else {
        return None;
    };
    if cases.len() > MAX_ARMS || args.len() > MAX_ARMS || cases.len() != bits.len() {
        return None;
    }
    let mut tags = SmallVec::<[&IrBits; 4]>::new();
    tags.push(value);
    for &test in rest {
        let (other, value) = match_tag_test(g, test)?;
        if other != tag {
            return None;
        }
        tags.push(value);
    }
    let matches = |arm| match &g.get_node(arm).payload {
        P::Literal(IrValue::Bits(v)) => Some(tags.contains(&v)),
        _ => None,
    };
    if matches(*default)? {
        return None;
    }
    let mut prefix = 0;
    for (i, &arm) in cases.iter().enumerate() {
        if matches(arm)? {
            if i != prefix {
                return None;
            }
            prefix += 1;
        }
    }
    // The least significant selector bit has highest priority.
    let hits = &bits[bits.len() - prefix..];
    if hits.is_empty() || hits.iter().any(|&r| g.get_node_ty(r) != &Type::Bits(1)) {
        return None;
    }
    if let [hit] = hits {
        return Some(P::Unop(Unop::Identity, *hit));
    }
    Some(P::Nary(NaryOp::Or, hits.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::simplify::optimize_graph;
    use xlsynth_pir::{ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    /// Exercise collisions as well as the all-zero selector.
    fn check(selector: &str, cases: &str, default: &str) -> Fn {
        let source = format!(
            r#"fn f(p: bits[1] id=1, q: bits[1] id=2, r: bits[1] id=3) -> bits[1] {{
  both: bits[1] = and(q, p, id=4)
  s: bits[3] = concat({selector}, id=5)
  a: bits[65] = literal(value=0, id=6)
  b: bits[65] = literal(value=1, id=7)
  c: bits[65] = literal(value=0x10000000000000000, id=8)
  tag: bits[65] = priority_sel(s, cases=[{cases}], default={default}, id=9)
  x: bits[1] = eq(b, tag, id=10)
  y: bits[1] = eq(tag, a, id=11)
  ret member: bits[1] = or(x, y, id=12)
}}"#
        );
        let before = Parser::new(&source).parse_fn().unwrap();
        let mut f = before.clone();
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut 0,
        );
        for i in 0..8 {
            let args = [1, 2, 4].map(|mask| IrValue::bool(i & mask != 0));
            assert_eq!(eval_fn(&before, &args), eval_fn(&f, &args), "{i}");
        }
        f
    }

    #[test]
    fn combine_prefix_and_absorb_a_more_specific_predicate() {
        for selector in ["r, both, p", "r, p, both"] {
            let f = check(selector, "a, b, c", "c");
            assert_eq!(f.ret_node_ref, Some(f.params[0]));
        }
        let f = check("r, q, p", "b, a, c", "c");
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Nary(NaryOp::Or, _)
        ));
        assert!(
            !f.nodes
                .iter()
                .any(|n| matches!(n.payload, P::PrioritySel { .. }))
        );
    }

    #[test]
    fn matching_default_leaves_one_exception() {
        let f = check("r, q, p", "a, b, c", "a");
        assert!(
            !f.nodes
                .iter()
                .any(|n| matches!(n.payload, P::PrioritySel { .. }))
        );
    }

    #[test]
    fn preserve_nonprefix_matches_with_multiple_exceptions() {
        for (cases, default) in [("a, c, b", "c"), ("c, a, b", "c"), ("a, c, c", "a")] {
            let f = check("r, q, p", cases, default);
            assert!(
                f.nodes
                    .iter()
                    .any(|n| matches!(n.payload, P::PrioritySel { .. }))
            );
        }
    }
}
