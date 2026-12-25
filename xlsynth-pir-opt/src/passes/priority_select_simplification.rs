// SPDX-License-Identifier: Apache-2.0

//! Simplify priority selects after combining operations on matching arms.
//! Bit zero wins, even when higher-numbered selector bits are also set.

use super::{
    append_operation, bitvector_wiring::Slice, rebuild_graph_with_insertions,
    simplify::match_literal_bits,
};
use smallvec::SmallVec;
use xlsynth_pir::ir::{Binop, NaryOp, Node, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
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

/// The predicate differs from its default on exactly the first `width`
/// cases. A true default requires NOR instead of OR.
struct PriorityPrefix {
    selector: NodeRef,
    width: usize,
    invert: bool,
}

impl PriorityPrefix {
    /// Both a Boolean select and a membership test on selected tags define
    /// one Boolean per arm. A hit after a gap could be shadowed by the gap.
    fn find(
        selector: NodeRef,
        cases: &[NodeRef],
        default: NodeRef,
        predicate: impl Fn(NodeRef) -> Option<bool>,
    ) -> Option<Self> {
        let invert = predicate(default)?;
        let mut width = 0;
        for (index, &arm) in cases.iter().enumerate() {
            if predicate(arm)? != invert {
                if index != width {
                    return None;
                }
                width += 1;
            }
        }
        Some(Self {
            selector,
            width,
            invert,
        })
    }

    /// Recognize `(tag == A) | (tag == B) | ...` directly when sharing
    /// prevents sinking all of the comparisons into the tag selection.
    fn match_membership(g: &NodeGraph, args: &[NodeRef]) -> Option<Self> {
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

        if cases.len() >= MAX_ARMS || args.len() > MAX_ARMS {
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

        Self::find(*selector, cases, *default, |arm| {
            Some(tags.contains(&match_literal_bits(g, arm)?))
        })
    }

    /// Reuse individual selector bits without inserting any nodes.
    fn fold_existing_bits(&self, g: &NodeGraph) -> Option<P> {
        if self.width == 0 {
            return Some(P::Literal(IrValue::bool(self.invert)));
        }
        let P::Nary(NaryOp::Concat, parts) = &g.get_node(self.selector).payload else {
            return None;
        };
        // Concat is MSB first. The lowest selector bit wins.
        let hits = &parts[parts.len().checked_sub(self.width)?..];
        if !hits.iter().all(|&r| g.get_node_ty(r) == &Type::Bits(1)) {
            return None;
        }
        let invert = self.invert;
        Some(match hits {
            &[bit] => P::Unop(if invert { Unop::Not } else { Unop::Identity }, bit),
            _ => P::Nary(if invert { NaryOp::Nor } else { NaryOp::Or }, hits.to_vec()),
        })
    }

    /// Reduce a slice of the packed selector when individual bits are
    /// unavailable.
    fn emit(self, g: &mut NodeGraph, node: &Node, last_id: &mut usize) -> P {
        if let Some(result) = self.fold_existing_bits(g) {
            return result;
        }
        let Self {
            selector,
            width,
            invert,
        } = self;
        let low = Slice {
            arg: selector,
            start: 0,
            width,
        }
        .emit(g, &node.pos, last_id);
        if width == 1 {
            return P::Unop(if invert { Unop::Not } else { Unop::Identity }, low);
        }
        let any = P::Unop(Unop::OrReduce, low);
        if invert {
            let hit = append_operation(g, Type::Bits(1), any, &node.pos, last_id);
            P::Unop(Unop::Not, hit)
        } else {
            any
        }
    }
}

/// Eliminate a tag before map formation when its membership test can
/// be expressed with existing operands alone.
pub(super) fn fold_tag_membership(g: &NodeGraph, args: &[NodeRef]) -> Option<P> {
    PriorityPrefix::match_membership(g, args)?.fold_existing_bits(g)
}

/// A single alternative to the default, selected by one winning case or
/// by any of the first `width` cases. The result may have any type.
#[derive(Clone, Copy)]
enum SparsePrioritySelect {
    Single(usize),
    Prefix(usize),
}

impl SparsePrioritySelect {
    fn find(cases: &[NodeRef], default: NodeRef) -> Option<Self> {
        let mut distinct = cases.iter().enumerate().filter(|(_, r)| **r != default);
        let (index, case) = distinct.next()?;
        if index != 0 {
            return distinct.next().is_none().then_some(Self::Single(index));
        }

        // A gap would let a higher-priority default arm mask a later hit.
        let mut width = 1;
        for (i, other) in distinct {
            if i != width || other != case {
                return None;
            }
            width += 1;
        }
        Some(Self::Prefix(width))
    }

    /// A prefix needs a reduction and at most one slice. A single
    /// lower-priority arm needs a slice, a constant and a comparison.
    fn extra_nodes(self, case_count: usize) -> usize {
        match self {
            Self::Prefix(width) => 1 + usize::from(width > 1 && width < case_count),
            Self::Single(_) => 3,
        }
    }

    /// Select the exceptional value only when its case wins. For case i
    /// the low i+1 bits must equal 1 << i, even if later bits are also set.
    fn emit(self, g: &mut NodeGraph, node: &Node, last_id: &mut usize) -> P {
        let P::PrioritySel {
            selector,
            ref cases,
            default: Some(default),
        } = node.payload
        else {
            unreachable!("planned sparse priority select")
        };
        let (predicate, case) = match self {
            Self::Prefix(width) => {
                let prefix = PriorityPrefix {
                    selector,
                    width,
                    invert: false,
                };
                let hit = match prefix.emit(g, node, last_id) {
                    P::Unop(Unop::Identity, bit) => bit,
                    p => append_operation(g, Type::Bits(1), p, &node.pos, last_id),
                };
                (hit, cases[0])
            }
            Self::Single(index) => {
                let width = index + 1;
                let low = Slice {
                    arg: selector,
                    start: 0,
                    width,
                }
                .emit(g, &node.pos, last_id);
                let value = IrBits::from_lsb_fn(width, |bit| bit == index);
                let target = append_operation(
                    g,
                    Type::Bits(width),
                    P::Literal(IrValue::Bits(value)),
                    &node.pos,
                    last_id,
                );
                let hit = append_operation(
                    g,
                    Type::Bits(1),
                    P::Binop(Binop::Eq, low, target),
                    &node.pos,
                    last_id,
                );
                (hit, cases[index])
            }
        };
        P::Sel {
            selector: predicate,
            cases: vec![default, case],
            default: None,
        }
    }
}

/// A planned replacement of a priority select or a predicate on its result.
enum Rewrite {
    Prefix(PriorityPrefix),
    Sparse(SparsePrioritySelect),
}

impl Rewrite {
    fn find(g: &NodeGraph, node: &Node) -> Option<Self> {
        match &node.payload {
            P::PrioritySel {
                selector,
                cases,
                default: Some(d),
            } => {
                if node.ty == Type::Bits(1)
                    && let Some(prefix) = PriorityPrefix::find(*selector, cases, *d, |arm| {
                        Some(!match_literal_bits(g, arm)?.is_zero())
                    })
                {
                    return Some(Self::Prefix(prefix));
                }
                SparsePrioritySelect::find(cases, *d).map(Self::Sparse)
            }
            P::Nary(NaryOp::Or, args) if node.ty == Type::Bits(1) => {
                PriorityPrefix::match_membership(g, args).map(Self::Prefix)
            }
            _ => None,
        }
    }
}

/// Collect rewrites against one snapshot, then insert all predicates in
/// dependency order. Avoid rebuilding graphs with no matches.
pub(super) fn simplify(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    max_nodes: usize,
) -> bool {
    let mut plans = Vec::new();
    let mut extra = 0;
    let mut spare = max_nodes.saturating_sub(g.nodes.len());
    for (i, node) in g.nodes.iter().enumerate() {
        let Some(plan) = Rewrite::find(g, node) else {
            continue;
        };
        match &plan {
            Rewrite::Prefix(_) => extra += 2,
            Rewrite::Sparse(sparse) => {
                let P::PrioritySel { cases, .. } = &node.payload else {
                    unreachable!("sparse rewrite requires a priority select")
                };
                let cost = sparse.extra_nodes(cases.len());
                if cost > spare {
                    continue;
                }
                spare -= cost;
                extra += cost;
            }
        }
        plans.push((i, plan));
    }
    if plans.is_empty() {
        return false;
    }
    let mut plans = plans.into_iter().peekable();
    rebuild_graph_with_insertions(g, params, roots, extra, |g, i, node, mapping| {
        if let Some((_, plan)) = plans.next_if(|(index, _)| *index == i) {
            let result = match plan {
                Rewrite::Prefix(mut prefix) => {
                    prefix.selector = mapping[prefix.selector.index];
                    prefix.emit(g, node, last_id)
                }
                Rewrite::Sparse(sparse) => sparse.emit(g, node, last_id),
            };
            node.replace_payload(result);
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::simplify::optimize_graph;
    use xlsynth_pir::{ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    fn parse_membership_test(selector: &str, cases: &str, default: &str) -> Fn {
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
        Parser::new(&source).parse_fn().unwrap()
    }

    #[test]
    fn fold_tag_membership_before_map_formation() {
        let mut f = parse_membership_test("r, q, p", "a, b, c", "c");
        crate::passes::simplify::simplify_callee_for_map(&mut f, &mut 0);
        assert_eq!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Nary(NaryOp::Or, vec![f.params[1], f.params[0]])
        );
    }

    /// Exercise collisions as well as the all-zero selector.
    fn check(selector: &str, cases: &str, default: &str) -> Fn {
        let before = parse_membership_test(selector, cases, default);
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
    fn simplify_membership_even_when_the_decoder_is_too_shared_to_sink() {
        // 33 arms and two users exceed the scalar sinking limit. Test both
        // polarities of the same prefix on a packed selector.
        for (prefix, fallback) in [(["a", "b"], "c"), (["c", "c"], "a")] {
            let mut cases = [fallback; 32];
            cases[..2].copy_from_slice(&prefix);
            let source = format!(
                r#"fn f(s: bits[32] id=1) -> bits[1] {{
  a: bits[2] = literal(value=0, id=2)
  b: bits[2] = literal(value=1, id=3)
  c: bits[2] = literal(value=2, id=4)
  tag: bits[2] = priority_sel(s, cases=[{}], default={fallback}, id=5)
  x: bits[1] = eq(tag, a, id=6)
  y: bits[1] = eq(b, tag, id=7)
  ret member: bits[1] = or(x, y, id=8)
}}"#,
                cases.join(", ")
            );
            let before = Parser::new(&source).parse_fn().unwrap();
            let mut f = before.clone();
            optimize_graph(
                &mut f.graph,
                &mut f.params,
                f.ret_node_ref.as_mut_slice(),
                &mut 0,
            );
            for value in [0, 1, 2, 3, 4, 5, 1 << 31, 0xffff_ffff] {
                let args = [IrValue::make_ubits(32, value).unwrap()];
                assert_eq!(eval_fn(&before, &args), eval_fn(&f, &args), "{value}");
            }
            assert!(
                !f.nodes
                    .iter()
                    .any(|node| matches!(node.payload, P::PrioritySel { .. }))
            );
        }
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
