// SPDX-License-Identifier: Apache-2.0

//! Flatten single-use bitwise reductions and split them at the union of
//! their operands' field boundaries. Zero padding is implicit in the sweep.

use super::bitvector_wiring::Slice;
use super::simplify::{is_zero, make_zero};
use super::{append_operation, rebuild_graph_with_insertions};
use smallvec::SmallVec;
use std::collections::BTreeMap;
use xlsynth_pir::ir::{NaryOp as N, NodeGraph, NodePayload as P, NodeRef, PosData, Type};
use xlsynth_pir::live_graph::compute_live_use_counts;

fn match_bitwise_nary(p: &P) -> Option<(N, &[NodeRef])> {
    match p {
        P::Nary(op @ (N::And | N::Or | N::Xor), args) => Some((*op, args)),
        _ => None,
    }
}

/// The source occupies [lo, hi) in one operand. A zero extension changes
/// the offset of the following field without contributing padding bits.
#[derive(Clone, Copy)]
struct Span {
    source: NodeRef,
    lo: usize,
    hi: usize,
}

/// All inputs to one output field. An empty list denotes constant zero.
struct Field {
    width: usize,
    parts: SmallVec<[Slice; 2]>,
}

/// Collect only nonzero regions. Within each operand, spans never overlap.
fn collect_spans(g: &NodeGraph, args: &[NodeRef], visits: &mut usize) -> Option<Vec<Span>> {
    let mut spans = Vec::new();
    for &r in args {
        let fields = match &g.get_node(r).payload {
            P::Nary(N::Concat, parts) => parts.as_slice(),
            P::ZeroExt { .. } => std::slice::from_ref(&r),
            _ => return None,
        };
        // Bound repeated inspection of a large concat shared by many
        // reductions, including candidates that end up too dense to split.
        *visits = visits.checked_sub(fields.len())?;
        let mut lo = 0;
        for &part in fields.iter().rev() {
            let source = match g.get_node(part).payload {
                P::ZeroExt { arg, .. } => arg,
                _ => part,
            };
            let hi = lo + g.get_node_ty(source).bit_count();
            if hi > lo && !is_zero(g, source) {
                spans.push(Span { lo, hi, source });
            }
            lo += g.get_node_ty(part).bit_count();
        }
    }
    spans.sort_unstable_by_key(|span| span.lo);
    Some(spans)
}

/// Visit starts and ends in order. The active set contains only contributing
/// inputs, so a sparse pack never walks all operands for each gap. The second
/// key preserves multiplicity even for identical XOR operands.
fn plan_fields(
    g: &NodeGraph,
    op: N,
    args: &[NodeRef],
    space: &mut usize,
    visits: &mut usize,
) -> Option<Vec<Field>> {
    if args.len() < 2 {
        return None;
    }
    let spans = collect_spans(g, args, visits)?;
    let width = g.get_node_ty(args[0]).bit_count();
    let mut active = BTreeMap::new();
    let mut starts = spans.into_iter().enumerate().peekable();
    let mut fields = Vec::new();
    let mut remaining = *space;
    let mut lo = 0;
    while lo < width {
        while active
            .first_key_value()
            .is_some_and(|(&(hi, _), _)| hi == lo)
        {
            active.pop_first();
        }
        while let Some((i, span)) = starts.next_if(|(_, span)| span.lo == lo) {
            active.insert((span.hi, i), span);
        }
        let next_start = starts.peek().map_or(width, |(_, span)| span.lo);
        let next_end = active.first_key_value().map_or(width, |(&(hi, _), _)| hi);
        let hi = next_start.min(next_end);
        if lo == 0 && hi == width {
            return None;
        }
        let mut parts = SmallVec::new();
        // For AND, even one absent input forces a zero field. For OR and
        // XOR, missing inputs are identities.
        if op != N::And || active.len() == args.len() {
            *visits = visits.checked_sub(active.len())?;
            for span in active.values() {
                if span.lo != lo || span.hi != hi {
                    // A scalar bitwise operation fits in one instruction.
                    // Split it only when all the fields can be reused.
                    if width <= u64::BITS as usize {
                        return None;
                    }
                    remaining = remaining.checked_sub(1)?;
                }
                parts.push(Slice {
                    arg: span.source,
                    start: lo - span.lo,
                    width: hi - lo,
                });
            }
        }
        // A zero literal or a reduction needs a new node. A single source
        // can be used directly.
        if parts.len() != 1 {
            remaining = remaining.checked_sub(1)?;
        }
        fields.push(Field {
            width: hi - lo,
            parts,
        });
        lo = hi;
    }
    if fields.is_empty() {
        return None;
    }
    *space = remaining;
    Some(fields)
}

/// Emit high fields first, remapping the planned sources to the rebuilt graph.
fn distribute_over_concat(
    g: &mut NodeGraph,
    op: N,
    fields: Vec<Field>,
    mapping: &[NodeRef],
    last_id: &mut usize,
    pos: &Option<PosData>,
) -> P {
    let mut result = Vec::with_capacity(fields.len());
    for field in fields.into_iter().rev() {
        let ty = Type::Bits(field.width);
        let parts: SmallVec<[_; 2]> = field
            .parts
            .into_iter()
            .map(|mut slice| {
                slice.arg = mapping[slice.arg.index];
                slice.emit(g, pos, last_id)
            })
            .collect();
        result.push(match parts.as_slice() {
            [] => append_operation(g, ty, make_zero(field.width), pos, last_id),
            [only] => *only,
            _ => append_operation(g, ty, P::Nary(op, parts.into_vec()), pos, last_id),
        });
    }
    P::Nary(N::Concat, result)
}

/// Flatten single-use reductions and plan field splits before inserting any
/// new nodes. Share the expansion budget across reductions.
pub(super) fn simplify(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    max_nodes: usize,
) -> bool {
    if !g
        .nodes
        .iter()
        .any(|n| match_bitwise_nary(&n.payload).is_some())
    {
        return false;
    }
    let Some(mut use_counts) = compute_live_use_counts(g, roots) else {
        return false;
    };
    let mut plans = Vec::new();
    let mut space = max_nodes.saturating_sub(g.nodes.len());
    let initial_space = space;
    // A concat can repeat one source many times. Count live operand edges
    // as well as nodes, allowing one visit to collect and one to emit each
    // field. Keep the limit on newly allocated nodes independent.
    let mut visits = use_counts
        .iter()
        .copied()
        .fold(g.nodes.len(), usize::saturating_add)
        .saturating_mul(2);
    let mut flattened = false;
    // Walk from roots to leaves. A child consumed here is never expanded
    // twice, including diamond graphs and very long reduction chains.
    for i in (0..g.nodes.len()).rev() {
        if use_counts[i] == 0 {
            continue;
        }
        let Some((op, args)) = match_bitwise_nary(&g.nodes[i].payload) else {
            continue;
        };
        let mut stack: Vec<_> = args.iter().rev().copied().collect();
        let mut flat = Vec::with_capacity(args.len());
        while let Some(r) = stack.pop() {
            if use_counts[r.index] == 1
                && let Some((child, inner)) = match_bitwise_nary(&g.get_node(r).payload)
                && child == op
            {
                use_counts[r.index] = 0;
                stack.extend(inner.iter().rev().copied());
            } else {
                flat.push(r);
            }
        }
        if let Some(fields) = plan_fields(g, op, &flat, &mut space, &mut visits) {
            plans.push((i, op, fields));
        }
        if flat != args {
            flattened = true;
            g.nodes[i].replace_payload(P::Nary(op, flat));
        }
    }
    if plans.is_empty() {
        return flattened;
    }
    let mut plans = plans.into_iter().rev().peekable();
    rebuild_graph_with_insertions(
        g,
        params,
        roots,
        initial_space - space,
        |g, i, node, map| {
            if let Some((_, op, fields)) = plans.next_if(|(at, _, _)| *at == i) {
                node.replace_payload(distribute_over_concat(
                    g, op, fields, map, last_id, &node.pos,
                ));
            }
        },
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::{IrValue, ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    fn check(source: &str) -> Fn {
        let before = Parser::new(source).parse_fn().unwrap();
        let mut f = before.clone();
        let mut id = f.nodes.iter().map(|n| n.text_id).max().unwrap();
        simplify(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut id,
            usize::MAX,
        );
        for i in 0..64 {
            let inputs = [i, i * 31 % 64, i ^ 42].map(|x| IrValue::make_ubits(6, x).unwrap());
            assert_eq!(eval_fn(&before, &inputs), eval_fn(&f, &inputs));
        }
        f
    }

    #[test]
    fn split_aligned_fields_with_zeros_and_preserve_order() {
        for op in ["or", "xor", "and"] {
            let f = check(&format!(
                r#"fn f(a: bits[6] id=1, b: bits[6] id=2, c: bits[6] id=3) -> bits[15] {{
  z: bits[6] = literal(value=0, id=4)
  u: bits[3] = bit_slice(a, start=1, width=3, id=5)
  v: bits[3] = bit_slice(c, start=2, width=3, id=6)
  p: bits[15] = concat(a, u, z, id=7)
  q: bits[15] = concat(b, v, c, id=8)
  r: bits[15] = concat(z, u, b, id=9)
  temp: bits[15] = {op}(p, q, id=10)
  ret out: bits[15] = {op}(r, temp, id=11)
}}"#
            ));
            let P::Nary(N::Concat, fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
                panic!("expected concat")
            };
            assert_eq!(fields.len(), 3);
            assert_eq!(
                match_bitwise_nary(&f.get_node(fields[1]).payload)
                    .unwrap()
                    .1
                    .len(),
                3
            );
        }
    }

    #[test]
    #[should_panic(expected = "IR node ID overflow")]
    fn splitting_with_exhausted_node_ids_panics() {
        let mut f = Parser::new(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> bits[16] {
  lhs: bits[16] = concat(a, b, id=3)
  rhs: bits[16] = concat(b, a, id=4)
  ret result: bits[16] = xor(lhs, rhs, id=5)
}"#,
        )
        .parse_fn()
        .unwrap();
        let mut id = usize::MAX;
        simplify(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut id,
            usize::MAX,
        );
    }

    #[test]
    fn dead_user_does_not_prevent_flattening_a_reduction() {
        let f = check(
            r#"fn f(a: bits[6] id=1, b: bits[6] id=2, c: bits[6] id=3) -> bits[6] {
  ab: bits[6] = or(a, b, id=4)
  dead: bits[6] = not(ab, id=5)
  ret out: bits[6] = or(ab, c, id=6)
}"#,
        );
        let out = f.get_node(f.ret_node_ref.unwrap());
        assert_eq!(
            match_bitwise_nary(&out.payload),
            Some((N::Or, f.params.as_slice()))
        );
    }

    #[test]
    fn keep_shared_subexpressions_and_misaligned_fields() {
        let f = check(
            r#"fn f(a: bits[6] id=1, b: bits[6] id=2, c: bits[6] id=3) -> (bits[8], bits[8]) {
  short: bits[2] = literal(value=1, id=4)
  left: bits[8] = concat(a, short, id=5)
  middle: bits[8] = concat(short, b, id=6)
  right: bits[8] = concat(c, short, id=7)
  ab: bits[8] = or(left, middle, id=8)
  abc: bits[8] = or(ab, right, id=9)
  ret out: (bits[8],bits[8]) = tuple(ab, abc, id=10)
}"#,
        );
        let P::Tuple(v) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected a tuple result")
        };
        assert!(matches!(&f.get_node(v[0]).payload, P::Nary(N::Or, _)));
        assert_eq!(
            match_bitwise_nary(&f.get_node(v[1]).payload).unwrap().1[0],
            v[0]
        );
    }
}
