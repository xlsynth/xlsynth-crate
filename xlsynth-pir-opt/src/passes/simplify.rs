// SPDX-License-Identifier: Apache-2.0

//! Local rewrites after unrolling and inlining. No changes to call policy,
//! event ordering, or the identity and order of graph input/result slots.

use super::{bitwise_simplification, cse, dce, wiring};
use std::collections::HashSet;
use xlsynth_pir::ir::{Binop as B, NaryOp as N, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::ir_eval::fold_literal_node;
use xlsynth_pir::ir_utils::operands;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;
use xlsynth_pir::{IrBits, IrValue};

// Bound work per candidate on long chains of slices and aggregate updates.
const MAX_LOOKBACK: usize = 512;

fn match_literal_bits(g: &NodeGraph, r: NodeRef) -> Option<&IrBits> {
    match &g.get_node(r).payload {
        P::Literal(IrValue::Bits(v)) => Some(v),
        _ => None,
    }
}

/// Recognize only literal zeros. Simplification exposes them to later users.
pub(super) fn is_zero(g: &NodeGraph, r: NodeRef) -> bool {
    match_literal_bits(g, r).is_some_and(IrBits::is_zero)
}

/// Saturate a wide literal index. The operation determines how to treat an
/// out-of-bounds access or shift.
fn get_literal_index(g: &NodeGraph, r: NodeRef) -> Option<usize> {
    Some(ir_bits_to_usize(match_literal_bits(g, r)?).unwrap_or(usize::MAX))
}

fn make_identity(r: NodeRef) -> P {
    P::Unop(Unop::Identity, r)
}

fn make_zero(w: usize) -> P {
    P::Literal(IrValue::Bits(IrBits::zero(w)))
}

fn get_bit_width(g: &NodeGraph, r: NodeRef) -> usize {
    g.get_node_ty(r).bit_count()
}

/// Match a complete reconstruction of one tuple in its original field order.
fn match_tuple_reconstruction(
    g: &NodeGraph,
    fields: &[NodeRef],
    projected_calls: &HashSet<String>,
) -> Option<NodeRef> {
    let P::TupleIndex { tuple, index: 0 } = g.get_node(*fields.first()?).payload else {
        return None;
    };
    let source = g.get_node(tuple);
    if let P::Invoke { to_apply, .. } = &source.payload
        && projected_calls.contains(to_apply)
    {
        return None;
    }
    let Type::Tuple(types) = &source.ty else {
        return None;
    };
    if fields.len() != types.len() {
        return None;
    }
    fields
        .iter()
        .enumerate()
        .all(|(index, &field)| g.get_node(field).payload == P::TupleIndex { tuple, index })
        .then_some(tuple)
}

/// A read clamps to the last element and an out-of-range update does
/// nothing. Clamp the read before comparing its index with each write.
fn simplify_array_read(
    g: &NodeGraph,
    mut array: NodeRef,
    indices: &[NodeRef],
    assumed_in_bounds: bool,
) -> Option<P> {
    let mut rest = indices;
    for _ in 0..MAX_LOOKBACK {
        let Some(&i) = rest.first() else {
            return Some(make_identity(array));
        };
        let Type::Array(ty) = g.get_node_ty(array) else {
            return None;
        };
        let Some(at) = get_literal_index(g, i) else {
            break;
        };
        let at = at.min(ty.element_count.checked_sub(1)?);
        match &g.get_node(array).payload {
            P::Array(values) => array = values[at],
            P::ArrayUpdate {
                array: base,
                value,
                indices: idx,
                ..
            } if idx.len() == 1 => {
                let Some(offset) = get_literal_index(g, idx[0]) else {
                    break;
                };
                if offset != at {
                    array = *base;
                    continue;
                }
                array = *value;
            }
            P::Literal(v) => {
                let mut value = v;
                for &r in rest {
                    let elems = value.as_elements().ok()?;
                    value = &elems[get_literal_index(g, r)?.min(elems.len().checked_sub(1)?)];
                }
                return Some(P::Literal(value.clone()));
            }
            _ => break,
        }
        rest = &rest[1..];
    }
    if rest.is_empty() {
        Some(make_identity(array))
    } else {
        Some(P::ArrayIndex {
            array,
            indices: rest.to_vec(),
            assumed_in_bounds,
        })
    }
}

/// Turn a complete sequence of adjacent fixed-width writes into wiring.
fn rewrite_updates_as_concat(g: &NodeGraph, mut n: NodeRef) -> Option<P> {
    let mut end = get_bit_width(g, n);
    let mut parts = Vec::new();
    while end != 0 && parts.len() < MAX_LOOKBACK {
        let P::BitSliceUpdate {
            arg,
            start,
            update_value,
        } = g.get_node(n).payload
        else {
            return None;
        };
        let at = get_literal_index(g, start)?;
        if at.checked_add(get_bit_width(g, update_value))? != end || at == end {
            return None;
        }
        parts.push(update_value);
        end = at;
        n = arg;
    }
    (end == 0 && !parts.is_empty()).then_some(P::Nary(N::Concat, parts))
}

/// Recognize a word assembled by OR-ing disjoint shifted zero extensions.
/// Require full coverage without gaps, truncation or overlapping lanes.
fn rewrite_or_as_concat(g: &NodeGraph, mut n: NodeRef) -> Option<P> {
    let mut end = get_bit_width(g, n);
    let mut parts = Vec::new();
    loop {
        let (prior, (arg, offset)) = match &g.get_node(n).payload {
            P::Nary(N::Or, args) if args.len() == 2 => {
                let (lhs, rhs) = (args[0], args[1]);
                if let Some(piece) = match_packed_field(g, rhs, end) {
                    (Some(lhs), piece)
                } else {
                    (Some(rhs), match_packed_field(g, lhs, end)?)
                }
            }
            _ => (None, match_packed_field(g, n, end)?),
        };
        parts.push(arg);
        end = offset;
        if end == 0 && prior.is_none() {
            return Some(P::Nary(N::Concat, parts));
        }
        if parts.len() >= MAX_LOOKBACK {
            return None;
        }
        n = prior?;
    }
}

/// Match a zero-extended field whose top bit is just below `end`.
fn match_packed_field(g: &NodeGraph, piece: NodeRef, end: usize) -> Option<(NodeRef, usize)> {
    let (input, offset) = match g.get_node(piece).payload {
        P::Binop(B::Shll, input, amount) => (input, get_literal_index(g, amount)?),
        _ => (piece, 0),
    };
    let P::ZeroExt { arg, .. } = g.get_node(input).payload else {
        return None;
    };
    (offset < end && offset.checked_add(get_bit_width(g, arg))? == end).then_some((arg, offset))
}

/// Trace a slice to its source while the entire field comes from one operand.
fn simplify_slice(
    g: &NodeGraph,
    mut arg: NodeRef,
    mut start: usize,
    width_out: usize,
) -> Option<P> {
    for _ in 0..MAX_LOOKBACK {
        if start == 0 && get_bit_width(g, arg) == width_out {
            return Some(make_identity(arg));
        }
        let end = start.checked_add(width_out)?;
        match &g.get_node(arg).payload {
            P::ZeroExt { arg: base, .. } if start >= get_bit_width(g, *base) => {
                return Some(make_zero(width_out));
            }
            P::BitSliceUpdate {
                arg: base,
                start: offset,
                update_value,
            } => {
                let Some(lo) = get_literal_index(g, *offset) else {
                    break;
                };
                let hi = lo.saturating_add(get_bit_width(g, *update_value));
                if start >= hi || end <= lo {
                    arg = *base;
                } else if start >= lo && end <= hi {
                    arg = *update_value;
                    start -= lo;
                } else {
                    break;
                }
            }
            P::Binop(B::Shrl, base, amount) => {
                if let Some(k) = get_literal_index(g, *amount) {
                    if k >= get_bit_width(g, *base) - start {
                        return Some(make_zero(width_out));
                    }
                    if k > get_bit_width(g, *base) - end {
                        break;
                    }
                    start += k;
                    arg = *base;
                } else if start == 0 {
                    // The dynamic slice has the same overshift zero-fill.
                    return Some(P::DynamicBitSlice {
                        arg: *base,
                        start: *amount,
                        width: width_out,
                    });
                } else {
                    break;
                }
            }
            P::Binop(B::Shll, base, amount) => {
                let Some(k) = get_literal_index(g, *amount) else {
                    break;
                };
                if k >= end {
                    return Some(make_zero(width_out));
                }
                if k > start {
                    break;
                }
                start -= k;
                arg = *base;
            }
            _ => {
                let Some((base, offset)) = wiring::find_slice_source(g, arg, start, width_out)
                else {
                    break;
                };
                arg = base;
                start = offset;
            }
        }
    }
    Some(P::BitSlice {
        arg,
        start,
        width: width_out,
    })
}

/// Recognize a local replacement after all operands have been simplified.
fn simplify_node(g: &NodeGraph, n: NodeRef, projected_calls: &HashSet<String>) -> Option<P> {
    let node = g.get_node(n);
    let w = || node.ty.bit_count();
    match &node.payload {
        P::Tuple(fields) => {
            match_tuple_reconstruction(g, fields, projected_calls).map(make_identity)
        }
        P::TupleIndex { tuple, index } => match &g.get_node(*tuple).payload {
            P::Tuple(fields) => Some(make_identity(fields[*index])),
            _ => None,
        },
        P::Sel {
            selector,
            cases,
            default,
        } => {
            if let Some(i) = get_literal_index(g, *selector) {
                return cases.get(i).copied().or(*default).map(make_identity);
            }
            // CSE makes equal expressions share a reference by the next round.
            let (&first, rest) = cases.split_first()?;
            rest.iter()
                .chain(default)
                .all(|&r| r == first)
                .then_some(make_identity(first))
        }
        P::PrioritySel {
            selector,
            cases,
            default,
        } => {
            let s = match_literal_bits(g, *selector)?;
            let hit = cases
                .iter()
                .enumerate()
                .find(|(i, _)| s.get_bit(*i).unwrap_or(false));
            hit.map(|(_, r)| *r).or(*default).map(make_identity)
        }
        P::ArrayIndex {
            array,
            indices,
            assumed_in_bounds,
        } => simplify_array_read(g, *array, indices, *assumed_in_bounds),
        P::ArrayUpdate {
            array,
            value,
            indices,
            ..
        } => {
            if indices.is_empty() {
                return Some(make_identity(*value));
            }
            let Type::Array(t) = &node.ty else {
                return None;
            };
            if get_literal_index(g, indices[0])? >= t.element_count {
                return Some(make_identity(*array));
            }
            None
        }
        P::BitSlice { arg, start, width } => simplify_slice(g, *arg, *start, *width),
        P::DynamicBitSlice {
            arg,
            start,
            width: count,
        } => {
            let k = get_literal_index(g, *start)?;
            if k >= get_bit_width(g, *arg) {
                return Some(make_zero(*count));
            }
            if *count <= get_bit_width(g, *arg) - k {
                simplify_slice(g, *arg, k, *count)
            } else {
                None
            }
        }
        P::BitSliceUpdate {
            arg,
            start,
            update_value,
        } => {
            let lo = get_literal_index(g, *start)?;
            if lo >= w() {
                return Some(make_identity(*arg));
            }
            if lo == 0 && get_bit_width(g, *update_value) >= w() {
                return simplify_slice(g, *update_value, 0, w());
            }
            rewrite_updates_as_concat(g, n)
        }
        P::Binop(B::Add, x, y) if is_zero(g, *x) => Some(make_identity(*y)),
        P::Binop(B::Add | B::Sub | B::Shll | B::Shrl | B::Shra, x, y) if is_zero(g, *y) => {
            Some(make_identity(*x))
        }
        P::Binop(B::Shll | B::Shrl, _, y) if get_literal_index(g, *y).is_some_and(|k| k >= w()) => {
            Some(make_zero(w()))
        }
        P::Binop(B::Umul | B::Smul, x, y) if is_zero(g, *x) || is_zero(g, *y) => {
            Some(make_zero(w()))
        }
        P::Binop(B::Umul, x, y)
            if match_literal_bits(g, *y).is_some_and(|v| v.equals_u64_value(1))
                && get_bit_width(g, *x) == w() =>
        {
            Some(make_identity(*x))
        }
        P::Binop(B::Umul, x, y)
            if match_literal_bits(g, *x).is_some_and(|v| v.equals_u64_value(1))
                && get_bit_width(g, *y) == w() =>
        {
            Some(make_identity(*y))
        }
        P::Binop(B::Sub, x, y) if x == y => Some(make_zero(w())),
        P::Binop(B::Eq, x, y) if x == y => Some(P::Literal(IrValue::bool(true))),
        P::Binop(B::Ne, x, y) if x == y => Some(make_zero(1)),
        P::Unop(Unop::Not, x) if let P::Unop(Unop::Not, y) = g.get_node(*x).payload => {
            Some(make_identity(y))
        }
        P::Nary(op @ (N::And | N::Or | N::Xor), args) => {
            let mut keep = Vec::new();
            for &r in args {
                if is_zero(g, r) {
                    if *op == N::And {
                        return Some(make_zero(w()));
                    }
                    continue;
                }
                if match_literal_bits(g, r).is_some_and(|v| v == &IrBits::all_ones(w())) {
                    if *op == N::Or {
                        return Some(make_identity(r));
                    }
                    if *op == N::And {
                        continue;
                    }
                }
                if *op == N::Xor || keep.last() != Some(&r) {
                    keep.push(r);
                }
            }
            if keep.is_empty() {
                return Some(make_identity(*args.first()?));
            }
            if keep.len() == 1 {
                return Some(make_identity(keep[0]));
            }
            if *op == N::Or
                && w() > 64
                && let Some(concat) = rewrite_or_as_concat(g, n)
            {
                return Some(concat);
            }
            (keep.len() != args.len()).then_some(P::Nary(*op, keep))
        }
        _ => None,
    }
}

/// Propagate literal operands and aliases before simplifying any newly
/// exposed wiring, including concatenations and tuple projections.
fn fold_and_simplify(
    g: &mut NodeGraph,
    roots: &mut [NodeRef],
    projected_calls: &HashSet<String>,
) -> bool {
    let mut changed = false;
    let redirected = wiring::redirect_aliases(g, roots, |g, r| {
        if let Some(p) = simplify_node(g, r, projected_calls)
            && p != g.nodes[r.index].payload
        {
            g.nodes[r.index].replace_payload(p);
            changed = true;
        }
        if let P::Unop(Unop::Identity, src) = g.get_node(r).payload {
            return Some(src);
        }
        if let Some(value) = fold_literal_node(g, g.get_node(r)) {
            g.nodes[r.index].replace_payload(P::Literal(value));
            changed = true;
        }
        None
    });
    changed || redirected
}

/// Simplify a verified function or block graph to a fixed point.
/// Remap `params` and `roots` in place, advancing the caller's largest node
/// ID for new bitwise operations. A graph with forward references is left
/// unchanged to avoid reordering independent events. Supply every external
/// result slot, including register writes, so dead nodes can be removed.
pub fn optimize_graph(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
) {
    optimize_graph_with_projected_calls(g, params, roots, last_id, &HashSet::new());
}

/// As in [`optimize_graph`], but keep the results of the named callees
/// accessible only through tuple projections. A backend may return those
/// fields separately without materializing a tuple.
pub fn optimize_graph_with_projected_calls(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    projected_calls: &HashSet<String>,
) {
    let mut max_id = *last_id;
    for (index, node) in g.nodes.iter().enumerate() {
        if operands(&node.payload).iter().any(|r| r.index >= index) {
            return;
        }
        max_id = max_id.max(node.text_id);
    }
    *last_id = max_id;
    // Keep a single expansion limit across all rounds.
    let max_nodes = g.nodes.len().saturating_mul(2);
    loop {
        let mut changed = fold_and_simplify(g, roots, projected_calls);
        changed |= wiring::simplify_graph_wiring(g, roots);
        changed |= cse::eliminate(g, roots);
        changed |= bitwise_simplification::simplify(g, params, roots, last_id, max_nodes);
        changed |= dce::remove_dead_graph_nodes(g, params, roots);
        if !changed {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::{ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    fn optimized(s: &str, args: &[Vec<IrValue>]) -> Fn {
        let original = Parser::new(s).parse_fn().unwrap();
        let mut f = original.clone();
        let mut last_id = 0;
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut last_id,
        );
        for inputs in args {
            assert_eq!(eval_fn(&original, inputs), eval_fn(&f, inputs));
        }
        f
    }

    #[test]
    fn eliminate_reconstructed_nested_tuple_and_dead_projections() {
        let input = IrValue::make_tuple(&[
            IrValue::make_ubits(8, 42).unwrap(),
            IrValue::make_tuple(&[IrValue::bool(true), IrValue::bool(false)]),
        ]);
        let f = optimized(
            r#"fn f(t: (bits[8], (bits[1], bits[1])) id=1) -> (bits[8], (bits[1], bits[1])) {
  a: bits[8] = tuple_index(t, index=0, id=2)
  b: (bits[1], bits[1]) = tuple_index(t, index=1, id=3)
  ret rebuilt: (bits[8], (bits[1], bits[1])) = tuple(a, b, id=4)
}"#,
            &[vec![input]],
        );
        assert_eq!(f.ret_node_ref, Some(f.params[0]));
        assert_eq!(f.nodes.len(), 2); // Nil and the tuple parameter.
    }

    #[test]
    fn preserve_permuted_repeated_mixed_and_partial_tuple_fields() {
        let pair = IrValue::make_tuple(&[IrValue::bool(true), IrValue::bool(false)]);
        let other = IrValue::make_tuple(&[IrValue::bool(false), IrValue::bool(true)]);
        let triple = IrValue::make_tuple(&[
            IrValue::bool(true),
            IrValue::bool(false),
            IrValue::bool(true),
        ]);
        let inputs = [vec![pair, other, triple]];
        for fields in ["a1, a0", "a0, a0", "a0, b1", "c0, c1"] {
            let f = optimized(
                &format!(
                    r#"fn f(a: (bits[1], bits[1]) id=1, b: (bits[1], bits[1]) id=2, c: (bits[1], bits[1], bits[1]) id=3) -> (bits[1], bits[1]) {{
  a0: bits[1] = tuple_index(a, index=0, id=4)
  a1: bits[1] = tuple_index(a, index=1, id=5)
  b1: bits[1] = tuple_index(b, index=1, id=6)
  c0: bits[1] = tuple_index(c, index=0, id=7)
  c1: bits[1] = tuple_index(c, index=1, id=8)
  ret out: (bits[1], bits[1]) = tuple({fields}, id=9)
}}"#
                ),
                &inputs,
            );
            assert!(
                matches!(f.get_node(f.ret_node_ref.unwrap()).payload, P::Tuple(_)),
                "{fields}"
            );
        }
    }

    #[test]
    fn keep_simplifying_when_only_the_operand_order_changes() {
        // The first round only orders the operands. The next removes the
        // repeated a and shares the OR. Only then can sub fold to zero.
        let f = optimized(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  x: bits[8] = or(a, b, a, id=3)
  y: bits[8] = or(a, b, id=4)
  ret difference: bits[8] = sub(x, y, id=5)
}"#,
            &[vec![
                IrValue::make_ubits(8, 5).unwrap(),
                IrValue::make_ubits(8, 12).unwrap(),
            ]],
        );
        assert!(is_zero(&f, f.ret_node_ref.unwrap()));
        // Only the sentinel, both parameters and the literal remain.
        assert_eq!(f.nodes.len(), 4);
    }

    #[test]
    fn preserve_duplicate_results_and_event_order_across_compaction() {
        let mut f = Parser::new(
            r#"fn f(x: bits[1] id=1, unused: bits[1] id=2) -> bits[1] {
  dead: bits[1] = neg(x, id=3)
  condition: bits[1] = not(x, id=4)
  first: () = cover(condition, label="first", id=5)
  call: bits[1] = invoke(x, to_apply=helper, id=6)
  second: () = cover(x, label="second", id=7)
  ret out: bits[1] = identity(condition, id=8)
}"#,
        )
        .parse_fn()
        .unwrap();
        let ret = f.ret_node_ref.unwrap();
        let mut results = [ret, f.params[0], ret];
        let mut id = 8;
        optimize_graph(&mut f.graph, &mut f.params, &mut results, &mut id);
        let ids = f
            .nodes
            .iter()
            .skip(1)
            .map(|n| n.text_id)
            .collect::<Vec<_>>();
        assert_eq!(ids, [1, 2, 4, 5, 6, 7]);
        assert_eq!(results.map(|r| f.get_node(r).text_id), [4, 1, 4]);
        assert!(
            matches!(f.nodes[4].payload, P::Cover { predicate, .. } if predicate == results[0])
        );
    }

    #[test]
    fn select_of_distinct_equal_literals_exposes_zero_to_arithmetic() {
        let inputs: Vec<_> = (0..4)
            .map(|i| {
                vec![
                    IrValue::make_ubits(2, i).unwrap(),
                    IrValue::all_ones_bits(129),
                ]
            })
            .collect();
        let f = optimized(
            r#"fn f(s: bits[2] id=1, x: bits[129] id=2) -> bits[129] {
  a: bits[129] = literal(value=0, id=3)
  b: bits[129] = literal(value=0, id=4)
  d: bits[129] = literal(value=0, id=5)
  z: bits[129] = sel(s, cases=[a, b], default=d, id=6)
  ret sum: bits[129] = add(x, z, id=7)
}"#,
            &inputs,
        );
        assert_eq!(f.ret_node_ref, Some(f.params[1]));
    }

    #[test]
    fn select_of_equal_nonzero_literals_folds_after_cse() {
        let f = optimized(
            r#"fn f(s: bits[1] id=1) -> bits[8] {
  a: bits[8] = literal(value=42, id=2)
  b: bits[8] = literal(value=42, id=3)
  ret out: bits[8] = sel(s, cases=[a, b], id=4)
}"#,
            &[vec![IrValue::bool(false)], vec![IrValue::bool(true)]],
        );
        assert!(
            match_literal_bits(&f, f.ret_node_ref.unwrap())
                .unwrap()
                .equals_u64_value(42)
        );
    }

    #[test]
    fn equal_select_cases_do_not_hide_a_different_default() {
        let inputs: Vec<_> = (0..4)
            .map(|i| vec![IrValue::make_ubits(2, i).unwrap()])
            .collect();
        let f = optimized(
            r#"fn f(s: bits[2] id=1) -> bits[8] {
  a: bits[8] = literal(value=0, id=2)
  b: bits[8] = literal(value=0, id=3)
  d: bits[8] = literal(value=1, id=4)
  ret out: bits[8] = sel(s, cases=[a, b], default=d, id=5)
}"#,
            &inputs,
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Sel { .. }
        ));
    }

    #[test]
    fn constant_multiply_uses_result_width() {
        let f = optimized(
            r#"fn f() -> (bits[8], bits[20]) {
  lhs: bits[8] = literal(value=255, id=1)
  rhs: bits[8] = literal(value=3, id=2)
  lo: bits[8] = umul(lhs, rhs, id=3)
  hi: bits[20] = smul(lhs, rhs, id=4)
  ret result: (bits[8], bits[20]) = tuple(lo, hi, id=5)
}"#,
            &[vec![]],
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Literal(_)
        ));
    }

    #[test]
    fn wide_shift_and_slice_zero_fill_at_boundary() {
        let cases: Vec<_> = [0, 1, 64, 65, 100, 128, 129, 255]
            .into_iter()
            .map(|i| {
                vec![
                    IrValue::all_ones_bits(129),
                    IrValue::make_ubits(8, i).unwrap(),
                ]
            })
            .collect();
        let f = optimized(
            r#"fn f(x: bits[129] id=1, k: bits[8] id=2) -> bits[64] {
  shifted: bits[129] = shrl(x, k, id=3)
  ret low: bits[64] = bit_slice(shifted, start=0, width=64, id=4)
}"#,
            &cases,
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::DynamicBitSlice { .. }
        ));
    }

    #[test]
    fn read_clamps_and_update_ignores_out_of_range_index() {
        let f = optimized(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2, c: bits[8] id=3) -> bits[8] {
  pair: bits[8][2] = array(a, b, id=4)
  one: bits[8] = literal(value=1, id=5)
  far: bits[8] = literal(value=3, id=6)
  w0: bits[8][2] = array_update(pair, c, indices=[one], id=7)
  w1: bits[8][2] = array_update(w0, a, indices=[far], id=8)
  ret r: bits[8] = array_index(w1, indices=[far], id=9)
}"#,
            &[vec![
                IrValue::make_ubits(8, 12).unwrap(),
                IrValue::make_ubits(8, 3).unwrap(),
                IrValue::make_ubits(8, 77).unwrap(),
            ]],
        );
        assert_eq!(f.ret_node_ref, Some(f.params[2]));
    }

    #[test]
    fn preserve_a_forward_reference_without_reordering_events() {
        let mut f = Parser::new(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  guard: bits[1] = identity(x, id=2)
  hit: () = cover(guard, label="hit", id=3)
  ret result: bits[1] = not(guard, id=4)
}"#,
        )
        .parse_fn()
        .unwrap();
        // Swap two nodes so the cover refers forward to its guard.
        f.nodes.swap(2, 3);
        let P::Cover { predicate, .. } = &mut f.nodes[2].payload else {
            panic!("expected cover")
        };
        predicate.index = 3;
        f.nodes[4].payload = P::Unop(Unop::Not, NodeRef { index: 3 });
        let expected = f.to_string();
        let mut id = 4;
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut id,
        );
        assert_eq!(f.to_string(), expected);
    }

    #[test]
    fn slices_do_not_skip_partially_overlapping_updates() {
        let f = optimized(
            r#"fn f(base: bits[16] id=1, x: bits[8] id=2) -> (bits[4], bits[8], bits[8]) {
  k: bits[8] = literal(value=4, id=3)
  updated: bits[16] = bit_slice_update(base, k, x, id=4)
  low: bits[4] = bit_slice(updated, start=0, width=4, id=5)
  field: bits[8] = bit_slice(updated, start=4, width=8, id=6)
  overlap: bits[8] = bit_slice(updated, start=8, width=8, id=7)
  ret result: (bits[4], bits[8], bits[8]) = tuple(low, field, overlap, id=8)
}"#,
            &[vec![
                IrValue::make_ubits(16, 0xa555).unwrap(),
                IrValue::make_ubits(8, 0x72).unwrap(),
            ]],
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected tuple")
        };
        assert_eq!(fields[1], f.params[1]);
        assert!(
            matches!(f.get_node(fields[0]).payload, P::BitSlice {arg, ..} if arg == f.params[0])
        );
        assert!(
            matches!(f.get_node(fields[2]).payload, P::BitSlice {arg, ..} if matches!(f.get_node(arg).payload, P::BitSliceUpdate { .. }))
        );
    }

    #[test]
    fn packed_fields_retain_bit_order() {
        let f = optimized(
            r#"fn f(x: bits[64] id=1, y: bits[64] id=2) -> bits[128] {
  lo: bits[128] = zero_ext(x, new_bit_count=128, id=3)
  hi: bits[128] = zero_ext(y, new_bit_count=128, id=4)
  offset: bits[8] = literal(value=64, id=5)
  shifted: bits[128] = shll(hi, offset, id=6)
  ret result: bits[128] = or(shifted, lo, id=7)
}"#,
            &[vec![
                IrValue::make_ubits(64, 5).unwrap(),
                IrValue::make_ubits(64, 13).unwrap(),
            ]],
        );
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Nary(N::Concat, _)
        ));
    }
}
