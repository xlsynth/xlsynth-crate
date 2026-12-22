// SPDX-License-Identifier: Apache-2.0

//! Flatten single-use bitwise reductions and distribute them over
//! concatenations with matching field boundaries.

use super::simplify::is_zero;
use xlsynth_pir::ir::{NaryOp as N, Node, NodeGraph, NodePayload as P, NodeRef, PosData};
use xlsynth_pir::ir_utils::remap_payload_with;
use xlsynth_pir::live_graph::compute_live_use_counts;

fn match_bitwise_nary(p: &P) -> Option<(N, &[NodeRef])> {
    match p {
        P::Nary(op @ (N::And | N::Or | N::Xor), args) => Some((*op, args)),
        _ => None,
    }
}

fn match_concat(g: &NodeGraph, arg: NodeRef) -> Option<&[NodeRef]> {
    match &g.get_node(arg).payload {
        P::Nary(N::Concat, fields) => Some(fields),
        _ => None,
    }
}

/// Count matching field boundaries without exceeding the expansion budget.
fn match_aligned_concats(g: &NodeGraph, args: &[NodeRef], budget: usize) -> Option<usize> {
    let (first, rest) = args.split_first()?;
    let fields = match_concat(g, *first)?;
    if rest.is_empty() || fields.len() < 2 || fields.len() > budget {
        return None;
    }
    for &arg in rest {
        let next = match_concat(g, arg)?;
        if fields.len() != next.len()
            || fields
                .iter()
                .zip(next)
                .any(|(&a, &b)| g.get_node_ty(a) != g.get_node_ty(b))
        {
            return None;
        }
    }
    Some(fields.len())
}

/// Append one reduction per field, returning the new concatenation. Only
/// OR and XOR have zero as their identity. Reusing a zero operand also
/// handles the case where a whole field was eliminated.
fn distribute_over_concat(
    g: &mut NodeGraph,
    op: N,
    args: &[NodeRef],
    count: usize,
    last_id: &mut usize,
    pos: &Option<PosData>,
) -> P {
    let mut fields = Vec::with_capacity(count);
    for k in 0..count {
        let first = match_concat(g, args[0]).expect("aligned concat")[k];
        let mut parts = Vec::with_capacity(args.len());
        for &r in args {
            let part = match_concat(g, r).expect("aligned concat")[k];
            if !is_zero(g, part) {
                parts.push(part);
            } else if op == N::And {
                parts.clear();
                parts.push(part);
                break;
            }
        }
        fields.push(match parts.as_slice() {
            [] => first,
            [one] => *one,
            _ => {
                let result = NodeRef {
                    index: g.nodes.len(),
                };
                *last_id += 1;
                g.nodes.push(Node {
                    text_id: *last_id,
                    name: None,
                    ty: g.get_node_ty(first).clone(),
                    payload: P::Nary(op, parts),
                    pos: pos.clone(),
                });
                result
            }
        });
    }
    P::Nary(N::Concat, fields)
}

/// Flatten single-use reductions and plan field splits before inserting any
/// new nodes. Each split consumes at most one fresh node per field.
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
    let mut plans = vec![0; g.nodes.len()];
    let mut space = max_nodes
        .saturating_sub(g.nodes.len())
        .min(usize::MAX - *last_id);
    let initial_space = space;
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
        if let Some(n) = match_aligned_concats(g, &flat, space) {
            plans[i] = n;
            space -= n;
        }
        if flat != args {
            flattened = true;
            g.nodes[i].replace_payload(P::Nary(op, flat));
        }
    }
    if space == initial_space {
        return flattened;
    }
    let mut mapping = g.node_refs();
    let old = std::mem::take(&mut g.nodes);
    g.nodes.reserve(old.len() + plans.iter().sum::<usize>());
    for (i, mut node) in old.into_iter().enumerate() {
        if !matches!(node.payload, P::Literal(_)) {
            node.payload = remap_payload_with(&node.payload, |(_, r)| mapping[r.index]);
        }
        if plans[i] != 0 {
            let (op, args) = match_bitwise_nary(&node.payload).expect("planned reduction");
            let fields = distribute_over_concat(g, op, args, plans[i], last_id, &node.pos);
            node.replace_payload(fields);
        }
        mapping[i] = NodeRef {
            index: g.nodes.len(),
        };
        g.nodes.push(node);
    }
    for r in params.iter_mut().chain(roots) {
        *r = mapping[r.index];
    }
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
            let fields = match_concat(&f.graph, f.ret_node_ref.unwrap()).unwrap();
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
    fn exhausted_id_space_keeps_the_unsplit_operation() {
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
        assert_eq!(id, usize::MAX);
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Nary(N::Xor, _)
        ));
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
