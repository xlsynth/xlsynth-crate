// SPDX-License-Identifier: Apache-2.0

//! Flatten single-use bitwise reductions and distribute them over
//! concatenations with matching field boundaries.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{NaryOp as N, Node, NodeGraph, NodePayload as P, NodeRef, PosData};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands, remap_payload_with};

fn reduction(p: &P) -> Option<(N, &[NodeRef])> {
    match p {
        P::Nary(op @ (N::And | N::Or | N::Xor), args) => Some((*op, args)),
        _ => None,
    }
}

/// Count edges in the live graph only. Aliases and abandoned expressions
/// from earlier passes must not prevent flattening a single-use chain.
fn uses(g: &NodeGraph, roots: &[NodeRef]) -> Vec<usize> {
    let mut uses = vec![0; g.nodes.len()];
    for r in roots {
        uses[r.index] += 1;
    }
    for (i, node) in g.nodes.iter().enumerate().rev() {
        if uses[i] != 0 || is_observable_effect_root(&node.payload) {
            for r in operands(&node.payload) {
                uses[r.index] += 1;
            }
        }
    }
    uses
}

fn concat(g: &NodeGraph, arg: NodeRef) -> Option<&[NodeRef]> {
    match &g.get_node(arg).payload {
        P::Nary(N::Concat, fields) => Some(fields),
        _ => None,
    }
}

/// Count matching field boundaries without exceeding the expansion budget.
fn aligned(g: &NodeGraph, args: &[NodeRef], budget: usize) -> Option<usize> {
    let (first, rest) = args.split_first()?;
    let fields = concat(g, *first)?;
    if rest.is_empty() || fields.len() < 2 || fields.len() > budget {
        return None;
    }
    for &arg in rest {
        let next = concat(g, arg)?;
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

/// A field is zero when it is a zero literal or a selection between zeros.
fn is_zero(g: &NodeGraph, r: NodeRef) -> bool {
    let zero = |r: &NodeRef| matches!(&g.get_node(*r).payload, P::Literal(IrValue::Bits(v)) if v.is_zero());
    match &g.get_node(r).payload {
        P::Sel { cases, default, .. } => cases.iter().chain(default).all(zero),
        _ => zero(&r),
    }
}

/// Append one reduction per field, returning the new concatenation. Only
/// OR and XOR have zero as their identity. Reusing a zero operand also
/// handles the case where a whole field was eliminated.
fn split(
    g: &mut NodeGraph,
    op: N,
    args: &[NodeRef],
    count: usize,
    last_id: &mut usize,
    pos: &Option<PosData>,
) -> P {
    let mut fields = Vec::with_capacity(count);
    for k in 0..count {
        let first = concat(g, args[0]).expect("aligned concat")[k];
        let mut parts = Vec::with_capacity(args.len());
        for &r in args {
            let part = concat(g, r).expect("aligned concat")[k];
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
) {
    if !g.nodes.iter().any(|n| reduction(&n.payload).is_some()) {
        return;
    }
    let mut live = uses(g, roots);
    let mut plans = vec![0; g.nodes.len()];
    // At most double the number of nodes, even for highly shared inputs.
    let mut space = g.nodes.len().min(usize::MAX - *last_id);
    let mut changed = false;
    // Walk from roots to leaves. A child consumed here is never expanded
    // twice, including diamond graphs and very long reduction chains.
    for i in (0..g.nodes.len()).rev() {
        if live[i] == 0 {
            continue;
        }
        let Some((op, args)) = reduction(&g.nodes[i].payload) else {
            continue;
        };
        let mut stack: Vec<_> = args.iter().rev().copied().collect();
        let mut flat = Vec::with_capacity(args.len());
        while let Some(r) = stack.pop() {
            if live[r.index] == 1
                && let Some((child, inner)) = reduction(&g.get_node(r).payload)
                && child == op
            {
                live[r.index] = 0;
                stack.extend(inner.iter().rev().copied());
            } else {
                flat.push(r);
            }
        }
        if let Some(n) = aligned(g, &flat, space) {
            plans[i] = n;
            space -= n;
            changed = true;
        }
        if flat != args {
            g.nodes[i].replace_payload(P::Nary(op, flat));
        }
    }
    if !changed {
        return;
    }
    let mut mapping = g.node_refs();
    let old = std::mem::take(&mut g.nodes);
    g.nodes.reserve(old.len() + plans.iter().sum::<usize>());
    for (i, mut node) in old.into_iter().enumerate() {
        if !matches!(node.payload, P::Literal(_)) {
            node.payload = remap_payload_with(&node.payload, |(_, r)| mapping[r.index]);
        }
        if plans[i] != 0 {
            let (op, args) = reduction(&node.payload).expect("planned reduction");
            let fields = split(g, op, args, plans[i], last_id, &node.pos);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::{ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    fn check(source: &str) -> Fn {
        let before = Parser::new(source).parse_fn().unwrap();
        let mut f = before.clone();
        let mut id = f.nodes.iter().map(|n| n.text_id).max().unwrap();
        simplify(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut id,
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
            let fields = concat(&f.graph, f.ret_node_ref.unwrap()).unwrap();
            assert_eq!(fields.len(), 3);
            assert_eq!(
                reduction(&f.get_node(fields[1]).payload).unwrap().1.len(),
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
        );
        assert_eq!(id, usize::MAX);
        assert!(matches!(
            f.get_node(f.ret_node_ref.unwrap()).payload,
            P::Nary(N::Xor, _)
        ));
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
        assert_eq!(reduction(&f.get_node(v[1]).payload).unwrap().1[0], v[0]);
    }
}
