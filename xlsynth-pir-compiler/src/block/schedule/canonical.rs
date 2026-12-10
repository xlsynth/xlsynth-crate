// SPDX-License-Identifier: Apache-2.0
//! Simplify verified wiring while preserving calls at the block boundary.
use xlsynth_pir::dce::remove_dead_nodes;
use xlsynth_pir::ir::{NaryOp, NodeGraph, NodePayload as P, NodeRef, Package, PackageMember, Unop};
use xlsynth_pir::ir_utils::{operands, remap_payload_with};

use super::{bits, invoke_batches::bit_node};

fn index(g: &NodeGraph, r: NodeRef) -> Option<usize> {
    let P::Literal(value) = &g.get_node(r).payload else {
        return None;
    };
    let value = value.as_bits().ok()?;
    let (&n, rest) = value.limbs().split_first()?;
    if rest.iter().any(|&v| v != 0) {
        return None;
    }
    usize::try_from(n).ok()
}

/// Resolve identities and constructor projections once per node. Keep
/// shared concatenations shared so repeated subexpressions stay bounded.
fn normalize(g: &mut NodeGraph) -> Vec<NodeRef> {
    let mut replaced: Vec<_> = (0..g.nodes.len()).map(|index| NodeRef { index }).collect();
    let mut uses = vec![0usize; g.nodes.len()];
    for node in &g.nodes {
        for r in operands(&node.payload) {
            uses[r.index] += 1;
        }
    }
    for i in 0..g.nodes.len() {
        let p = remap_payload_with(&g.nodes[i].payload, |(_, r)| replaced[r.index]);
        let p = match &p {
            P::DynamicBitSlice { arg, start, width }
                if let Some(base) = index(g, *start)
                    && bits(g.get_node_ty(*arg))
                        .is_some_and(|n| base <= n && *width <= n - base) =>
            {
                P::BitSlice {
                    arg: *arg,
                    start: base,
                    width: *width,
                }
            }
            P::TupleIndex { tuple, index }
                if let P::Tuple(fields) = &g.get_node(*tuple).payload =>
            {
                P::Unop(Unop::Identity, fields[*index])
            }
            P::ArrayIndex {
                array,
                indices,
                assumed_in_bounds: false,
            } if let P::Array(fields) = &g.get_node(*array).payload
                && let &[idx] = indices.as_slice() =>
            {
                if let Some(n) = index(g, idx).filter(|n| *n < fields.len()) {
                    P::Unop(Unop::Identity, fields[n])
                } else if fields.len().is_power_of_two()
                    && bits(g.get_node_ty(idx)) == Some(fields.len().trailing_zeros() as usize)
                {
                    P::Sel {
                        selector: idx,
                        cases: fields.clone(),
                        default: None,
                    }
                } else if fields.len() > 1
                    && bits(g.get_node_ty(idx))
                        .is_some_and(|w| w >= fields.len().ilog2() as usize + 1)
                {
                    // Out-of-bounds XLS array reads clamp to the last element.
                    P::Sel {
                        selector: idx,
                        cases: fields[..fields.len() - 1].to_vec(),
                        default: fields.last().copied(),
                    }
                } else {
                    p
                }
            }
            P::Nary(op @ (NaryOp::Concat | NaryOp::And | NaryOp::Or | NaryOp::Xor), args) => {
                let mut flat = Vec::new();
                for &r in args {
                    if uses[r.index] == 1
                        && let P::Nary(child, fields) = &g.get_node(r).payload
                        && child == op
                        && flat.len() + fields.len() < 2048
                    {
                        flat.extend_from_slice(fields);
                    } else {
                        flat.push(r)
                    }
                }
                P::Nary(*op, flat)
            }
            _ => p,
        };
        if let P::Unop(Unop::Identity, src) = p {
            replaced[i] = src
        }
        g.nodes[i].payload = p;
    }
    replaced
}

/// Normalize the schedule candidate separately so fallback sees the original
/// IR.
pub(super) fn package(package: &Package, top: &str) -> Package {
    let mut pkg = package.clone();
    let block = pkg.get_block_mut(top).unwrap();
    normalize(&mut block.graph);
    // Remove unused constructor and identity nodes, which would otherwise
    // look like additional consumers of a register-bound invocation.
    let mut live = vec![false; block.nodes.len()];
    for i in (0..block.nodes.len()).rev() {
        let p = &mut block.nodes[i].payload;
        if !live[i]
            && matches!(
                p,
                P::Unop(Unop::Identity, _) | P::Tuple(_) | P::Array(_) | P::Nary(..)
            )
        {
            *p = P::Nil;
        }
        for r in operands(p) {
            live[r.index] = true
        }
    }
    for member in &mut pkg.members {
        if let PackageMember::Function(f) = member
            && let Some(ret) = f.ret_node_ref
        {
            // DCE drops unused checked array accesses. The interpreter and the
            // ordinary JIT can report failures even outside the return cone.
            // Leave all potentially observable leaves intact for the fallback.
            if !f.nodes.iter().all(|n| {
                bit_node(n)
                    || matches!(
                        n.payload,
                        P::Tuple(_)
                            | P::TupleIndex { .. }
                            | P::Array(_)
                            | P::ArrayIndex {
                                assumed_in_bounds: false,
                                ..
                            }
                    )
            }) {
                continue;
            }
            let refs = normalize(&mut f.graph);
            f.ret_node_ref = Some(refs[ret.index]);
            *f = remove_dead_nodes(f);
        }
    }
    pkg
}
