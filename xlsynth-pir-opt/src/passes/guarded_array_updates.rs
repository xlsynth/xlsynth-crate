// SPDX-License-Identifier: Apache-2.0

//! Expose the guard of a terminal write for consumers that can update
//! an array argument in place. Run this after local simplification.

use super::{append_operation, dce, rebuild_graph_with_insertions};
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::live_graph::compute_live_use_counts;

/// Find the hold arm of update(a, i, sel(en, [a[i], data])). A read
/// from a different version or at a different index is a real write.
fn match_hold_arm(graph: &NodeGraph, r: NodeRef) -> Option<usize> {
    let P::ArrayUpdate {
        array,
        value,
        indices,
        ..
    } = &graph.get_node(r).payload
    else {
        return None;
    };
    let P::Sel {
        selector,
        cases,
        default: None,
    } = &graph.get_node(*value).payload
    else {
        return None;
    };
    if indices.is_empty() || cases.len() != 2 || graph.get_node_ty(*selector) != &Type::Bits(1) {
        return None;
    }
    cases.iter().position(|&case| {
        matches!(
            &graph.get_node(case).payload,
            P::ArrayIndex { array: base, indices: read, .. } if base == array && read == indices
        )
    })
}

/// Move a row guard onto the array so a disabled write can skip both
/// the read and the store. Only visit single-use paths from results.
/// Keep selects on rows for intermediate arrays, where selecting between
/// two whole arrays can prevent reuse of a temporary buffer.
pub fn expose_guarded_array_updates(
    graph: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    last_id: &mut usize,
) {
    if !graph.nodes.iter().any(|n| {
        matches!(n.payload, P::ArrayUpdate { value, .. }
        if matches!(graph.get_node(value).payload, P::Sel { .. }))
    }) {
        return;
    }
    let Some(uses) = compute_live_use_counts(graph, results) else {
        return;
    };
    // Block parameters include register reads and input ports. Match by
    // interface slot so the same check also works on function parameters.
    let mut source = vec![false; graph.nodes.len()];
    for p in params.iter() {
        source[p.index] = true;
    }
    let mut pending = results.to_vec();
    let mut guards = vec![None; graph.nodes.len()];
    let mut count = 0;
    while let Some(r) = pending.pop() {
        if uses[r.index] != 1 {
            continue;
        }
        match &graph.get_node(r).payload {
            P::Tuple(fields) | P::Sel { cases: fields, .. } => pending.extend(fields),
            P::Unop(Unop::Identity, x) => pending.push(*x),
            P::ArrayUpdate { array, .. } => {
                if (source[array.index]
                    || matches!(
                        graph.get_node(*array).payload,
                        P::TupleIndex { .. } | P::Sel { .. }
                    ))
                    && let Some(hold) = match_hold_arm(graph, r)
                {
                    guards[r.index] = Some(hold);
                    count += 1;
                }
            }
            _ => continue,
        }
    }
    if count == 0 {
        return;
    }

    // Insert the write at its original use. Other users of the row
    // select or its old-data read must continue to see their old values.
    rebuild_graph_with_insertions(graph, params, results, count, |g, i, node, _| {
        let Some(hold) = guards[i] else { return };
        let P::ArrayUpdate {
            array,
            value,
            indices,
            assumed_in_bounds,
        } = &node.payload
        else {
            unreachable!("matched update")
        };
        let P::Sel {
            selector, cases, ..
        } = &g.get_node(*value).payload
        else {
            unreachable!("matched row guard")
        };
        let selector = *selector;
        let mut arms = vec![*array; 2];
        arms[1 - hold] = append_operation(
            g,
            node.ty.clone(),
            P::ArrayUpdate {
                array: *array,
                value: cases[1 - hold],
                indices: indices.clone(),
                assumed_in_bounds: *assumed_in_bounds,
            },
            &node.pos,
            last_id,
        );
        node.replace_payload(P::Sel {
            selector,
            cases: arms,
            default: None,
        });
    });
    dce::remove_dead_graph_nodes(graph, params, results, |_| false);
}
