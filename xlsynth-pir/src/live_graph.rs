// SPDX-License-Identifier: Apache-2.0

//! Operand reachability and function compaction for PIR graph consumers.

use crate::ir::{Fn, NodeGraph, NodePayload, NodeRef};
use crate::ir_utils::{compact_and_toposort_in_place, is_observable_effect_root, operands};

/// Mark roots and all of their transitive operands in a verified graph.
/// The mask is indexed by node and is valid only until the graph is edited.
pub fn live_nodes(graph: &NodeGraph, roots: impl IntoIterator<Item = NodeRef>) -> Vec<bool> {
    let mut live = vec![false; graph.nodes.len()];
    let mut stack: Vec<_> = roots.into_iter().collect();
    while let Some(nr) = stack.pop() {
        if live[nr.index] {
            continue;
        }
        live[nr.index] = true;
        for dep in operands(&graph.get_node(nr).payload) {
            if !live[dep.index] {
                stack.push(dep);
            }
        }
    }
    live
}

/// Count live uses by node index in a verified, dependency-ordered graph.
/// Each external root slot and each operand occurrence in a live node counts
/// once. Observable effects keep their operands live even if their results
/// have no uses. The counts describe the graph before any rewrites.
///
/// Returns `None` if any operand fails to precede its user, so callers can
/// skip rewriting without reordering independent events.
pub fn compute_live_use_counts(graph: &NodeGraph, roots: &[NodeRef]) -> Option<Vec<usize>> {
    let mut counts = vec![0; graph.nodes.len()];
    for root in roots {
        counts[root.index] += 1;
    }
    for (index, node) in graph.nodes.iter().enumerate().rev() {
        let live = counts[index] != 0 || is_observable_effect_root(&node.payload);
        for operand in operands(&node.payload) {
            if operand.index >= index {
                return None;
            }
            if live {
                counts[operand.index] += 1;
            }
        }
    }
    Some(counts)
}

/// Mark the return cone and the operands of every selected effect root.
/// Unused parameters are marked dead even though compaction retains them.
pub fn live_function_nodes(f: &Fn, mut effect_root: impl FnMut(&NodePayload) -> bool) -> Vec<bool> {
    if f.nodes.is_empty() {
        return Vec::new();
    }
    let ret = f.ret_node_ref.expect("function has no return node");
    let effects = f
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| effect_root(&node.payload))
        .map(|(index, _)| NodeRef { index });
    live_nodes(f, std::iter::once(ret).chain(effects))
}

/// Copy a verified function, retaining its parameters, return cone and all
/// selected effect cones. Reorder the live nodes and remap operand indices.
pub fn compact_function(f: &Fn, effect_root: impl FnMut(&NodePayload) -> bool) -> Fn {
    let live = live_function_nodes(f, effect_root);
    // Always keep layout-invariant nodes:
    // - node[0] is reserved Nil
    // - all parameter references are retained regardless of storage order
    //
    // We mark dead body nodes as Nil, then use `compact_and_toposort_in_place`
    // to remove those Nil nodes and remap indices while preserving the layout
    // invariants.
    let mut g: Fn = f.clone();
    for (i, node) in g.nodes.iter_mut().enumerate() {
        if i == 0 || matches!(node.payload, NodePayload::Param) {
            continue;
        }
        if !live[i] {
            node.payload = NodePayload::Nil;
        }
    }

    compact_and_toposort_in_place(&mut g).expect("compact_function: compaction failed");
    debug_assert!(
        g.check_pir_layout_invariants().is_ok(),
        "compact_function: PIR layout invariants violated for '{}'",
        g.name
    );
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir_parser::Parser;

    #[test]
    fn live_use_counts_include_operand_and_root_multiplicity_and_effect_inputs() {
        let f = Parser::new(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  x: bits[1] = not(a, id=3)
  dead: bits[1] = or(x, b, id=4)
  condition: bits[1] = not(b, id=5)
  hit: () = cover(condition, label="hit", id=6)
  ret y: bits[1] = and(x, x, id=7)
}"#,
        )
        .parse_fn()
        .unwrap();
        // Two result slots use y. Its two operand slots use x. Only the
        // cover keeps condition and its input b live.
        let result = f.ret_node_ref.unwrap();
        assert_eq!(
            compute_live_use_counts(&f, &[result, result]),
            Some(vec![0, 1, 1, 2, 0, 1, 0, 2])
        );
        assert_eq!(
            compute_live_use_counts(&f, &[]),
            Some(vec![0, 0, 1, 0, 0, 1, 0, 0])
        );
    }

    #[test]
    fn live_use_counts_reject_forward_references_even_in_dead_nodes() {
        let mut f = Parser::new(
            r#"fn f(a: bits[8] id=1) -> bits[8] {
  dead: bits[8] = not(a, id=2)
  ret y: bits[8] = neg(a, id=3)
}"#,
        )
        .parse_fn()
        .unwrap();
        let result = f.ret_node_ref.unwrap();
        f.nodes[2].replace_payload(NodePayload::Unop(crate::ir::Unop::Not, result));
        assert_eq!(compute_live_use_counts(&f, &[result]), None);
    }

    #[test]
    fn explicit_roots_ignore_unselected_users_and_share_operands() {
        let f = Parser::new(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  x: bits[8] = not(a, id=3)
  y: bits[8] = add(x, a, id=4)
  ret z: bits[8] = sub(x, b, id=5)
}"#,
        )
        .parse_fn()
        .unwrap();
        let roots = [NodeRef { index: 3 }, NodeRef { index: 4 }];
        assert_eq!(
            live_nodes(&f, roots),
            [false, true, false, true, true, false]
        );
        assert_eq!(live_nodes(&f, []), [false; 6]);
    }
}
