// SPDX-License-Identifier: Apache-2.0

//! Operand reachability and function compaction for PIR graph consumers.

use crate::ir::{Fn, NodeGraph, NodePayload, NodeRef};
use crate::ir_utils::{compact_and_toposort_in_place, operands};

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
