// SPDX-License-Identifier: Apache-2.0

//! Dead-code elimination utilities for PIR functions and dependency-ordered
//! graphs.

use std::collections::HashSet;

use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{Fn, NodeGraph, NodePayload, NodeRef, Package};
use xlsynth_pir::ir_utils::{
    direct_function_references, is_observable_effect_root, remap_payload_with,
};
use xlsynth_pir::live_graph::{compact_function, live_function_nodes, live_nodes};

/// Prune a dependency-ordered function or block graph in place. Keep
/// events in their original order and preserve every interface slot,
/// including unused parameters and repeated results.
pub(super) fn remove_dead_graph_nodes(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    is_pure: impl std::ops::Fn(&str) -> bool,
) -> bool {
    let effects = g.nodes.iter().enumerate().filter_map(|(index, node)| {
        (node.payload.is_side_effecting()
            || node
                .payload
                .callee_name()
                .is_some_and(|name| !is_pure(name)))
        .then_some(NodeRef { index })
    });
    let live = live_nodes(g, params.iter().chain(roots.iter()).copied().chain(effects));
    retain_live_nodes(g, params, roots, &live)
}

/// Compact a dependency-ordered graph using a caller-selected set of live
/// nodes. All inputs, roots and operands of live nodes must be marked.
pub(super) fn retain_live_nodes(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    live: &[bool],
) -> bool {
    // Slot zero is the reserved Nil sentinel.
    let Some(first_dead) = (1..live.len()).find(|&i| !live[i]) else {
        return false;
    };
    let mut mapping = g.node_refs();
    let mut next = first_dead;
    for i in first_dead..live.len() {
        if live[i] {
            // All operands precede their users, so their new indices are known.
            let node = &mut g.nodes[i];
            node.payload = remap_payload_with(&node.payload, |(_, r)| mapping[r.index]);
            mapping[i] = NodeRef { index: next };
            g.nodes.swap(i, next);
            next += 1;
        }
    }
    g.nodes.truncate(next);
    for r in params.iter_mut().chain(roots) {
        *r = mapping[r.index];
    }
    true
}

/// Returns a list of nodes that are not required by the return value or any
/// observable effect root.
///
/// The returned vector is sorted by node index ascending to ensure
/// deterministic ordering.
pub fn get_dead_nodes(f: &Fn) -> Vec<NodeRef> {
    live_function_nodes(f, is_observable_effect_root)
        .into_iter()
        .enumerate()
        .filter_map(|(index, live)| (!live).then_some(NodeRef { index }))
        .collect()
}

/// Returns a new function with nodes irrelevant to its return value and
/// observable effects removed, and all remaining node indices compacted.
/// Operand references are remapped to the new indices. Param nodes are
/// preserved even if they would otherwise be considered dead, to satisfy
/// validation rules requiring a Param for each declared parameter.
pub fn remove_dead_nodes(f: &Fn) -> Fn {
    compact_function(f, is_observable_effect_root)
}

/// Remove dead nodes from the entry function, resolving its callees in the
/// package so unused calls to effect-free functions can also be removed.
pub fn remove_dead_nodes_in_package(package: &Package, entry: &Fn) -> Result<Fn, String> {
    let roots: Vec<_> = direct_function_references(entry).into_iter().collect();
    if roots.is_empty() {
        return Ok(remove_dead_nodes(entry));
    }
    let mut effectful = HashSet::new();
    for callee in reachable_functions_in_dependency_order(package, &roots)? {
        if callee.name == entry.name {
            return Err(format!("recursive function reference to '{}'", entry.name));
        }
        if callee
            .nodes
            .iter()
            .any(|node| has_observable_effect(&node.payload, &effectful))
        {
            effectful.insert(callee.name.as_str());
        }
    }
    Ok(compact_function(entry, |payload| {
        has_observable_effect(payload, &effectful)
    }))
}

/// Callers inherit the observable effects of their already classified callees.
pub(super) fn has_observable_effect(payload: &NodePayload, effectful: &HashSet<&str>) -> bool {
    payload.is_side_effecting()
        || payload
            .callee_name()
            .is_some_and(|name| effectful.contains(name))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir::{NaryOp, PackageMember};
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_utils::operands;

    fn parse_fn(ir: &str) -> Fn {
        let pkg_text = format!("package test\n\n{}\n", ir);
        let mut p = Parser::new(&pkg_text);
        let pkg = p.parse_and_validate_package().unwrap();
        pkg.members
            .iter()
            .filter_map(|m| match m {
                PackageMember::Function(f) => Some(f.clone()),
                _ => None,
            })
            .next()
            .unwrap()
    }

    #[test]
    fn remove_dead_nodes_keeps_params_and_live_graph() {
        let f = parse_fn(
            r#"fn f(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  a: bits[8] = param(name=a, id=1)
  b: bits[8] = param(name=b, id=2)
  add.10: bits[8] = add(a, a, id=10)
  add.11: bits[8] = add(b, b, id=11)
  ret identity.12: bits[8] = identity(add.10, id=12)
}
"#,
        );
        let dead = get_dead_nodes(&f);
        assert!(
            dead.iter().any(|nr| {
                let n = &f.nodes[nr.index];
                matches!(n.payload, NodePayload::Binop(_, _, _)) && n.text_id == 11
            }),
            "expected add.11 to be dead"
        );
        let g = remove_dead_nodes(&f);
        g.check_pir_layout_invariants().unwrap();
        // Validate function still has Param for both a and b (even if b was
        // dead)
        let mut seen_params = 0usize;
        for node in g.nodes.iter() {
            if matches!(node.payload, NodePayload::Param) {
                seen_params += 1;
            }
        }
        assert_eq!(seen_params, 2, "expected both Param nodes to be preserved");
        // Ensure return remains and only live path nodes are present besides
        // params.
        assert!(g.ret_node_ref.is_some());
        // Ensure no node references are out of bounds post-remap.
        for i in 0..g.nodes.len() {
            for dep in operands(&g.nodes[i].payload) {
                assert!(dep.index < g.nodes.len());
            }
        }
    }

    #[test]
    fn dead_nodes_unreachable_literal() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  u: bits[1] = literal(value=0, id=1)
  a: bits[1] = literal(value=1, id=2)
  b: bits[1] = literal(value=0, id=3)
  and.4: bits[1] = and(a, b, id=4)
  ret identity.5: bits[1] = identity(and.4, id=5)
}"#,
        );

        // Identify the unreachable literal node 'u' as the literal that is not
        // an operand of the 'and' node.
        let mut a_ref: Option<NodeRef> = None;
        let mut b_ref: Option<NodeRef> = None;
        let mut and_ref: Option<NodeRef> = None;
        for (i, node) in f.nodes.iter().enumerate() {
            if let NodePayload::Nary(NaryOp::And, elems) = &node.payload {
                assert_eq!(elems.len(), 2);
                and_ref = Some(NodeRef { index: i });
                a_ref = Some(elems[0]);
                b_ref = Some(elems[1]);
            }
        }
        let a = a_ref.expect("expected lhs operand");
        let b = b_ref.expect("expected rhs operand");

        let mut u_ref: Option<NodeRef> = None;
        for (i, node) in f.nodes.iter().enumerate() {
            if let NodePayload::Literal(_) = &node.payload {
                let nr = NodeRef { index: i };
                if nr != a && nr != b {
                    u_ref = Some(nr);
                }
            }
        }
        let u = u_ref.expect("expected unreachable literal");

        let dead = get_dead_nodes(&f);
        assert!(dead.contains(&u), "unreachable literal should be dead");
        assert!(!dead.contains(&a));
        assert!(!dead.contains(&b));
        assert!(!dead.contains(&and_ref.unwrap()));
    }

    #[test]
    fn remove_dead_nodes_preserves_effect_nodes_and_their_token_chain() {
        let f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  x: bits[1] = param(name=x, id=1)
  tok: token = after_all(id=2)
  tr: token = trace(tok, x, format="x={}", data_operands=[x], verbosity=0, id=3)
  cv: () = cover(x, label="hit", id=4)
  as: token = assert(tr, x, message="failed", label="a", id=5)
  dead: bits[1] = not(x, id=6)
  ret out: bits[1] = identity(x, id=7)
}"#,
        );

        let dead = get_dead_nodes(&f);
        assert!(dead.iter().any(|nr| f.get_node(*nr).text_id == 6));
        for effect_id in [2, 3, 4, 5] {
            assert!(
                dead.iter().all(|nr| f.get_node(*nr).text_id != effect_id),
                "effect/token dependency node {effect_id} was classified as dead"
            );
        }

        let g = remove_dead_nodes(&f);
        for effect_id in [2, 3, 4, 5] {
            assert!(g.nodes.iter().any(|node| node.text_id == effect_id));
        }
        assert!(g.nodes.iter().all(|node| node.text_id != 6));
    }

    #[test]
    fn package_dce_keeps_unused_calls_with_transitive_effects() {
        let fixture = r#"package test
fn leaf(x: bits[1] id=1) -> bits[1] {
  LEAF_EFFECT
  ret value: bits[1] = identity(x, id=4)
}
fn mapper(x: bits[1] id=5) -> bits[1] {
  ret mapped: bits[1] = invoke(x, to_apply=leaf, id=6)
}
fn step(i: bits[2] id=7, acc: bits[1] id=8) -> bits[1] {
  ret updated: bits[1] = invoke(acc, to_apply=mapper, id=9)
}
fn relay(x: bits[1] id=15) -> bits[1] {
  ret forwarded: bits[1] = invoke(x, to_apply=mapper, id=16)
}
top fn entry(xs: bits[1][2] id=10, initial: bits[1] id=11) -> bits[1] {
  unused_map: bits[1][2] = map(xs, to_apply=mapper, id=12)
  unused_loop: bits[1] = counted_for(initial, trip_count=2, stride=1, body=step, id=13)
  unused_call: bits[1] = invoke(initial, to_apply=relay, id=17)
  ret result: bits[1] = identity(initial, id=14)
}"#;
        let assertion = r#"tok: token = after_all(id=2)
  check: token = assert(tok, x, message="predicate failed", label="check_x", id=3)"#;
        for (effect, expected_calls) in [("", vec![]), (assertion, vec!["mapper", "relay", "step"])]
        {
            let source = fixture.replace("LEAF_EFFECT", effect);
            let package = Parser::new(&source).parse_and_validate_package().unwrap();
            let reduced =
                remove_dead_nodes_in_package(&package, package.get_top_fn().unwrap()).unwrap();
            assert_eq!(
                direct_function_references(&reduced)
                    .into_iter()
                    .collect::<Vec<_>>(),
                expected_calls
            );
        }
    }

    #[test]
    fn remove_dead_nodes_may_remove_unused_assumed_in_bounds_accesses() {
        let f = parse_fn(
            r#"fn f(a: bits[8][2] id=1, v: bits[8] id=2, i: bits[2] id=3) -> bits[8] {
  a: bits[8][2] = param(name=a, id=1)
  v: bits[8] = param(name=v, id=2)
  i: bits[2] = param(name=i, id=3)
  dead_index: bits[8] = array_index(a, indices=[i], assumed_in_bounds=true, id=4)
  dead_update: bits[8][2] = array_update(a, v, indices=[i], assumed_in_bounds=true, id=5)
  ret out: bits[8] = identity(v, id=6)
}"#,
        );

        let dead = get_dead_nodes(&f);
        for id in [4, 5] {
            assert!(dead.iter().any(|nr| f.get_node(*nr).text_id == id));
        }
        let g = remove_dead_nodes(&f);
        assert!(g.nodes.iter().all(|node| !matches!(node.text_id, 4 | 5)));
    }
}
