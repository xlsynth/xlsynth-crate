// SPDX-License-Identifier: Apache-2.0

//! Expand static counted loops into chains of function calls.

use xlsynth_pir::block_invoke_inline::expand_iterations;
use xlsynth_pir::ir::{Fn as Function, NodeGraph, NodePayload, NodeRef, Unop};
use xlsynth_pir::ir_utils::{operands, remap_payload_with};

/// Expand each counted loop with at most `max_trip_count` iterations whose
/// body is returned by `lookup`. Use a verified graph and the package's
/// highest node ID. Larger loops remain available to normal lowering.
///
/// Panics if a fresh node ID would overflow.
pub fn unroll_counted_loops<'a>(
    graph: &mut NodeGraph,
    params: &mut [NodeRef],
    results: &mut [NodeRef],
    last_id: &mut usize,
    max_trip_count: usize,
    lookup: impl Fn(&str) -> Option<&'a Function>,
) -> Result<(), String> {
    if !graph
        .nodes
        .iter()
        .any(|node| matches!(node.payload, NodePayload::CountedFor { .. }))
    {
        return Ok(());
    }
    for (index, node) in graph.nodes.iter().enumerate() {
        if operands(&node.payload).iter().any(|r| r.index >= index) {
            return Ok(());
        }
    }

    // Preserve independent events in program order. Forward references to
    // replaced loops to the final carry (the initial value for zero trips).
    let mut nodes = Vec::with_capacity(graph.nodes.len());
    let mut aliases: Vec<NodeRef> = Vec::with_capacity(graph.nodes.len());
    for mut node in std::mem::take(&mut graph.nodes) {
        node.payload = remap_payload_with(&node.payload, |(_, r)| aliases[r.index]);
        if let NodePayload::CountedFor {
            body,
            trip_count,
            stride,
            ..
        } = &node.payload
            && *trip_count <= max_trip_count
            && trip_count.saturating_sub(1).checked_mul(*stride).is_some()
            && let Some(callee) = lookup(body)
        {
            let result = expand_iterations(&node, callee, &mut nodes, last_id)?;
            let NodePayload::Unop(Unop::Identity, carry) = result else {
                unreachable!("counted_for expansion returns its final carry");
            };
            aliases.push(carry);
        } else {
            aliases.push(NodeRef { index: nodes.len() });
            nodes.push(node);
        }
    }
    graph.nodes = nodes;
    for r in params.iter_mut().chain(results) {
        *r = aliases[r.index];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir::Package;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_verify::verify_package;

    /// Unroll a chain with trip counts 2, 3, 2, and 0.
    fn unroll_loops(limit: usize, last_id: &mut usize) -> Result<Package, String> {
        let pkg = Parser::new(
            r#"package loops
fn step(i: bits[129] id=1, x: bits[8] id=2, k: bits[8] id=3) -> bits[8] {
  ret sum: bits[8] = add(x, k, id=4)
}
top fn f(x: bits[8] id=5) -> bits[8] {
  a: bits[8] = counted_for(x, trip_count=2, stride=3, body=step, invariant_args=[x], id=6)
  b: bits[8] = counted_for(a, trip_count=3, stride=1, body=step, invariant_args=[x], id=7)
  c: bits[8] = counted_for(b, trip_count=2, stride=1, body=step, invariant_args=[x], id=8)
  ret z: bits[8] = counted_for(c, trip_count=0, stride=1, body=step, invariant_args=[x], id=9)
}"#,
        )
        .parse_and_verify_package()
        .map_err(|e| e.to_string())?;
        let mut output = pkg.clone();
        let f = output.get_fn_mut("f").unwrap();
        unroll_counted_loops(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            last_id,
            limit,
            |name| pkg.get_fn(name),
        )?;
        verify_package(&output).map_err(|e| e.to_string())?;
        Ok(output)
    }

    #[test]
    fn apply_trip_limit_independently_and_preserve_zero_trip_carry() -> Result<(), String> {
        // Both two-trip loops fit independently. The three-trip loop
        // between them stays intact. Each iteration needs two fresh IDs.
        for (limit, expanded) in [(2, true), (1, false)] {
            let mut id = 9;
            let output = unroll_loops(limit, &mut id)?;
            let f = output.get_fn("f").unwrap();
            let result = f.get_node(f.ret_node_ref.unwrap());
            let calls: Vec<_> = f
                .nodes
                .iter()
                .filter(|node| matches!(node.payload, NodePayload::Invoke { .. }))
                .map(|node| node.text_id)
                .collect();
            let loops: Vec<_> = f
                .nodes
                .iter()
                .filter(|node| matches!(node.payload, NodePayload::CountedFor { .. }))
                .map(|node| node.text_id)
                .collect();
            if expanded {
                assert_eq!(calls, [11, 13, 15, 17]);
                assert_eq!(loops, [7]);
                assert_eq!(result.text_id, 17);
            } else {
                assert!(calls.is_empty());
                assert_eq!(loops, [6, 7, 8]);
                assert_eq!(result.text_id, 8);
                assert_eq!(id, 9);
            }
        }
        Ok(())
    }

    #[test]
    fn unrolling_can_use_the_last_node_id() -> Result<(), String> {
        let mut id = usize::MAX - 8;
        let output = unroll_loops(2, &mut id)?;
        let f = output.get_fn("f").unwrap();
        assert_eq!(f.get_node(f.ret_node_ref.unwrap()).text_id, usize::MAX);
        Ok(())
    }

    #[test]
    #[should_panic(expected = "IR node ID overflow")]
    fn unrolling_panics_when_the_last_iteration_runs_out_of_ids() {
        let mut id = usize::MAX - 7;
        unroll_loops(2, &mut id).unwrap();
    }
}
