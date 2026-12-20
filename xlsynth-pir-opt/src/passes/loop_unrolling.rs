// SPDX-License-Identifier: Apache-2.0

//! Bounded expansion of static counted loops into chains of function calls.

use std::collections::HashSet;

use xlsynth_pir::block_invoke_inline::expand_iterations;
use xlsynth_pir::ir::{Fn as Function, NodeGraph, NodePayload, NodeRef, Unop};
use xlsynth_pir::ir_utils::{operands, remap_payload_with};

/// A shared expansion budget for a set of graphs using the same node ID space.
/// Each iteration creates an index literal and an invoke. Charge a word
/// per invariant reference and per 64 bits of the induction literal, so a
/// wide signature or index cannot consume unbounded space.
pub struct LoopUnroller {
    remaining_iterations: usize,
    remaining_words: usize,
    calls: HashSet<usize>,
}

impl LoopUnroller {
    pub fn new(iterations: usize, words: usize) -> Self {
        Self {
            remaining_iterations: iterations,
            remaining_words: words,
            calls: HashSet::new(),
        }
    }

    /// IDs of the invokes introduced by this pass. Ordinary invokes may call
    /// the same function. Their inlining policy can differ.
    pub fn into_call_ids(self) -> HashSet<usize> {
        self.calls
    }

    /// Expand loops whose body is returned by `lookup`, preserving result and
    /// parameter ordering. Use a verified graph and its package's highest node
    /// ID. A loop that does not fit remains available to the normal lowering.
    pub fn unroll<'a>(
        &mut self,
        graph: &mut NodeGraph,
        params: &mut [NodeRef],
        results: &mut [NodeRef],
        last_id: &mut usize,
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
                invariant_args,
                stride,
                ..
            } = &node.payload
                && *trip_count <= self.remaining_iterations
                && trip_count.saturating_sub(1).checked_mul(*stride).is_some()
                && *trip_count <= (usize::MAX - *last_id) / 2
                && let Some(callee) = lookup(body)
                && let Some(words) = invariant_args
                    .len()
                    .checked_add(callee.get_param(0).ty.bit_count().div_ceil(64))
                && let Some(cost) = words.checked_mul(*trip_count)
                && cost <= self.remaining_words
            {
                let start = nodes.len();
                let result = expand_iterations(&node, callee, &mut nodes, last_id)?;
                let NodePayload::Unop(Unop::Identity, carry) = result else {
                    unreachable!("counted_for expansion returns its final carry");
                };
                self.remaining_iterations -= *trip_count;
                self.remaining_words -= cost;
                self.calls.extend(nodes[start..].iter().filter_map(|n| {
                    matches!(n.payload, NodePayload::Invoke { .. }).then_some(n.text_id)
                }));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_verify::verify_package;

    #[test]
    fn charge_only_expanded_calls_and_preserve_zero_trip_carry() -> Result<(), String> {
        let pkg = Parser::new(
            r#"package loops
fn step(i: bits[129] id=1, x: bits[8] id=2, k: bits[8] id=3) -> bits[8] {
  ret sum: bits[8] = add(x, k, id=4)
}
top fn f(x: bits[8] id=5) -> bits[8] {
  a: bits[8] = counted_for(x, trip_count=2, stride=3, body=step, invariant_args=[x], id=6)
  ret b: bits[8] = counted_for(a, trip_count=0, stride=1, body=step, invariant_args=[x], id=7)
}"#,
        )
        .parse_and_verify_package()
        .map_err(|e| e.to_string())?;
        // The two iterations cost (three induction words + one invariant) each.
        for (iterations, words, max_id, expanded) in [
            (2, 8, 7, true),
            (1, 8, 7, false),
            (2, 7, 7, false),
            (2, 8, usize::MAX - 3, false),
        ] {
            let mut unroller = LoopUnroller::new(iterations, words);
            let mut output = pkg.clone();
            let f = output.get_fn_mut("f").unwrap();
            let mut id = max_id;
            unroller.unroll(
                &mut f.graph,
                &mut f.params,
                f.ret_node_ref.as_mut_slice(),
                &mut id,
                |name| pkg.get_fn(name),
            )?;
            let result = f.get_node(f.ret_node_ref.unwrap());
            let calls = unroller.into_call_ids();
            if expanded {
                assert_eq!(calls, HashSet::from([9, 11]));
                assert_eq!(result.text_id, 11);
                assert!(matches!(result.payload, NodePayload::Invoke { .. }));
            } else {
                assert!(calls.is_empty());
                assert_eq!(id, max_id);
                assert!(matches!(
                    result.payload,
                    NodePayload::CountedFor { trip_count: 2, .. }
                ));
            }
            verify_package(&output).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}
