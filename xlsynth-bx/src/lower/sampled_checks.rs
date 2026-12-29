// SPDX-License-Identifier: Apache-2.0

//! Expose a clocked test action's helper checks as a sampled predicate.
//! Design assertions stay in the block and fire on the clock edge instead.

use std::collections::HashMap;
use xlsynth_pir::ir::{Block, NaryOp, NodePayload, Unop};

/// Generated testbench token names survive package ID rebasing and inlining.
pub(super) fn token_name(port: usize) -> String {
    format!("__bx_sample_token_{port}")
}

/// The inliner resolves projections of the implicit (token, value) pairs.
/// Each sampled binding owns a disjoint chain ending at an empty after_all.
/// Walk only token predecessors: following data operands would accidentally
/// sample assertions from the DUT or another step.
pub(super) fn connect(block: &mut Block, ports: impl Iterator<Item = usize>) -> Result<(), String> {
    let outputs: Vec<_> = block
        .output_ports()
        .map(|p| block.output_value(p))
        .collect();
    let named: HashMap<_, _> = block
        .node_refs()
        .into_iter()
        .filter_map(|r| block.get_node(r).name.clone().map(|name| (name, r)))
        .collect();
    for port in ports {
        let mut tail = *named
            .get(&token_name(port))
            .ok_or_else(|| format!("missing assertion token for test output {port}"))?;
        let mut checks = Vec::new();
        loop {
            let node = block.get_node_mut(tail);
            match node.payload {
                NodePayload::AfterAll(ref tokens) if tokens.is_empty() => break,
                NodePayload::Unop(Unop::Identity, token) => tail = token,
                NodePayload::Assert {
                    token, activate, ..
                } => {
                    checks.push(activate);
                    node.replace_payload(NodePayload::Unop(Unop::Identity, token));
                    tail = token;
                }
                _ => {
                    return Err(format!(
                        "unexpected test token producer: {}",
                        node.payload.get_operator()
                    ));
                }
            }
        }
        // Zero-trip loops leave the original true predicate in place.
        if !checks.is_empty() {
            block
                .get_node_mut(outputs[port])
                .replace_payload(NodePayload::Nary(NaryOp::And, checks));
        }
    }
    block.compact_and_toposort()
}
