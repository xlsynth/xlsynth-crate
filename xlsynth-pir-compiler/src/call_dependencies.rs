// SPDX-License-Identifier: Apache-2.0

//! Reuse a pure call's output before packing any arguments. Each call owns
//! its output slot across evaluations of a block. Only its validity is new.

use std::collections::HashSet;
use std::ops::Range;

use crate::{Body, NodePayload, PlannedFunctions, is_observable_effect_root, operands};

#[derive(Default)]
pub(super) struct CallDependencies {
    // Each port or register lists the scratch offsets it invalidates.
    pub readers: Vec<Vec<usize>>,
    pub flags: Range<usize>,
    pub registers: Vec<(usize, Range<usize>)>,
}

impl CallDependencies {
    pub fn invalidate(&self, scratch: &mut [u64], source: usize) {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(scratch);
        for &offset in &self.readers[source] {
            bytes[offset] = 0;
        }
    }
}

/// Only a block continuation has private, persistent scratch. Retained child
/// blocks must still run to write their next state, even on identical inputs.
pub(super) fn plan(program: &mut PlannedFunctions<'_>, top: &str) -> CallDependencies {
    let Body::Block(block) = program.plans[top].function else {
        return CallDependencies::default();
    };
    let pure: HashSet<_> = program
        .plans
        .values()
        .filter_map(|p| p.pure_leaf())
        .map(|f| f.name.as_str())
        .collect();
    if pure.is_empty() {
        return CallDependencies::default();
    }
    let graph = &block.graph;
    let mut source = vec![None; graph.nodes.len()];
    for (i, param) in graph.params.iter().enumerate() {
        source[param.index] = Some(i);
    }

    let cycle = program.plans.get_mut(top).expect("planned cycle");
    let mut readers = vec![Vec::new(); graph.params.len()];
    let mut seen = vec![None; graph.nodes.len()];
    let mut pending = Vec::new();
    let mut inputs = Vec::new();
    let first = program.scratch_byte_count;
    // A long chain of calls could otherwise revisit each prefix. Bound the
    // total number of edges walked and reader links created. Unfinished
    // calls use normal lowering, including any argument-based memoization.
    const EDGES_PER_NODE: usize = 8;
    let mut budget = cycle.order.len().saturating_mul(EDGES_PER_NODE);
    'sites: for &site in &cycle.order {
        let Some(call) = cycle.scratch_plan.call_sites.get_mut(&site) else {
            continue;
        };
        if call.output_offset.is_none() {
            continue;
        }

        // A non-leaf producer may observe events or read hidden state. Give
        // up on the entire call if any of its arguments comes from one.
        pending.clear();
        inputs.clear();
        pending.push(site);
        while let Some(n) = pending.pop() {
            if seen[n.index] == Some(site) {
                continue;
            }
            seen[n.index] = Some(site);
            if let Some(idx) = source[n.index] {
                inputs.push(idx);
                continue;
            }
            let op = &graph.get_node(n).payload;
            let safe = match op {
                NodePayload::Invoke { to_apply, .. } | NodePayload::Map { to_apply, .. } => {
                    pure.contains(to_apply.as_str())
                }
                _ => !is_observable_effect_root(op),
            };
            if !safe {
                continue 'sites;
            }
            let args = operands(op);
            let Some(left) = budget.checked_sub(args.len()) else {
                break 'sites;
            };
            budget = left;
            pending.extend(args);
        }

        // Publish only complete dependency sets. Every continuation starts
        // with zeroed scratch, so even a constant call runs the first time.
        let offset = program.scratch_byte_count;
        let Some(end) = offset.checked_add(1) else {
            break;
        };
        for &src in &inputs {
            readers[src].push(offset);
        }
        call.valid_offset = Some(offset);
        program.scratch_byte_count = end;
    }
    if program.scratch_byte_count == first {
        return CallDependencies::default();
    }
    CallDependencies {
        readers,
        flags: first..program.scratch_byte_count,
        registers: vec![],
    }
}
