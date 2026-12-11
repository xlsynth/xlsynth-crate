// SPDX-License-Identifier: Apache-2.0

//! Measures operand widths in the original PIR graph. Fuzzing and replay
//! use the generator's live operation references to count each node once.

use std::collections::BTreeMap;

use serde::{Serialize, Serializer};
use xlsynth_pir::ir::{NodeGraph, Type};
use xlsynth_pir::ir_random::GeneratedFnStats;
use xlsynth_pir::ir_utils::operands;

/// Occurrences of each ordered scalar operand signature, grouped by PIR op.
#[derive(Default, Serialize)]
#[serde(transparent)]
pub struct OperandWidths(BTreeMap<String, Signatures>);

/// Serializes numeric vectors as arrays so consumers can read widths without
/// decoding string keys.
#[derive(Default)]
struct Signatures(BTreeMap<Vec<usize>, usize>);

impl Serialize for Signatures {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Row<'a> {
            operand_widths: &'a [usize],
            nodes: usize,
        }
        serializer.collect_seq(self.0.iter().map(|(widths, &nodes)| Row {
            operand_widths: widths,
            nodes,
        }))
    }
}

impl OperandWidths {
    /// Accumulates structural coverage. The caller selects the samples to
    /// credit. The graph and statistics must come from the same generation.
    pub fn record(&mut self, graph: &NodeGraph, stats: &GeneratedFnStats) {
        for &node_ref in &stats.live_operation_refs {
            let node = graph.get_node(node_ref);
            let widths = operands(&node.payload)
                .into_iter()
                .map(|arg| match graph.get_node_ty(arg) {
                    Type::Bits(width) => Some(*width),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            if let Some(widths) = widths {
                let op = self
                    .0
                    .entry(node.payload.get_operator().to_owned())
                    .or_default();
                *op.0.entry(widths).or_default() += 1;
            }
        }
    }

    pub(crate) fn count(&self, op: &str, widths: &[usize]) -> usize {
        self.0
            .get(op)
            .and_then(|s| s.0.get(widths))
            .copied()
            .unwrap_or(0)
    }
}
