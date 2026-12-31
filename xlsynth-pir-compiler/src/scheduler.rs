// SPDX-License-Identifier: Apache-2.0

//! One list scheduler for scalar pressure, scratch space and in-place writes.
//! Only data and effect dependencies are mandatory. Liveness is proved again
//! against the final schedule before any storage may be overwritten.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use xlsynth_pir::ir::{NodeRef, Type};

use crate::fused_graph::FusedGraph;
use crate::in_place_analysis::{in_place_candidate, last_reads};
use crate::{CompilerError, NativeValueLayout, NodeSchedule, PlannedFunction};

/// Max-heap priority among nodes whose hard dependencies have been met.
#[derive(Clone, Copy, PartialEq, Eq, Ord, PartialOrd)]
struct Priority {
    // Ordinary nodes outrank writes with outstanding readers. If every
    // candidate must copy, choose the smallest copy to break the tie.
    copy_cost: Reverse<usize>,
    released_bytes: usize,
    new_buffer: Reverse<usize>,
    scalar_gain: isize,
    scalar_operands: usize,
    position: Reverse<usize>,
}

/// A last-use bonus belongs to the sole remaining reader of this value.
/// XOR lets us locate it without scanning the fanout on every edge.
#[derive(Default)]
struct Uses {
    count: usize,
    readers_xor: usize,
    scalar: bool,
    borrows_storage: bool,
    bytes: usize,
}

/// Per-node hard edges, soft read-before-write preferences and priority.
#[derive(Default)]
struct Node {
    successors: Vec<usize>,
    predecessors: usize,
    writers: Vec<usize>,
    readers: usize,
    copy_bytes: usize,
    new_buffer: usize,
    released_bytes: usize,
    scalar_gain: isize,
    scalar_operands: usize,
    reads: Vec<usize>,
    scheduled: bool,
}

impl Node {
    /// A live node's score only increases, so stale heap entries are harmless.
    fn enqueue(&self, pos: usize, ready: &mut BinaryHeap<Priority>) {
        if self.predecessors == 0 && !self.scheduled {
            ready.push(Priority {
                copy_cost: Reverse(if self.readers == 0 {
                    0
                } else {
                    self.copy_bytes
                }),
                released_bytes: self.released_bytes,
                new_buffer: Reverse(self.new_buffer),
                scalar_gain: self.scalar_gain,
                scalar_operands: self.scalar_operands,
                position: Reverse(pos),
            });
        }
    }

    /// Update the priority when only one consumer of a value remains.
    fn credit_last_use(&mut self, usage: &Uses) {
        self.released_bytes = self.released_bytes.saturating_add(usage.bytes);
        self.scalar_gain += isize::from(usage.scalar);
    }
}

/// Use PIR order to estimate the last read of each borrowed view.
/// The final order is selected once, with dynamic last-user priorities.
pub(super) fn schedule(
    graph: &FusedGraph<'_>,
    order: Vec<NodeRef>,
    schedule: NodeSchedule,
    callees: &HashMap<String, PlannedFunction<'_>>,
) -> Result<Vec<NodeRef>, CompilerError> {
    let mut writer = vec![None; graph.len()];
    let mut dag: Vec<_> = order.iter().map(|_| Node::default()).collect();
    let mut uses: Vec<_> = order.iter().map(|_| Uses::default()).collect();
    let mut positions = vec![0; graph.len()];
    let mut seen = vec![usize::MAX; graph.len()];
    let track_storage = !matches!(schedule, NodeSchedule::ScalarOnly)
        && order.iter().any(|&n| {
            let op = graph.op(n);
            matches!(op.ty(), Type::Array(_)) || in_place_candidate(op, callees).is_some()
        });
    let last = if track_storage {
        last_reads(graph, &order)
    } else {
        Vec::new()
    };
    for (pos, &n) in order.iter().enumerate() {
        positions[n.index] = pos;
        let op = graph.op(n);
        uses[pos].scalar = matches!(op.ty(), Type::Bits(0..=64));
        // The initial order is topological. Inspect each view once even if
        // many updates read the same select with a large list of arms.
        uses[pos].borrows_storage = track_storage && !op.borrowed_operands().is_empty();
        if track_storage
            && matches!(op.ty(), Type::Array(_))
            && last[n.index].pos < order.len()
            && !graph.has_destination(n)
            && op.needs_destination_buffer()
        {
            uses[pos].bytes = NativeValueLayout::from_type(op.ty())?.byte_count();
        }
        if track_storage
            && let Some(source) = in_place_candidate(op, callees)
            && (!graph.has_destination(n) || op.invoke().is_some())
            && !graph.has_destination(source)
            // Delaying writes through borrowed wide views can extend many
            // live ranges even when the underlying register cannot be reused.
            && (!matches!(op.ty(), Type::Bits(_))
                || !uses[positions[source.index]].borrows_storage)
            && last[source.index].pos < order.len()
            && !graph.op(source).is_input_or_literal()
        {
            writer[source.index] = Some(pos);
            dag[pos].copy_bytes = NativeValueLayout::from_type(graph.op(source).ty())?.byte_count();
        }
    }

    let mut effect = None;
    for (pos, &n) in order.iter().enumerate() {
        let op = graph.op(n);
        let view = uses[pos].borrows_storage;
        for arg in op.operands() {
            if seen[arg.index] == pos {
                continue;
            }
            seen[arg.index] = pos;
            let source = positions[arg.index];
            dag[source].successors.push(pos);
            dag[pos].predecessors += 1;
            let usage = &mut uses[source];
            dag[pos].scalar_operands += usize::from(usage.scalar);
            // A deferred load may happen later than the view itself. A new
            // order can change its last consumer, so this is only a hint.
            let reader = if view && matches!(graph.op(arg).ty(), Type::Array(_) | Type::Bits(65..))
            {
                last[n.index].pos
            } else {
                pos
            };
            if reader >= order.len() {
                continue;
            }
            if usage.scalar || usage.bytes != 0 {
                usage.count += 1;
                usage.readers_xor ^= reader;
                dag[reader].reads.push(source);
            }
            if let Some(w) = writer[arg.index]
                && w != pos
                && w != reader
            {
                dag[reader].writers.push(w);
                dag[w].readers += 1;
            }
        }
        if matches!(schedule, NodeSchedule::Interpreter)
            && op.is_side_effecting()
            && let Some(prev) = effect.replace(pos)
        {
            dag[prev].successors.push(pos);
            dag[pos].predecessors += 1;
        }
    }
    for (pos, usage) in uses.iter().enumerate() {
        if usage.scalar && (usage.count != 0 || Some(order[pos]) == graph.return_node()) {
            dag[pos].scalar_gain -= 1;
        }
        if usage.count == 1 {
            let user = usage.readers_xor;
            dag[user].credit_last_use(usage);
            // Delay an array update whose only reader constructs a result.
            // Its scratch slot can then serve other fields first.
            if usage.bytes != 0
                && graph.op(order[pos]).in_place_update_operand().is_some()
                && graph.has_destination(order[user])
                && graph.op(order[user]).is_aggregate_constructor()
            {
                dag[pos].new_buffer = usage.bytes;
            }
        }
    }
    let mut ready = BinaryHeap::new();
    for (pos, node) in dag.iter().enumerate() {
        node.enqueue(pos, &mut ready);
    }
    let mut result = Vec::with_capacity(order.len());
    while let Some(priority) = ready.pop() {
        let pos = priority.position.0;
        if dag[pos].scheduled {
            continue;
        }
        dag[pos].scheduled = true;
        result.push(order[pos]);
        for source in std::mem::take(&mut dag[pos].reads) {
            let usage = &mut uses[source];
            usage.count -= 1;
            usage.readers_xor ^= pos;
            if usage.count == 1 {
                let reader = usage.readers_xor;
                dag[reader].credit_last_use(usage);
                dag[reader].enqueue(reader, &mut ready);
            }
        }
        for w in std::mem::take(&mut dag[pos].writers) {
            dag[w].readers -= 1;
            if dag[w].readers == 0 {
                dag[w].enqueue(w, &mut ready);
            }
        }
        for user in std::mem::take(&mut dag[pos].successors) {
            dag[user].predecessors -= 1;
            if dag[user].predecessors == 0 {
                dag[user].enqueue(user, &mut ready);
            }
        }
    }
    if result.len() != order.len() {
        return Err(CompilerError::InvalidFunction(format!(
            "function '{}' contains a dependency cycle",
            graph.name()
        )));
    }
    Ok(result)
}
