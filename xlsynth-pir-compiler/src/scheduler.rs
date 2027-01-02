// SPDX-License-Identifier: Apache-2.0

//! One list scheduler for scalar pressure, scratch space and in-place writes.
//! Only data and token dependencies are mandatory. Liveness is proved again
//! against the final schedule before any storage may be overwritten.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use xlsynth_pir::ir::{NodeRef, Type};

use crate::fused_graph::FusedGraph;
use crate::{CompilerError, NativeValueLayout};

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
    // A view with multiple possible sources holds each one until all
    // consumers of the view have run.
    holds: usize,
    scalar: bool,
    bytes: usize,
}

/// Per-node hard edges, soft read-before-write preferences and priority.
#[derive(Default)]
struct Node {
    successors: Vec<usize>,
    predecessors: usize,
    borrowed: Vec<usize>,
    update_of: Option<usize>,
    copy_bytes: usize,
    new_buffer: usize,
    released_bytes: usize,
    scalar_gain: isize,
    scalar_operands: usize,
    reads: Vec<usize>,
    register_result: bool,
    scheduled: bool,
}

impl Node {
    /// A live node's score only increases, so stale heap entries are harmless.
    fn enqueue(&self, pos: usize, ready: &mut BinaryHeap<Priority>) {
        if self.predecessors == 0 && !self.scheduled {
            ready.push(Priority {
                copy_cost: Reverse(self.copy_bytes),
                released_bytes: self.released_bytes,
                new_buffer: Reverse(self.new_buffer),
                scalar_gain: self.scalar_gain,
                scalar_operands: self.scalar_operands,
                position: Reverse(pos),
            });
        }
    }
}

/// All readers of a single-source view count against the same storage.
/// A select between different sources instead holds each possible input
/// once, without expanding the set of possible owners at every use.
fn track_storage(
    graph: &FusedGraph<'_>,
    n: NodeRef,
    pos: usize,
    storage: &mut [Option<usize>],
    seen: &mut [usize],
    dag: &mut [Node],
    uses: &mut [Uses],
) -> Result<(), CompilerError> {
    if graph.is_register_candidate(n) {
        // A register can be overwritten, but never releases scratch space.
        storage[n.index] = Some(pos);
        return Ok(());
    }
    let op = graph.op(n);
    let borrowed = op.borrowed_operands();
    if let Some(first) = borrowed.first() {
        let source = storage[first.index];
        if borrowed.iter().all(|arg| storage[arg.index] == source) {
            storage[n.index] = source;
        } else {
            for arg in borrowed {
                if let Some(parent) = storage[arg.index]
                    && seen[parent] != pos
                {
                    seen[parent] = pos;
                    uses[parent].holds += 1;
                    dag[pos].borrowed.push(parent);
                }
            }
            storage[n.index] = Some(pos);
        }
        if let Some(owner) = storage[n.index] {
            if graph.return_node() == Some(n) {
                // A function reads its result after the last instruction.
                uses[owner].holds += 1;
            } else if graph.has_destination(n) || dag[pos].register_result {
                // A block copies the view to its destination immediately.
                uses[owner].add_reader(pos);
                dag[pos].reads.push(owner);
            }
        }
    } else if (op.needs_destination_buffer()
        || (op.callee_name().is_some()
            && matches!(op.ty(), Type::Array(_) | Type::Tuple(_) | Type::Bits(65..))))
        && !graph.has_destination(n)
    {
        storage[n.index] = Some(pos);
        let update = op.in_place_update_operand();
        if matches!(op.ty(), Type::Array(_)) || update.is_some() {
            let bytes = NativeValueLayout::from_type(op.ty())?.byte_count();
            if matches!(op.ty(), Type::Array(_)) {
                uses[pos].bytes = bytes;
            }
            if let Some(source) = update
                && let Some(owner) = storage[source.index]
                // A two-way select can become a writable buffer if all its
                // other readers retire first. Its arms remain live until
                // analysis proves that we can actually consume one.
                && (dag[owner].borrowed.is_empty()
                    || !graph.op(source).overwrite_choices().is_empty())
            {
                dag[pos].update_of = Some(owner);
                dag[pos].copy_bytes = bytes;
            }
        }
    }
    Ok(())
}

impl Uses {
    fn add_reader(&mut self, pos: usize) {
        self.count += 1;
        self.readers_xor ^= pos;
    }

    /// Credit the operation that releases the storage, and remove the
    /// copy penalty if it is an update of that same allocation.
    fn credit_last_use(&self, source: usize, dag: &mut [Node]) -> Option<usize> {
        if self.holds != 0 || self.count != 1 {
            return None;
        }
        let reader = self.readers_xor;
        let node = &mut dag[reader];
        node.released_bytes = node.released_bytes.saturating_add(self.bytes);
        node.scalar_gain += isize::from(self.scalar);
        if node.update_of == Some(source) {
            node.copy_bytes = 0;
        }
        Some(reader)
    }
}

/// Retire actual reads, then release any multi-source views that died.
/// Each edge is retired once, including for chains of nested selects.
fn retire_reads(
    pos: usize,
    dag: &mut [Node],
    uses: &mut [Uses],
    pending: &mut Vec<usize>,
    ready: &mut BinaryHeap<Priority>,
) {
    let mut reads = std::mem::take(&mut dag[pos].reads).into_iter();
    loop {
        let source = if let Some(source) = reads.next() {
            uses[source].count -= 1;
            uses[source].readers_xor ^= pos;
            source
        } else if let Some(parent) = pending.pop() {
            uses[parent].holds -= 1;
            parent
        } else {
            break;
        };
        let usage = &uses[source];
        if let Some(reader) = usage.credit_last_use(source, dag) {
            dag[reader].enqueue(reader, ready);
        } else if usage.count == 0 && usage.holds == 0 {
            pending.append(&mut dag[source].borrowed);
        }
    }
}

/// Charge each storage read to its actual consumer. Keep data and effect
/// dependencies on the original graph independent of these priorities.
pub(super) fn schedule(
    graph: &FusedGraph<'_>,
    order: Vec<NodeRef>,
) -> Result<Vec<NodeRef>, CompilerError> {
    let mut storage = vec![None; graph.len()];
    let mut dag: Vec<_> = order.iter().map(|_| Node::default()).collect();
    let mut uses: Vec<_> = order.iter().map(|_| Uses::default()).collect();
    let mut positions = vec![0; graph.len()];
    let mut seen = vec![usize::MAX; graph.len()];
    let track_buffers = order.iter().any(|&n| {
        let op = graph.op(n);
        matches!(op.ty(), Type::Array(_)) || op.in_place_update_operand().is_some()
    });
    for (pos, &n) in order.iter().enumerate() {
        positions[n.index] = pos;
        uses[pos].scalar = matches!(graph.op(n).ty(), Type::Bits(0..=64));
    }
    // Candidate register stores are assigned only after scheduling. Count
    // their borrowed views as reads now, while still letting an update
    // compete for in-place storage.
    for &result in graph.register_candidates.values() {
        dag[positions[result.index]].register_result = true;
    }

    let mut seen_storage = vec![usize::MAX; order.len()];
    for (pos, &n) in order.iter().enumerate() {
        let op = graph.op(n);
        if track_buffers {
            track_storage(
                graph,
                n,
                pos,
                &mut storage,
                &mut seen_storage,
                &mut dag,
                &mut uses,
            )?;
        }
        for arg in op.operands() {
            if seen[arg.index] == pos {
                continue;
            }
            seen[arg.index] = pos;
            let source = positions[arg.index];
            dag[source].successors.push(pos);
            dag[pos].predecessors += 1;
            if uses[source].scalar {
                dag[pos].scalar_operands += 1;
                uses[source].add_reader(pos);
                dag[pos].reads.push(source);
            } else if let Some(owner) = storage[arg.index]
                && storage[n.index] != Some(owner)
                && seen_storage[owner] != pos
            {
                // A projection passes its storage on. Multiple operands
                // reading that same storage retire together at this node.
                seen_storage[owner] = pos;
                uses[owner].add_reader(pos);
                dag[pos].reads.push(owner);
            }
        }
    }
    for (pos, usage) in uses.iter().enumerate() {
        if usage.scalar && (usage.count != 0 || Some(order[pos]) == graph.return_node()) {
            dag[pos].scalar_gain -= 1;
        }
        // Delay an array update whose only reader constructs a result.
        // Its scratch slot can then serve other fields first.
        if let Some(user) = usage.credit_last_use(pos, &mut dag)
            && usage.bytes != 0
            && graph.op(order[pos]).in_place_update_operand().is_some()
            && graph.has_destination(order[user])
            && graph.op(order[user]).is_aggregate_constructor()
        {
            dag[pos].new_buffer = usage.bytes;
        }
    }
    let mut pending = Vec::new();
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
        retire_reads(pos, &mut dag, &mut uses, &mut pending, &mut ready);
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
