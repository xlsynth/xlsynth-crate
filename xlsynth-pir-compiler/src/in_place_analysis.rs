// SPDX-License-Identifier: Apache-2.0

//! Analyze storage lifetimes and decide which operations can overwrite an
//! operand. No physical offsets are assigned here.

use std::collections::HashMap;
use xlsynth_pir::ir::NodeRef;

use crate::fused_graph::{FusedGraph, FusedOp};
use crate::{BufferRequirements, CallScratchPlan, CompilerError, NativeValueLayout};

/// Last position that might read each value's backing storage. A projection
/// can outlive the node producing the address. Propagate end positions through
/// views backwards instead of enumerating all possible storage owners of every
/// value.
pub(super) fn last_reads(graph: &FusedGraph<'_>, order: &[NodeRef]) -> Vec<usize> {
    let mut last = vec![0; graph.len()];
    if let Some(ret) = graph.return_node() {
        // Blocks store each result immediately. A function loads its return
        // value after all scheduled effects and computations.
        last[ret.index] = order.len();
    }
    for (pos, &n) in order.iter().enumerate().rev() {
        let op = graph.op(n);
        last[n.index] = last[n.index].max(pos);
        for arg in op.operands() {
            last[arg.index] = last[arg.index].max(pos);
        }
        for arg in op.borrowed_operands() {
            last[arg.index] = last[arg.index].max(last[n.index]);
        }
    }
    last
}

/// A projection can borrow a subarray of one scratch allocation. To allow
/// a write through a view, every alternative must have the same owner.
fn view_owner(op: FusedOp<'_>, owners: &[Option<NodeRef>]) -> Option<NodeRef> {
    let mut inputs = op.storage_sources().into_iter();
    let owner = owners[inputs.next()?.index]?;
    inputs
        .all(|arg| owners[arg.index] == Some(owner))
        .then_some(owner)
}

/// Storage requirements indexed by node, before scratch offsets are assigned.
pub(super) struct ReusePlan {
    /// Updates that consume an operand inherit its address.
    pub reuse: HashMap<NodeRef, NodeRef>,
    /// Only the first producer in a reuse chain needs a slot.
    pub slots: Vec<Option<BufferRequirements>>,
    /// Each slot remains live through the last read of its entire chain.
    pub last_reads: Vec<usize>,
}

/// The same overwrite test applies to an owned temporary or one version
/// of a register. The last read includes reads through all borrowed views.
fn dying_source(
    op: FusedOp<'_>,
    pos: usize,
    last: &[usize],
    owner: impl FnOnce(NodeRef) -> Option<NodeRef>,
) -> Option<NodeRef> {
    let source = op.in_place_update_operand()?;
    (last[owner(source)?.index] == pos).then_some(source)
}

/// Track complete same-register update chains before assigning bank offsets.
/// The forward pass records only links that start at a candidate register
/// or continue an already valid chain. A failed suffix never mutates a prefix.
pub(super) fn register_chains(
    graph: &FusedGraph<'_>,
    order: &[NodeRef],
    last: &[usize],
) -> Vec<Option<NodeRef>> {
    let mut origins = vec![None; graph.len()];
    for (pos, &n) in order.iter().enumerate() {
        origins[n.index] = if let Some(source) = dying_source(graph.op(n), pos, last, Some) {
            origins[source.index]
        } else {
            graph.register_origin(n)
        };
    }
    origins
}

/// Choose scratch slots after excluding the updates already bound to registers.
pub(super) fn analyze(
    graph: &FusedGraph<'_>,
    order: &[NodeRef],
    calls: &HashMap<NodeRef, CallScratchPlan>,
) -> Result<ReusePlan, CompilerError> {
    let mut reuse = HashMap::new();
    let registers = graph.block().and_then(|b| b.schedule.as_ref());
    let mut last = registers.map_or_else(|| last_reads(graph, order), |s| s.last_reads.clone());
    let mut slots = vec![None; graph.len()];
    // A destructive update starts a new lifetime on the same allocation.
    // This lets a chain consume a projection without losing its true owner.
    let mut owners = vec![None; graph.len()];
    for (pos, &n) in order.iter().enumerate() {
        if registers.is_some_and(|s| s.reuse.contains_key(&n)) {
            // Register-backed results must never become scratch owners.
            continue;
        }
        let op = graph.op(n);
        let layout = NativeValueLayout::from_type(op.ty())?;
        let bytes = layout.byte_count();
        if calls.contains_key(&n) {
            if bytes == 0 {
                continue;
            }
            if layout.as_scalar().is_some() {
                // A buffered scalar result is loaded into SSA before the next
                // call.
                last[n.index] = pos;
            }
        } else if graph.has_destination(n) || !op.needs_destination_buffer() {
            if !graph.has_destination(n) && layout.is_memory_backed() {
                owners[n.index] = view_owner(op, &owners);
            }
            continue;
        }
        if bytes != 0
            && let Some(source) = dying_source(op, pos, &last, |s| owners[s.index])
        {
            reuse.insert(n, source);
        } else {
            slots[n.index] = Some(BufferRequirements {
                byte_count: bytes,
                alignment: layout.alignment(),
            });
        }
        owners[n.index] = Some(n);
    }
    // Collapse each chain into its first allocation, which remains live
    // through the final use of the last update.
    for &n in order.iter().rev() {
        if let Some(source) = reuse.get(&n) {
            let owner = owners[source.index].expect("reused scratch has one owner");
            last[owner.index] = last[n.index];
        }
    }

    if let Some(schedule) = registers {
        reuse.extend(&schedule.reuse);
    }
    Ok(ReusePlan {
        reuse,
        slots,
        last_reads: last,
    })
}
