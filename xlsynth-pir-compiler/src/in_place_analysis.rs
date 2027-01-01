// SPDX-License-Identifier: Apache-2.0

//! Analyze storage lifetimes and decide which operations can overwrite an
//! operand. No physical offsets are assigned here.

use std::collections::HashMap;
use xlsynth_pir::ir::NodeRef;

use crate::fused_graph::{FusedGraph, FusedOp};
use crate::{BufferRequirements, CallScratchPlan, CompilerError, NativeValueLayout};

/// Constructors preload scalar views before their first store. A slot
/// whose final use is such a preload may also serve as that constructor's
/// destination, but cannot be overwritten by the preceding operation.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct LastRead {
    pub pos: usize,
    through_store: bool,
}

impl LastRead {
    pub fn at(pos: usize) -> Self {
        Self {
            pos,
            through_store: true,
        }
    }
}

/// Last position that might read each value's backing storage. A projection
/// can outlive the node producing the address, including when its result is
/// a deferred scalar load. Propagate end positions through views backwards
/// instead of enumerating all possible storage owners of every value.
pub(super) fn last_reads(graph: &FusedGraph<'_>, order: &[NodeRef]) -> Vec<LastRead> {
    let mut last = vec![LastRead::default(); graph.len()];
    if let Some(ret) = graph.return_node() {
        // Blocks store each result immediately. A function loads its return
        // value after all scheduled effects and computations.
        last[ret.index] = LastRead::at(order.len());
    }
    for (pos, &n) in order.iter().enumerate().rev() {
        let op = graph.op(n);
        last[n.index] = last[n.index].max(LastRead::at(pos));
        for arg in op.operands() {
            let through_store = !op.reads_operand_before_writing_destination(arg);
            last[arg.index] = last[arg.index].max(LastRead { pos, through_store });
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
    pub last_reads: Vec<LastRead>,
}

/// Recompute liveness on the final order. Only scratch allocations may be
/// overwritten, and only after the last read of the old value through any view.
pub(super) fn analyze(
    graph: &FusedGraph<'_>,
    order: &[NodeRef],
    calls: &HashMap<NodeRef, CallScratchPlan>,
) -> Result<ReusePlan, CompilerError> {
    let mut reuse = HashMap::new();
    let mut last = last_reads(graph, order);
    let mut slots = vec![None; graph.len()];
    // A destructive update starts a new lifetime on the same allocation.
    // This lets a chain consume a projection without losing its true owner.
    let mut owners = vec![None; graph.len()];
    for (pos, &n) in order.iter().enumerate() {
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
                last[n.index] = LastRead::at(pos);
            }
        } else if graph.has_destination(n) || !op.needs_destination_buffer() {
            if !graph.has_destination(n) && layout.is_memory_backed() {
                owners[n.index] = view_owner(op, &owners);
            }
            continue;
        }
        if bytes != 0
            && let Some(source) = op.in_place_update_operand()
            && let Some(owner) = owners[source.index]
            && last[owner.index].pos == pos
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

    Ok(ReusePlan {
        reuse,
        slots,
        last_reads: last,
    })
}
