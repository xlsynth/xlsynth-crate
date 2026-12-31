// SPDX-License-Identifier: Apache-2.0

//! Analyze storage lifetimes and decide which operations can overwrite an
//! operand. No physical offsets are assigned here.

use std::collections::HashMap;
use xlsynth_pir::ir::NodeRef;

use crate::fused_graph::{FusedGraph, FusedOp};
use crate::{
    BufferRequirements, CallScratchPlan, CompilerError, InPlaceCall, NativeValueLayout,
    PlannedFunction,
};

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

/// A direct call can also consume an operand when its ABI permits it.
pub(super) fn in_place_candidate(
    op: FusedOp<'_>,
    callees: &HashMap<String, PlannedFunction<'_>>,
) -> Option<NodeRef> {
    if let Some((to_apply, operands)) = op.invoke() {
        let input = callees[to_apply].abi.in_place_input()?;
        return Some(operands[input]);
    }
    op.in_place_update_operand()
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

/// A direct callee can issue many stores. Its other addresses must remain
/// disjoint from the donated scratch throughout the call. Independent owners
/// and externally supplied buffers satisfy this. Unknown views require a copy.
fn reusable_operand(
    graph: &FusedGraph<'_>,
    op: FusedOp<'_>,
    callees: &HashMap<String, PlannedFunction<'_>>,
    owners: &[Option<NodeRef>],
) -> Option<NodeRef> {
    let source = in_place_candidate(op, callees)?;
    if let Some((to_apply, operands)) = op.invoke() {
        let callee = &callees[to_apply];
        let input = callee.abi.in_place_input()?;
        let owner = owners[source.index]?;
        for (index, &arg) in operands.iter().enumerate() {
            if index == input || callee.abi.layouts().params[index].as_scalar().is_some() {
                // Direct arguments capture scalar views before the call.
                continue;
            }
            match owners[arg.index] {
                Some(other) if other != owner => continue,
                None if graph.op(arg).is_input_or_literal() => continue,
                _ => return None,
            }
        }
    }
    Some(source)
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
    callees: &HashMap<String, PlannedFunction<'_>>,
    update: Option<&InPlaceCall>,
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
        if update.is_some_and(|u| u.writes.contains_key(&n)) {
            // The parameter already supplies this storage. Its backing
            // buffer can never enter the local scratch pool.
            continue;
        }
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
            && let Some(source) = reusable_operand(graph, op, callees, &owners)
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

    if let Some(update) = update {
        reuse.extend(&update.writes);
    }
    Ok(ReusePlan {
        reuse,
        slots,
        last_reads: last,
    })
}
