// SPDX-License-Identifier: Apache-2.0

//! Analyze storage lifetimes and decide which operations can overwrite an
//! operand. No physical offsets are assigned here.

use std::collections::HashMap;
use xlsynth_pir::ir::{Binop, Node, NodePayload, NodeRef, Type, Unop};

use crate::guarded_updates::GuardedUpdates;
use crate::{
    Body, BufferRequirements, CallScratchPlan, CompilerError, NativeValueLayout,
    aliased_storage_operands, needs_materialized_destination,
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

/// A scalar select, gate or identity materializes its operands immediately.
/// Other views can defer the load through subsequent users.
pub(super) fn borrowed_operands(node: &Node) -> Vec<NodeRef> {
    if matches!(node.ty, Type::Bits(0..=64))
        && matches!(
            node.payload,
            NodePayload::Sel { .. }
                | NodePayload::PrioritySel { .. }
                | NodePayload::Binop(Binop::Gate, _, _)
                | NodePayload::Unop(Unop::Identity, _)
        )
    {
        Vec::new()
    } else {
        aliased_storage_operands(&node.payload)
    }
}

/// Last position that might read each value's backing storage. A projection
/// can outlive the node producing the address, including when its result is
/// a deferred scalar load. Propagate end positions through views backwards
/// instead of enumerating all possible storage owners of every value.
pub(super) fn last_reads(
    body: Body<'_>,
    order: &[NodeRef],
    guards: &GuardedUpdates,
) -> Vec<LastRead> {
    let mut last = vec![LastRead::default(); body.nodes.len()];
    if let Some(ret) = body.return_node() {
        // Blocks store each result immediately. A function loads its return
        // value after all scheduled effects and computations.
        last[ret.index] = LastRead::at(order.len());
    }
    for (pos, &n) in order.iter().enumerate().rev() {
        let node = guards.node(&body, n);
        let payload = &node.payload;
        last[n.index] = last[n.index].max(LastRead::at(pos));
        let preloads = matches!(payload, NodePayload::Tuple(_) | NodePayload::Array(_));
        for arg in guards.operands(n, node) {
            let through_store = !preloads || !matches!(body.get_node_ty(arg), Type::Bits(0..=64));
            last[arg.index] = last[arg.index].max(LastRead { pos, through_store });
        }
        for arg in borrowed_operands(node) {
            last[arg.index] = last[arg.index].max(last[n.index]);
        }
    }
    last
}

/// Identify a candidate operand before checking ownership and liveness.
pub(super) fn update_source(node: &Node) -> Option<NodeRef> {
    match &node.payload {
        NodePayload::ArrayUpdate { array, indices, .. } if !indices.is_empty() => Some(*array),
        NodePayload::BitSliceUpdate { arg, .. } if matches!(node.ty, Type::Bits(65..)) => {
            Some(*arg)
        }
        _ => None,
    }
}

/// A projection can borrow a subarray of one scratch allocation. To allow
/// a write through a view, every alternative must have the same owner.
fn view_owner(payload: &NodePayload, owners: &[Option<NodeRef>]) -> Option<NodeRef> {
    match payload {
        // A disabled gate points at the shared zero buffer.
        NodePayload::Binop(Binop::Gate, _, _) => None,
        // Indices affect the address but never own the result's storage.
        NodePayload::ArrayIndex { array, .. } => owners[array.index],
        _ => {
            let mut inputs = aliased_storage_operands(payload).into_iter();
            let owner = owners[inputs.next()?.index]?;
            inputs
                .all(|arg| owners[arg.index] == Some(owner))
                .then_some(owner)
        }
    }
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
    body: Body<'_>,
    order: &[NodeRef],
    guards: &GuardedUpdates,
    calls: &HashMap<NodeRef, CallScratchPlan>,
) -> Result<ReusePlan, CompilerError> {
    let mut reuse = HashMap::new();
    let mut last = last_reads(body, order, guards);
    let mut slots = vec![None; body.nodes.len()];
    // A destructive update starts a new lifetime on the same allocation.
    // This lets a chain consume a projection without losing its true owner.
    let mut owners = vec![None; body.nodes.len()];
    for (pos, &n) in order.iter().enumerate() {
        let node = guards.node(&body, n);
        let layout = NativeValueLayout::from_type(&node.ty)?;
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
        } else if body.has_destination(n) || !needs_materialized_destination(node, &layout) {
            if !body.has_destination(n) && layout.is_memory_backed() {
                owners[n.index] = view_owner(&node.payload, &owners);
            }
            continue;
        }
        if bytes != 0
            && let Some(source) = update_source(node)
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
