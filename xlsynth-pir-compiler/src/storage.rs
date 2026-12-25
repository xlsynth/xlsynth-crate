// SPDX-License-Identifier: Apache-2.0

//! Schedule reads before potential overwrites and allocate local scratch.
//! The schedule is a hint. Only liveness on the final order authorizes reuse.

#[cfg(test)]
mod tests;

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

use xlsynth_pir::ir::{NodePayload, NodeRef, Type};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use crate::{
    Body, CallScratchPlan, CompilerError, NativeValueLayout, PlannedFunction,
    aliased_storage_operands, needs_materialized_destination, reserve_scratch_region,
};

/// Last position that might read each value's backing storage. A projection
/// can outlive the node producing the address, including when its result is
/// a deferred scalar load. Propagate end positions through views backwards
/// instead of enumerating all possible storage owners of every value.
pub(super) fn last_reads(body: Body<'_>, order: &[NodeRef]) -> Vec<usize> {
    let mut last = vec![0; body.nodes.len()];
    if let Some(ret) = body.return_node() {
        // Blocks store each result immediately. A function loads its return
        // value after all scheduled effects and computations.
        last[ret.index] = order.len();
    }
    for (pos, &n) in order.iter().enumerate().rev() {
        let payload = &body.get_node(n).payload;
        last[n.index] = last[n.index].max(pos);
        for arg in operands(payload) {
            last[arg.index] = last[arg.index].max(pos);
        }
        for arg in aliased_storage_operands(payload) {
            last[arg.index] = last[arg.index].max(last[n.index]);
        }
    }
    last
}

/// Hard data and effect edges may never be broken. If competing array
/// updates make the preferred order impossible, release the least expensive
/// ready update. Its array gets a separate slot if any readers remain.
#[derive(Default)]
struct Dependencies {
    users: Vec<usize>,
    predecessors: usize,
    writers: Vec<usize>,
    readers: usize,
    copy_bytes: usize,
    released_bytes: usize,
}

/// Schedule nodes that release large buffers first, using the original
/// scalar-pressure or interpreter order as the deterministic tie breaker.
#[derive(Default)]
struct Ready {
    ordinary: BinaryHeap<(usize, Reverse<usize>)>,
    waiting: BinaryHeap<Reverse<(usize, usize)>>,
}

impl Ready {
    fn enqueue(&mut self, pos: usize, deps: &Dependencies) {
        if deps.predecessors != 0 {
            return;
        }
        if deps.readers == 0 {
            self.ordinary.push((deps.released_bytes, Reverse(pos)));
        } else {
            self.waiting.push(Reverse((deps.copy_bytes, pos)));
        }
    }

    fn pop(&mut self, dag: &[Dependencies]) -> Option<usize> {
        if let Some((_, Reverse(pos))) = self.ordinary.pop() {
            return Some(pos);
        }
        while let Some(Reverse((_, pos))) = self.waiting.pop() {
            // A node promoted to the ordinary queue left a stale entry.
            if dag[pos].readers != 0 {
                return Some(pos);
            }
        }
        None
    }
}

/// Add reader-before-update preferences in one scan over the use edges.
/// Choose at most one writer per array. A last read through a deferred view
/// is an estimate until all ordering decisions are complete.
pub(super) fn schedule(body: Body<'_>, order: &mut [NodeRef]) -> Result<(), CompilerError> {
    if !order
        .iter()
        .any(|&n| matches!(body.get_node(n).payload, NodePayload::ArrayUpdate { .. }))
    {
        return Ok(());
    }
    let last = last_reads(body, order);
    let mut writer = vec![None; body.nodes.len()];
    for (pos, &n) in order.iter().enumerate() {
        if let NodePayload::ArrayUpdate { array, indices, .. } = &body.get_node(n).payload
            && !indices.is_empty()
            && last[array.index] < order.len()
        {
            writer[array.index] = Some(pos);
        }
    }
    if !writer
        .iter()
        .enumerate()
        .any(|(i, &w)| w.is_some_and(|pos| pos < last[i]))
    {
        return Ok(());
    }

    let mut dag: Vec<_> = order.iter().map(|_| Dependencies::default()).collect();
    let mut positions = vec![0; body.nodes.len()];
    let mut effect = None;
    for (pos, &n) in order.iter().enumerate() {
        positions[n.index] = pos;
        let node = body.get_node(n);
        if matches!(node.ty, Type::Array(_)) {
            let bytes = NativeValueLayout::from_type(&node.ty)?.byte_count();
            if let Some(w) = writer[n.index] {
                dag[w].copy_bytes = bytes;
            }
            if last[n.index] < order.len()
                && !body.has_destination(n)
                && !matches!(
                    node.payload,
                    NodePayload::Param
                        | NodePayload::InputPort { .. }
                        | NodePayload::RegisterRead { .. }
                        | NodePayload::Literal(_)
                )
            {
                let freed = &mut dag[last[n.index]].released_bytes;
                *freed = freed.saturating_add(bytes);
            }
        }
        let views = aliased_storage_operands(&node.payload);
        for arg in operands(&node.payload) {
            dag[positions[arg.index]].users.push(pos);
            dag[pos].predecessors += 1;
            if let Some(w) = writer[arg.index]
                && w != pos
            {
                let reader = if !views.is_empty() {
                    last[n.index]
                } else {
                    pos
                };
                if reader < order.len() && reader != w {
                    dag[reader].writers.push(w);
                    dag[w].readers += 1;
                }
            }
        }
        if is_observable_effect_root(&node.payload)
            && let Some(prev) = effect.replace(pos)
        {
            dag[prev].users.push(pos);
            dag[pos].predecessors += 1;
        }
    }

    let mut ready = Ready::default();
    for (pos, deps) in dag.iter().enumerate() {
        ready.enqueue(pos, deps);
    }
    let original = order.to_vec();
    for n in order {
        let pos = ready
            .pop(&dag)
            .expect("the original order satisfies hard dependencies");
        *n = original[pos];
        // A forced writer no longer waits for outstanding readers.
        dag[pos].readers = 0;
        for user in std::mem::take(&mut dag[pos].users) {
            dag[user].predecessors -= 1;
            if dag[user].predecessors == 0 {
                ready.enqueue(user, &dag[user]);
            }
        }
        for writer in std::mem::take(&mut dag[pos].writers) {
            if dag[writer].readers != 0 {
                dag[writer].readers -= 1;
                if dag[writer].readers == 0 {
                    ready.enqueue(writer, &dag[writer]);
                }
            }
        }
    }
    Ok(())
}

/// Non-overlapping intervals can reuse a slot. Active slots expire in
/// last-use order. Free slots are grouped by alignment and sorted by size
/// then offset so best-fit lookup never scans the entire live set.
#[derive(Default)]
struct Slots {
    active: BinaryHeap<Reverse<(usize, usize, usize)>>,
    free: BTreeMap<u32, BTreeSet<(usize, usize)>>,
}

impl Slots {
    /// Retire dead slots, then take the smallest suitable one, if any.
    fn take(&mut self, pos: usize, size: usize, align: usize) -> Option<(usize, usize)> {
        while let Some(&Reverse((end, capacity, offset))) = self.active.peek() {
            if end >= pos {
                break;
            }
            self.active.pop();
            self.free
                .entry(offset.trailing_zeros())
                .or_default()
                .insert((capacity, offset));
        }
        let best = self
            .free
            .range(align.trailing_zeros()..)
            .filter_map(|(_, slots)| slots.range((size, 0)..).next().copied())
            .min()?;
        self.free
            .get_mut(&best.1.trailing_zeros())
            .expect("free slot")
            .remove(&best);
        Some(best)
    }
}

/// Scratch addresses of local values and updates that consume their input.
#[derive(Default)]
pub(super) struct Assignment {
    pub offsets: HashMap<NodeRef, usize>,
    /// A destructive update or call gets the address of this operand.
    pub reuse: HashMap<NodeRef, NodeRef>,
}

/// Find an operand the operation can overwrite, subject to ownership and
/// last-read checks below. An update reads the row and indices before the
/// store. A call may perform many stores, so its other arguments must be
/// loaded first or reside in distinct, independently owned slots.
fn reusable_operand(
    payload: &NodePayload,
    callees: &HashMap<String, PlannedFunction<'_>>,
    slots: &[Option<(usize, usize)>],
) -> Option<NodeRef> {
    match payload {
        NodePayload::ArrayUpdate { array, indices, .. } if !indices.is_empty() => Some(*array),
        NodePayload::Invoke { to_apply, operands } => {
            let callee = &callees[to_apply];
            let input = callee.writes.reusable_input?;
            let abi = &callee.abi;
            let donor = *operands.get(input)?;
            // A retained block returns a tuple. Only its single whole-array
            // field can have the same address and extent as the input.
            let result = match &abi.result_layout {
                NativeValueLayout::Tuple { fields, .. }
                    if fields.len() == 1 && fields[0].offset == 0 =>
                {
                    fields[0].layout.as_ref()
                }
                layout => layout,
            };
            if !matches!(result, NativeValueLayout::Array { .. })
                || *result != abi.param_layouts[input]
                || operands.len() != abi.param_layouts.len()
            {
                return None;
            }
            for (i, &arg) in operands.iter().enumerate() {
                if i != input
                    && (arg == donor
                        || (abi.param_layouts[i].as_scalar().is_none()
                            && slots[arg.index].is_none()))
                {
                    // A repeated input or a view could read bytes after a
                    // store in the callee. Retain the ordinary result slot.
                    return None;
                }
            }
            Some(donor)
        }
        _ => None,
    }
}

/// Assign temporary storage for call results and local intermediates.
/// Caller inputs, constants, data views, shared gate zeros and block
/// destinations never enter the set of writable scratch owners.
pub(super) fn assign(
    body: Body<'_>,
    writes: &crate::in_place::Writes,
    order: &[NodeRef],
    callees: &HashMap<String, PlannedFunction<'_>>,
    calls: &mut HashMap<NodeRef, CallScratchPlan>,
    byte_count: &mut usize,
    alignment: &mut usize,
) -> Result<Assignment, CompilerError> {
    let mut result = Assignment::default();
    let mut last = last_reads(body, order);
    let mut slots = vec![None; body.nodes.len()];
    for (pos, &n) in order.iter().enumerate() {
        let node = body.get_node(n);
        let layout = NativeValueLayout::from_type(&node.ty)?;
        let bytes = layout.byte_count();
        if writes.nodes.contains(&n) {
            continue;
        }
        if calls.contains_key(&n) {
            if bytes == 0 {
                continue;
            }
            if layout.as_scalar().is_some() {
                // A buffered scalar result is loaded into SSA before the next
                // call.
                last[n.index] = pos;
            }
        } else if body.has_destination(n) || !needs_materialized_destination(node, &layout) {
            continue;
        }
        if bytes != 0
            && let Some(source) = reusable_operand(&node.payload, callees, &slots)
            && slots[source.index] == Some((bytes, layout.alignment()))
            && last[source.index] == pos
        {
            result.reuse.insert(n, source);
        }
        slots[n.index] = Some((bytes, layout.alignment()));
    }
    // Collapse each chain into its first allocation, which remains live
    // through the final use of the last update.
    for &n in order.iter().rev() {
        if let Some(source) = result.reuse.get(&n) {
            last[source.index] = last[n.index];
        }
    }

    let mut pool = Slots::default();
    for (pos, &n) in order.iter().enumerate() {
        let Some((size, align)) = slots[n.index] else {
            continue;
        };
        if result.reuse.contains_key(&n) {
            continue;
        }
        let (capacity, offset) = if let Some(slot) = pool.take(pos, size, align) {
            *alignment = (*alignment).max(align);
            slot
        } else {
            (
                size,
                reserve_scratch_region(
                    byte_count,
                    alignment,
                    size,
                    align,
                    "temporary storage overflow",
                )?,
            )
        };
        debug_assert!(offset.is_multiple_of(align) && size <= capacity);
        pool.active.push(Reverse((last[n.index], capacity, offset)));
        if let Some(call) = calls.get_mut(&n) {
            call.output_offset = Some(offset);
        } else {
            result.offsets.insert(n, offset);
        }
    }
    Ok(result)
}
