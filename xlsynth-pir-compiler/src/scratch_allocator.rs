// SPDX-License-Identifier: Apache-2.0

//! Assign scratch offsets to temporary values and call results. Independent
//! values with disjoint lifetimes can share the same physical slot.

#[cfg(test)]
mod tests;

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use xlsynth_pir::ir::NodeRef;

use crate::in_place_analysis::{LastRead, ReusePlan};
use crate::{CallScratchPlan, CompilerError, ScratchBuffer, reserve_scratch_region};

/// Align each independent scratch buffer to the next power of two up to
/// the width of an inline vector copy. Always honor the native alignment.
pub(super) fn required_alignment(size: usize, native: usize) -> usize {
    size.clamp(1, ScratchBuffer::ALIGNMENT)
        .next_power_of_two()
        .max(native)
}

/// Non-overlapping intervals can reuse a slot. Active slots expire in
/// last-use order. Free slots are grouped by alignment and sorted by size
/// then offset so best-fit lookup never scans the entire live set.
#[derive(Default)]
struct Slots {
    active: BinaryHeap<Reverse<(LastRead, usize, usize)>>,
    free: BTreeMap<u32, BTreeSet<(usize, usize)>>,
}

impl Slots {
    /// Retire dead slots, then take the smallest suitable one, if any.
    fn take(&mut self, pos: usize, size: usize, align: usize) -> Option<(usize, usize)> {
        while let Some(&Reverse((end, capacity, offset))) = self.active.peek() {
            if end >= LastRead::at(pos) {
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
pub(super) struct Assignment {
    pub offsets: HashMap<NodeRef, usize>,
    /// An in-place update uses this operand's address, including any projection
    /// offset.
    pub reuse: HashMap<NodeRef, NodeRef>,
}

/// Choose a reusable slot or grow scratch storage for each new allocation.
pub(super) fn assign(
    order: &[NodeRef],
    plan: ReusePlan,
    calls: &mut HashMap<NodeRef, CallScratchPlan>,
    byte_count: &mut usize,
    alignment: &mut usize,
) -> Result<Assignment, CompilerError> {
    let mut offsets = HashMap::new();
    let mut pool = Slots::default();
    for (pos, &n) in order.iter().enumerate() {
        let Some(requirements) = plan.slots[n.index] else {
            continue;
        };
        let size = requirements.byte_count;
        let align = required_alignment(size, requirements.alignment);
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
        pool.active
            .push(Reverse((plan.last_reads[n.index], capacity, offset)));
        if let Some(call) = calls.get_mut(&n) {
            call.output_offset = Some(offset);
        } else {
            offsets.insert(n, offset);
        }
    }
    Ok(Assignment {
        offsets,
        reuse: plan.reuse,
    })
}
