// SPDX-License-Identifier: Apache-2.0

//! Reuse the previous result at an expensive, pure call site in a clocked
//! block. A hit skips just the call. The surrounding clock still executes.

use std::collections::HashMap;
use std::num::NonZeroU8;

use cranelift_codegen::ir::{InstBuilder, MemFlags, Value, condcodes::IntCC, types};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodePayload, Type};
use xlsynth_pir::ir_utils::is_observable_effect_root;

use crate::{
    CompilerError, PlannedFunction, PlannedFunctions, batch, emit_nonoverlapping_memory_copy,
    pointer_at_offset,
};

// Bound storage per block and unrolling per map. Comparing inputs and
// copying a result can cost more than recomputing a small leaf. A batched
// call amortizes its guard over up to 64 elements.
const MAX_BYTES: usize = 1 << 20;
const MAX_GROUPS: usize = 16;
const MIN_LEAF_NODES: usize = 256;
const MIN_MAP_NODES: usize = 128;

/// Offset into the zero-initialized storage owned by one block instance.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub offset: usize,
    pub config: TargetFrontendConfig,
}

/// Append entries after temporary storage for *all* reachable functions.
/// Nothing else can reuse these bytes, even between two ticks or settles.
pub(super) fn plan(
    planned: &mut PlannedFunctions<'_>,
    top: &str,
    kernels: &batch::Kernels,
) -> usize {
    // Analyze each body once, even if hundreds of lanes invoke it.
    let leaves: HashMap<_, _> = planned
        .plans
        .values()
        .filter(|p| pure_leaf(p))
        .map(|p| {
            let bytes = p
                .param_layouts
                .iter()
                .fold(p.result_layout.byte_count(), |sum, layout| {
                    sum.saturating_add(layout.byte_count())
                });
            (p.function.name.clone(), (p.order.len(), bytes))
        })
        .collect();
    let cycle = planned.plans.get_mut(top).expect("compiled cycle function");
    let mut remaining = MAX_BYTES;
    let mut sites = 0;
    // Assign storage in evaluation order so the budget is deterministic.
    for &node in &cycle.order {
        let (callee, count) = match &cycle.function.get_node(node).payload {
            NodePayload::Invoke { to_apply, .. } => (to_apply, 1),
            NodePayload::Map { to_apply, .. } if kernels.contains(to_apply) => {
                let Type::Array(ty) = cycle.function.get_node_ty(node) else {
                    continue;
                };
                if !(batch::LANES..=MAX_GROUPS * batch::LANES).contains(&ty.element_count) {
                    continue;
                }
                (to_apply, ty.element_count)
            }
            _ => continue,
        };
        let Some(&(nodes, element_bytes)) = leaves.get(callee.as_str()) else {
            continue;
        };
        if count == 1 && nodes < MIN_LEAF_NODES {
            continue;
        }
        // A scalar call and each group of lanes have one validity byte.
        let bytes = element_bytes
            .saturating_mul(count)
            .saturating_add(count.div_ceil(batch::LANES));
        if bytes > remaining {
            continue;
        }
        let offset = planned.scratch_byte_count;
        let Some(end) = offset.checked_add(bytes) else {
            continue;
        };
        let call = cycle
            .scratch_plan
            .call_sites
            .get_mut(&node)
            .expect("planned call site");
        call.memo_offset = Some(offset);
        planned.scratch_byte_count = end;
        remaining -= bytes;
        sites += 1;
    }
    sites
}

/// Event roots include nested calls and loops. Restrict keys and results to
/// plain bits, so comparisons never read uninitialized aggregate padding.
fn pure_leaf(p: &PlannedFunction<'_>) -> bool {
    let Some(f) = p.function.as_function() else {
        return false;
    };
    p.order.len() >= MIN_MAP_NODES
        && !f.params.is_empty()
        && f.ffi_proto().is_none()
        && p.event_sites.is_empty()
        && matches!(f.ret_ty, Type::Bits(1..))
        && f.param_nodes().all(|n| matches!(n.ty, Type::Bits(1..)))
        && p.order.iter().all(|&r| {
            let n = f.get_node(r);
            matches!(n.ty, Type::Bits(_)) && !is_observable_effect_root(&n.payload)
        })
}

impl Entry {
    /// Emit one lookup and advance to the next group. The entry layout is
    /// [valid | argument bytes in order | result bytes]. Equality includes
    /// every input bit, including the sign of zero and NaN payloads.
    pub(super) fn emit(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        scratch: Value,
        args: &[(Value, usize)],
        output: Value,
        size: usize,
        compute: impl FnOnce(&mut FunctionBuilder<'_>),
    ) -> Result<(), CompilerError> {
        let valid = pointer_at_offset(b, scratch, self.offset);
        self.offset += 1;
        let start = self.offset;
        // The entire entry starts zeroed, so even the first comparison is
        // safe. The valid bit distinguishes a cold entry from a zero key.
        let mut hit = b.ins().load(types::I8, MemFlags::new(), valid, 0);
        for &(value, bytes) in args {
            let saved = pointer_at_offset(b, scratch, self.offset);
            let equal = b.emit_small_memory_compare(
                self.config,
                IntCC::Equal,
                value,
                saved,
                bytes as u64,
                NonZeroU8::MIN,
                NonZeroU8::MIN,
                MemFlags::new(),
            );
            hit = b.ins().band(hit, equal);
            self.offset += bytes;
        }
        let result = pointer_at_offset(b, scratch, self.offset);
        self.offset += size;
        let reuse = b.create_block();
        let miss = b.create_block();
        let done = b.create_block();
        b.ins().brif(hit, reuse, &[], miss, &[]);
        b.switch_to_block(reuse);
        b.seal_block(reuse);
        emit_nonoverlapping_memory_copy(b, output, result, size)?;
        b.ins().jump(done, &[]);

        b.switch_to_block(miss);
        b.seal_block(miss);
        // A failed call returns from the cycle function before publishing
        // anything. The previous entry therefore remains consistent.
        compute(b);
        let mut offset = start;
        for &(value, bytes) in args {
            let saved = pointer_at_offset(b, scratch, offset);
            emit_nonoverlapping_memory_copy(b, saved, value, bytes)?;
            offset += bytes;
        }
        emit_nonoverlapping_memory_copy(b, result, output, size)?;
        let one = b.ins().iconst(types::I8, 1);
        b.ins().store(MemFlags::new(), one, valid, 0);
        b.ins().jump(done, &[]);
        b.switch_to_block(done);
        b.seal_block(done);
        Ok(())
    }
}
