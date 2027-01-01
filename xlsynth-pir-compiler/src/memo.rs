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
    BufferRequirements, CompilerError, PlannedFunction, PlannedFunctions, ScalarLayout, align_up,
    batch, emit_nonoverlapping_memory_copy, mask_value, pointer_at_offset, scratch_allocator,
};

// Bound storage per block and unrolling per map. Comparing inputs and
// copying a result can cost more than recomputing a small leaf. A batched
// call amortizes its guard over up to 64 elements.
const MAX_BYTES: usize = 1 << 20;
const MAX_GROUPS: usize = 16;
pub(super) const MIN_LEAF_NODES: usize = 256;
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
            (p.graph.body.name.clone(), (p.order.len(), bytes))
        })
        .collect();
    let cycle = planned.plans.get_mut(top).expect("compiled cycle function");
    let mut remaining = MAX_BYTES;
    let mut sites = 0;
    // Assign storage in evaluation order so the budget is deterministic.
    for &node in &cycle.order {
        let (callee, count) = match &cycle.graph.get_node(node).payload {
            NodePayload::Invoke { to_apply, .. } => (to_apply, 1),
            NodePayload::Map { to_apply, .. } if kernels.contains(to_apply) => {
                let Type::Array(ty) = cycle.graph.body.get_node_ty(node) else {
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
        // The validity bytes, keys and results form one packed memo record.
        // Charge any padding before this record to the same storage budget.
        let align = scratch_allocator::required_alignment(bytes, 1);
        let Ok(offset) = align_up(planned.scratch_byte_count, align) else {
            continue;
        };
        let Some(end) = offset.checked_add(bytes) else {
            continue;
        };
        let used = end - planned.scratch_byte_count;
        if used > remaining {
            continue;
        }
        // A direct scalar invoke needs no other per-call storage.
        let call = cycle.scratch_plan.call_sites.entry(node).or_default();
        call.memo_offset = Some(offset);
        planned.scratch_byte_count = end;
        planned.scratch_alignment = planned.scratch_alignment.max(align);
        remaining -= used;
        sites += 1;
    }
    cycle.abi.set_entry_scratch(BufferRequirements {
        byte_count: planned.scratch_byte_count,
        alignment: planned.scratch_alignment,
    });
    sites
}

/// Event roots include nested calls and loops. Restrict keys and results to
/// plain bits, so comparisons never read uninitialized aggregate padding.
fn pure_leaf(p: &PlannedFunction<'_>) -> bool {
    let Some(f) = p.graph.body.as_function() else {
        return false;
    };
    p.order.len() >= MIN_MAP_NODES
        && !f.params.is_empty()
        && f.ffi_proto().is_none()
        && p.event_sites.is_empty()
        && matches!(f.ret_ty, Type::Bits(1..))
        && f.param_nodes().all(|n| matches!(n.ty, Type::Bits(1..)))
        && p.order.iter().all(|&r| {
            let n = p.graph.get_node(r);
            matches!(n.ty, Type::Bits(_)) && !is_observable_effect_root(&n.payload)
        })
}

/// Scalar keys come directly from SSA. Buffers are compared byte for byte.
#[derive(Clone, Copy)]
pub(super) enum Input {
    Scalar(Value, ScalarLayout),
    Buffer(Value, usize),
}

/// A cached call either produces an SSA result or fills the caller's buffer.
#[derive(Clone, Copy)]
pub(super) enum Output {
    Scalar(ScalarLayout),
    Buffer(Value, usize),
}

impl Entry {
    /// Emit one lookup and advance to the next group. The entry layout is
    /// [valid | argument bytes in order | result bytes]. Equality includes
    /// every input bit, including the sign of zero and NaN payloads.
    pub(super) fn emit(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        scratch: Value,
        args: &[Input],
        output: Output,
        compute: impl FnOnce(&mut FunctionBuilder<'_>) -> Option<Value>,
    ) -> Result<Option<Value>, CompilerError> {
        let valid = pointer_at_offset(b, scratch, self.offset);
        self.offset += 1;
        let start = self.offset;
        // The entire entry starts zeroed, so even the first comparison is
        // safe. The valid bit distinguishes a cold entry from a zero key.
        let mut hit = b.ins().load(types::I8, MemFlags::new(), valid, 0);
        for &arg in args {
            let saved = pointer_at_offset(b, scratch, self.offset);
            let equal = match arg {
                Input::Scalar(value, layout) => {
                    self.offset += layout.byte_count;
                    let prev = b.ins().load(layout.clif_type(), MemFlags::new(), saved, 0);
                    b.ins().icmp(IntCC::Equal, value, prev)
                }
                Input::Buffer(pointer, bytes) => {
                    self.offset += bytes;
                    b.emit_small_memory_compare(
                        self.config,
                        IntCC::Equal,
                        pointer,
                        saved,
                        bytes as u64,
                        NonZeroU8::MIN,
                        NonZeroU8::MIN,
                        MemFlags::new(),
                    )
                }
            };
            hit = b.ins().band(hit, equal);
        }
        let result = pointer_at_offset(b, scratch, self.offset);
        let reuse = b.create_block();
        let miss = b.create_block();
        let done = b.create_block();
        if let Output::Scalar(layout) = output {
            b.append_block_param(done, layout.clif_type());
        }
        b.ins().brif(hit, reuse, &[], miss, &[]);
        b.switch_to_block(reuse);
        b.seal_block(reuse);
        match output {
            Output::Buffer(ptr, size) => {
                self.offset += size;
                emit_nonoverlapping_memory_copy(b, ptr, result, size)?;
                b.ins().jump(done, &[]);
            }
            Output::Scalar(layout) => {
                self.offset += layout.byte_count;
                let cached = b.ins().load(layout.clif_type(), MemFlags::new(), result, 0);
                b.ins().jump(done, &[cached.into()]);
            }
        }

        b.switch_to_block(miss);
        b.seal_block(miss);
        let computed = compute(b);
        let mut offset = start;
        for &arg in args {
            let saved = pointer_at_offset(b, scratch, offset);
            match arg {
                Input::Scalar(value, layout) => {
                    b.ins().store(MemFlags::new(), value, saved, 0);
                    offset += layout.byte_count;
                }
                Input::Buffer(pointer, bytes) => {
                    emit_nonoverlapping_memory_copy(b, saved, pointer, bytes)?;
                    offset += bytes;
                }
            }
        }
        let scalar = match output {
            Output::Buffer(ptr, size) => {
                emit_nonoverlapping_memory_copy(b, result, ptr, size)?;
                None
            }
            Output::Scalar(layout) => {
                let value =
                    mask_value(b, computed.expect("direct call returns one scalar"), layout);
                b.ins().store(MemFlags::new(), value, result, 0);
                Some(value)
            }
        };
        let one = b.ins().iconst(types::I8, 1);
        b.ins().store(MemFlags::new(), one, valid, 0);
        if let Some(value) = scalar {
            b.ins().jump(done, &[value.into()]);
        } else {
            b.ins().jump(done, &[]);
        }
        b.switch_to_block(done);
        b.seal_block(done);
        Ok(b.block_params(done).first().copied())
    }
}
