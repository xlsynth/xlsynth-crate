// SPDX-License-Identifier: Apache-2.0

//! Native arguments for internal invokes of PIR functions and retained blocks.
//! Entry points and calls that can report events use the checked pointer ABI.

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use cranelift_codegen::ir::{AbiParam, Block, FuncRef, InstBuilder, Signature, Type, Value};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodePayload, NodeRef};

use super::{
    Body, CallScratchPlan, CompilerError, ComputedValue, NativeValueLayout, PlannedFunction,
    ScalarLayout, address_value_for, mask_value, memo, pointer_at_offset, scalar_value_for,
    zero_sized_computed_value,
};

/// A private call takes one native argument per input or packed state
/// slice, followed by the required result, scratch and next-state pointers.
pub(super) struct InternalCallAbi {
    /// None means that the caller supplies a result buffer. An empty vector
    /// means a state-only block with no return values.
    pub returns: Option<Vec<ScalarLayout>>,
    pub scratch: bool,
}

impl InternalCallAbi {
    /// Plan in callee-first order. Only unchecked calls can occur in a body
    /// with no status return. Scratch, when needed by a descendant, is still
    /// relative to the root's allocation.
    pub fn plan(
        plan: &PlannedFunction<'_>,
        callees: &HashMap<String, PlannedFunction<'_>>,
    ) -> Option<Self> {
        if let Body::Function(f) = plan.function
            && f.ffi_proto().is_some()
        {
            return None;
        }
        // Bound native stack arguments and stay well below Cranelift's
        // signature limits for designs with exceptionally many ports.
        if !plan.event_sites.is_empty() || plan.param_layouts.len() > 64 {
            return None;
        }
        let mut scratch = plan.scratch_plan.byte_count != 0;
        for &node in &plan.order {
            match &plan.function.get_node(node).payload {
                NodePayload::Invoke { to_apply, .. } => {
                    scratch |= callees[to_apply].internal_abi.as_ref()?.scratch;
                }
                // These use ordinary function calls with a checked status.
                NodePayload::Map { .. } | NodePayload::CountedFor { .. } => return None,
                _ => {} // Local operations are covered by this body's scratch and event plans.
            }
        }

        // Only block results have a tuple that the builder guarantees is
        // consumed solely through projections. Ordinary tuples stay in memory.
        let returns = match (&plan.function, &plan.result_layout) {
            (Body::Function(_), NativeValueLayout::Scalar(s)) if s.bit_count != 0 => Some(vec![*s]),
            (Body::Block(_), NativeValueLayout::Tuple { fields, .. }) if fields.len() <= 2 => {
                fields
                    .iter()
                    .map(|f| f.layout.as_scalar().filter(|s| s.bit_count != 0))
                    .collect()
            }
            _ => None,
        };
        Some(Self { returns, scratch })
    }

    /// Use the platform's native scalar carriers, including for narrow bits.
    pub fn signature(
        &self,
        plan: &PlannedFunction<'_>,
        mut sig: Signature,
        pointer: Type,
    ) -> Signature {
        for layout in &plan.param_layouts {
            let ty = layout.as_scalar().map_or(pointer, ScalarLayout::clif_type);
            sig.params.push(AbiParam::new(ty));
        }
        if let Some(returns) = &self.returns {
            sig.returns
                .extend(returns.iter().map(|s| AbiParam::new(s.clif_type())));
        } else {
            sig.params.push(AbiParam::new(pointer));
        }
        if self.scratch {
            sig.params.push(AbiParam::new(pointer));
        }
        if plan.function.has_state() {
            sig.params.push(AbiParam::new(pointer));
        }
        sig
    }

    /// Forward addresses for memory-backed inputs and pass computed scalars
    /// without allocating temporary storage or an argument pointer table.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target: FuncRef,
        callee: &PlannedFunction<'_>,
        operands: &[NodeRef],
        values: &mut [Option<ComputedValue>],
        site: Option<&CallScratchPlan>,
        scratch: Value,
        next_state: Option<Value>,
        config: TargetFrontendConfig,
    ) -> Result<ComputedValue, CompilerError> {
        let layouts = &callee.param_layouts;
        if operands.len() != layouts.len() {
            return Err(CompilerError::InvalidFunction(
                "internal call argument count mismatch".into(),
            ));
        }
        let mut args = Vec::with_capacity(operands.len() + 3);
        for (&operand, layout) in operands.iter().zip(layouts) {
            let value = if let Some(scalar) = layout.as_scalar() {
                if scalar.bit_count == 0 {
                    builder.ins().iconst(scalar.clif_type(), 0)
                } else {
                    scalar_value_for(builder, values, operand)?
                }
            } else if layout.byte_count() == 0 {
                // The callee never dereferences a zero-sized input.
                let ty = builder.func.dfg.value_type(scratch);
                builder.ins().iconst(ty, 0)
            } else {
                address_value_for(values, operand)?
            };
            args.push(value);
        }
        let output = if self.returns.is_none() {
            let pointer = match site.and_then(|s| s.output_offset) {
                Some(offset) => pointer_at_offset(builder, scratch, offset),
                None if callee.result_layout.byte_count() == 0 => {
                    let ty = builder.func.dfg.value_type(scratch);
                    builder.ins().iconst(ty, 0)
                }
                None => {
                    return Err(CompilerError::InvalidFunction(
                        "missing internal call result storage".into(),
                    ));
                }
            };
            args.push(pointer);
            Some(pointer)
        } else {
            None
        };
        if self.scratch {
            args.push(scratch);
        }
        args.extend(next_state);
        // The top-level block may cache a pure function call. Compare its
        // declared inputs only, excluding the trailing hidden pointers.
        if let Some(offset) = site.and_then(|s| s.memo_offset) {
            let key = args
                .iter()
                .zip(layouts)
                .map(|(&value, layout)| match layout.as_scalar() {
                    Some(scalar) => memo::Input::Scalar(value, scalar),
                    None => memo::Input::Buffer(value, layout.byte_count()),
                })
                .collect::<Vec<_>>();
            let result = match output {
                Some(ptr) => memo::Output::Buffer(ptr, callee.result_layout.byte_count()),
                None => memo::Output::Scalar(
                    callee
                        .result_layout
                        .as_scalar()
                        .expect("memoized scalar function"),
                ),
            };
            let scalar =
                memo::Entry { offset, config }.emit(builder, scratch, &key, result, |b| {
                    let call = b.ins().call(target, &args);
                    b.inst_results(call).first().copied()
                })?;
            return Ok(match scalar {
                Some(value) => ComputedValue::Scalar(value),
                None => ComputedValue::Address(output.expect("buffered memo result")),
            });
        }
        let call = builder.ins().call(target, &args);
        Ok(match (output, callee.function) {
            (Some(_), _) if callee.result_layout.byte_count() == 0 => {
                zero_sized_computed_value(&callee.result_layout)
            }
            (Some(pointer), _) => ComputedValue::Address(pointer),
            (None, Body::Block(_)) => ComputedValue::BlockResults(call),
            (None, Body::Function(_)) => {
                let value = builder.inst_results(call)[0];
                let scalar = callee
                    .result_layout
                    .as_scalar()
                    .expect("direct scalar function");
                ComputedValue::Scalar(mask_value(builder, value, scalar))
            }
        })
    }
}

/// Hidden buffer arguments used by the shared function and block lowering.
pub(super) struct EntryBuffers {
    pub output_pointer: Value,
    pub scratch_pointer: Value,
    pub execution_context: Value,
    pub next_state: Option<Value>,
}

impl EntryBuffers {
    /// Bind the hidden parameters in the same order as the selected signature.
    pub fn bind(
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        plan: &PlannedFunction<'_>,
        pointer_type: Type,
    ) -> Self {
        let Some(abi) = &plan.internal_abi else {
            let args = builder.block_params(entry);
            return Self {
                output_pointer: args[1],
                scratch_pointer: args[2],
                execution_context: args[3],
                next_state: plan.function.has_state().then(|| args[4]),
            };
        };
        // Omitted buffers are never dereferenced by this body or its callees.
        let unused = builder.ins().iconst(pointer_type, 0);
        let mut hidden = builder.block_params(entry)[plan.param_layouts.len()..]
            .iter()
            .copied();
        Self {
            output_pointer: if abi.returns.is_some() {
                unused
            } else {
                hidden.next().expect("result buffer")
            },
            scratch_pointer: if abi.scratch {
                hidden.next().expect("scratch buffer")
            } else {
                unused
            },
            execution_context: unused,
            next_state: hidden.next(),
        }
    }
}
