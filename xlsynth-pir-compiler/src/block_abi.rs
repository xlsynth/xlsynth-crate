// SPDX-License-Identifier: Apache-2.0

//! Private calls between retained blocks. Exported entrypoints and ordinary
//! PIR functions keep the pointer-table ABI and checked status return.

use std::collections::HashMap;

use cranelift_codegen::ir::{AbiParam, Block, FuncRef, InstBuilder, Signature, Type, Value};
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodePayload, NodeRef};

use super::{
    Body, CompilerError, ComputedValue, NativeValueLayout, PlannedFunction, ScalarLayout,
    address_value_for, pointer_at_offset, scalar_value_for,
};

/// A retained block takes one native argument per port or packed state
/// slice, followed by the required result, scratch and next-state pointers.
pub(super) struct BlockAbi {
    /// None means that the caller supplies a result buffer. An empty vector
    /// means a state-only block with no return values.
    pub returns: Option<Vec<ScalarLayout>>,
    pub scratch: bool,
}

impl BlockAbi {
    /// Plan in callee-first order. Only unchecked calls can occur in a body
    /// with no status return. Scratch, when needed by a descendant, is still
    /// relative to the root's allocation.
    pub fn plan(
        plan: &PlannedFunction<'_>,
        callees: &HashMap<String, PlannedFunction<'_>>,
    ) -> Option<Self> {
        let Body::Block(block) = plan.function else {
            return None;
        };
        // Bound native stack arguments and stay well below Cranelift's
        // signature limits for designs with exceptionally many ports.
        if !plan.event_sites.is_empty() || plan.param_layouts.len() > 64 {
            return None;
        }
        let mut scratch = plan.scratch_plan.byte_count != 0;
        for &node in &plan.order {
            match &block.graph.get_node(node).payload {
                NodePayload::Invoke { to_apply, .. } => {
                    scratch |= callees[to_apply].block_abi.as_ref()?.scratch;
                }
                // These use ordinary function calls with a checked status.
                NodePayload::Map { .. } | NodePayload::CountedFor { .. } => return None,
                _ => {} // Local operations are covered by this body's scratch and event plans.
            }
        }

        // Two integer returns fit both x86-64 and AArch64. The result order
        // includes any controls the root needs to detect conflicting writes.
        let NativeValueLayout::Tuple { fields, .. } = &plan.result_layout else {
            return None;
        };
        let returns = if fields.len() <= 2 {
            fields
                .iter()
                .map(|f| f.layout.as_scalar().filter(|s| s.bit_count != 0))
                .collect()
        } else {
            None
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
        output_offset: Option<usize>,
        scratch: Value,
        next_state: Option<Value>,
    ) -> Result<ComputedValue, CompilerError> {
        let layouts = &callee.param_layouts;
        if operands.len() != layouts.len() {
            return Err(CompilerError::InvalidFunction(
                "block call argument count mismatch".into(),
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
            let pointer = match output_offset {
                Some(offset) => pointer_at_offset(builder, scratch, offset),
                None if callee.result_layout.byte_count() == 0 => {
                    let ty = builder.func.dfg.value_type(scratch);
                    builder.ins().iconst(ty, 0)
                }
                None => {
                    return Err(CompilerError::InvalidFunction(
                        "missing retained block result storage".into(),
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
        let call = builder.ins().call(target, &args);
        Ok(match output {
            Some(pointer) => ComputedValue::Address(pointer),
            None => ComputedValue::BlockResults(call),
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
        let Some(abi) = &plan.block_abi else {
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
