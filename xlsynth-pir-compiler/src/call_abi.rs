// SPDX-License-Identifier: Apache-2.0

//! Calling conventions for checked entries and calls inside a compilation.
//! Select a physical signature once, then use it at both ends of every call.

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, InstBuilder, MemFlags, Signature, Type, Value, types,
};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodePayload, NodeRef};

use super::{
    Body, CallScratchPlan, CompilerError, ComputedValue, NativeValueLayout, PlannedFunction,
    ScalarLayout, address_value_for, block, load_value_from_storage, mask_value, memo,
    pointer_at_offset, scalar_value_for, zero_sized_computed_value,
};

/// Physical arguments in native signature order. Indices refer to the input
/// layouts after packing registers. A table contains one pointer per layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AbiArgument {
    Inputs,
    Scalar(usize),
    Pointer(usize),
    Output,
    Scratch,
    Context,
    NextState,
    EventBase,
}

/// Layouts and locations of every argument and result of one compiled body.
/// A checked call uses a pointer table, writes the result and returns status.
/// A direct call may return up to two scalars or write a buffered result.
pub(super) struct CallAbi<'a> {
    pub param_layouts: Vec<NativeValueLayout>,
    pub result_layout: NativeValueLayout,
    pub arguments: Vec<AbiArgument>,
    /// None means the caller supplies a result buffer. An empty vector
    /// means a state-only block with no data results.
    pub returns: Option<Vec<ScalarLayout>>,
    /// The block layout assigns each PIR port and register to a possibly
    /// shared input buffer and every output or next-state store to a field.
    block: Option<&'a block::LoweredBlock>,
}

/// Resources needed by a direct call, including all its transitive callees.
struct Requirements {
    scratch: bool,
    context: bool,
}

impl Requirements {
    /// A direct call cannot propagate an error status from a checked call.
    fn for_direct_call(
        body: Body<'_>,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
        mut scratch: bool,
        mut context: bool,
    ) -> Option<Self> {
        if let Body::Function(f) = body
            && f.ffi_proto().is_some()
        {
            return None;
        }
        for &node in order {
            match &body.get_node(node).payload {
                NodePayload::Invoke { to_apply, .. } => {
                    let callee = &callees[to_apply].abi;
                    if callee.is_checked() {
                        return None;
                    }
                    scratch |= callee.arguments.contains(&AbiArgument::Scratch);
                    context |= callee.arguments.contains(&AbiArgument::Context);
                }
                NodePayload::Map { .. } | NodePayload::CountedFor { .. } => return None,
                _ => {} // Local operations use this body's scratch and event plans.
            }
        }
        Some(Self { scratch, context })
    }
}

impl<'a> CallAbi<'a> {
    /// Plan callees first. Top-level and map or loop entries always keep
    /// their public pointer-table contract even if also called by an invoke.
    pub fn plan(
        body: Body<'a>,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
        is_top: bool,
        checked_target: bool,
        needs_scratch: bool,
        has_events: bool,
    ) -> Result<Self, CompilerError> {
        let param_layouts = body.param_layouts()?;
        let result_layout = body.result_layout()?;
        let block = match body {
            Body::Block(block) => Some(block),
            Body::Function(_) => None,
        };
        // Bound native stack arguments for designs with many ports.
        let direct = if is_top || checked_target || param_layouts.len() > 64 {
            None
        } else {
            Requirements::for_direct_call(body, order, callees, needs_scratch, has_events)
        };
        let mut arguments = Vec::new();
        let returns = if let Some(needs) = direct {
            for (index, layout) in param_layouts.iter().enumerate() {
                arguments.push(if layout.as_scalar().is_some() {
                    AbiArgument::Scalar(index)
                } else {
                    AbiArgument::Pointer(index)
                });
            }
            // Only block tuples are consumed solely through projections.
            let returns = match (&body, &result_layout) {
                (Body::Function(_), NativeValueLayout::Scalar(s)) if s.bit_count != 0 => {
                    Some(vec![*s])
                }
                (Body::Block(_), NativeValueLayout::Tuple { fields, .. }) if fields.len() <= 2 => {
                    fields
                        .iter()
                        .map(|f| f.layout.as_scalar().filter(|s| s.bit_count != 0))
                        .collect()
                }
                _ => None,
            };
            if returns.is_none() {
                arguments.push(AbiArgument::Output);
            }
            if needs.scratch {
                arguments.push(AbiArgument::Scratch);
            }
            if needs.context {
                arguments.push(AbiArgument::Context);
            }
            returns
        } else {
            arguments.extend([
                AbiArgument::Inputs,
                AbiArgument::Output,
                AbiArgument::Scratch,
                AbiArgument::Context,
            ]);
            None
        };
        if body.has_state() {
            arguments.push(AbiArgument::NextState);
        }
        if !is_top && block.is_some_and(|b| !b.events.offsets.is_empty()) {
            arguments.push(AbiArgument::EventBase);
        }
        Ok(Self {
            param_layouts,
            result_layout,
            arguments,
            returns,
            block,
        })
    }

    pub fn is_checked(&self) -> bool {
        self.arguments.first() == Some(&AbiArgument::Inputs)
    }

    pub fn takes_next_state(&self) -> bool {
        self.arguments.contains(&AbiArgument::NextState)
    }

    pub fn takes_event_base(&self) -> bool {
        self.arguments.last() == Some(&AbiArgument::EventBase)
    }

    /// Resolve a logical parameter to a native input index and field offset.
    pub fn source(&self, index: usize) -> (usize, usize) {
        self.block.map_or((index, 0), |block| block.sources[index])
    }

    /// A node can feed several result fields and register destinations.
    pub fn stores(&self, node: NodeRef) -> &[block::Store] {
        self.block
            .and_then(|b| b.stores.get(&node))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Construct the signature shared by JIT, captured CLIF and AOT code.
    pub fn signature(&self, mut sig: Signature, pointer: Type) -> Signature {
        for &argument in &self.arguments {
            let ty = match argument {
                AbiArgument::Scalar(index) => self.param_layouts[index]
                    .as_scalar()
                    .expect("scalar argument")
                    .clif_type(),
                AbiArgument::EventBase => types::I32,
                _ => pointer,
            };
            sig.params.push(AbiParam::new(ty));
        }
        if self.is_checked() {
            sig.returns.push(AbiParam::new(types::I32));
        } else if let Some(returns) = &self.returns {
            sig.returns
                .extend(returns.iter().map(|s| AbiParam::new(s.clif_type())));
        }
        sig
    }

    /// Read a PIR parameter from a scalar, a direct buffer or a table entry.
    pub fn bind_parameter(
        &self,
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        parameter: usize,
        layout: &NativeValueLayout,
        pointer_type: Type,
    ) -> ComputedValue {
        let (index, offset) = self.source(parameter);
        let args = builder.block_params(entry);
        let pointer = if self.is_checked() {
            let table = args[0];
            builder.ins().load(
                pointer_type,
                MemFlags::new(),
                table,
                (index * std::mem::size_of::<*const u8>()) as i32,
            )
        } else {
            let arg = args[index];
            // A scalar register can be a field of a packed state pointer.
            if let AbiArgument::Scalar(i) = self.arguments[index] {
                let scalar = self.param_layouts[i].as_scalar().expect("scalar argument");
                return ComputedValue::Scalar(mask_value(builder, arg, scalar));
            }
            arg
        };
        let pointer = pointer_at_offset(builder, pointer, offset);
        load_value_from_storage(builder, pointer, layout)
    }

    /// Assign hidden parameters by role after the table or direct operands.
    fn append_buffers(&self, args: &mut Vec<Value>, buffers: EntryBuffers) {
        for argument in &self.arguments[args.len()..] {
            args.push(match argument {
                AbiArgument::Output => buffers.output_pointer,
                AbiArgument::Scratch => buffers.scratch_pointer,
                AbiArgument::Context => buffers.execution_context,
                AbiArgument::NextState => buffers.next_state.expect("stateful block"),
                AbiArgument::EventBase => buffers.event_base.expect("retained event base"),
                _ => unreachable!("input parameters already supplied"),
            });
        }
    }

    /// Invoke a pointer-table target and propagate any failure to the caller.
    pub fn emit_checked_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target: FuncRef,
        inputs_pointer: Value,
        buffers: EntryBuffers,
    ) {
        debug_assert!(self.is_checked());
        let mut args = Vec::with_capacity(self.arguments.len());
        args.push(inputs_pointer);
        self.append_buffers(&mut args, buffers);
        let call = builder.ins().call(target, &args);
        let status = builder.inst_results(call)[0];
        let failed = builder.ins().icmp_imm(IntCC::NotEqual, status, 0);
        let return_status = builder.create_block();
        let after = builder.create_block();
        builder.set_cold_block(return_status);
        builder.ins().brif(failed, return_status, &[], after, &[]);
        builder.switch_to_block(return_status);
        builder.seal_block(return_status);
        builder.ins().return_(&[status]);
        builder.switch_to_block(after);
        builder.seal_block(after);
    }

    /// Forward addresses for memory-backed inputs and pass computed scalars
    /// without allocating temporary storage or an argument pointer table.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_direct_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target: FuncRef,
        operands: &[NodeRef],
        values: &mut [Option<ComputedValue>],
        site: Option<&CallScratchPlan>,
        scratch: Value,
        next_state: Option<Value>,
        execution_context: Value,
        event_base: Option<Value>,
        config: TargetFrontendConfig,
    ) -> Result<ComputedValue, CompilerError> {
        debug_assert!(!self.is_checked());
        let layouts = &self.param_layouts;
        if operands.len() != layouts.len() {
            return Err(CompilerError::InvalidFunction(
                "internal call argument count mismatch".into(),
            ));
        }
        let mut args = Vec::with_capacity(self.arguments.len());
        for &argument in &self.arguments[..operands.len()] {
            let value = match argument {
                AbiArgument::Scalar(i) => {
                    let scalar = layouts[i].as_scalar().expect("scalar argument");
                    if scalar.bit_count == 0 {
                        builder.ins().iconst(scalar.clif_type(), 0)
                    } else {
                        scalar_value_for(builder, values, operands[i])?
                    }
                }
                AbiArgument::Pointer(i) if layouts[i].byte_count() == 0 => {
                    // The callee never dereferences a zero-sized input.
                    let ty = builder.func.dfg.value_type(scratch);
                    builder.ins().iconst(ty, 0)
                }
                AbiArgument::Pointer(i) => address_value_for(values, operands[i])?,
                _ => unreachable!("direct operands precede buffers"),
            };
            args.push(value);
        }
        let output = if self.returns.is_none() {
            let pointer = match site.and_then(|s| s.output_offset) {
                Some(offset) => pointer_at_offset(builder, scratch, offset),
                None if self.result_layout.byte_count() == 0 => {
                    let ty = builder.func.dfg.value_type(scratch);
                    builder.ins().iconst(ty, 0)
                }
                None => {
                    return Err(CompilerError::InvalidFunction(
                        "missing internal call result storage".into(),
                    ));
                }
            };
            Some(pointer)
        } else {
            None
        };
        self.append_buffers(
            &mut args,
            EntryBuffers {
                // A direct scalar return omits Output from the argument list.
                output_pointer: output.unwrap_or(scratch),
                scratch_pointer: scratch,
                execution_context,
                next_state,
                event_base,
            },
        );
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
                Some(ptr) => memo::Output::Buffer(ptr, self.result_layout.byte_count()),
                None => memo::Output::Scalar(
                    self.result_layout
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
        Ok(match (output, self.block) {
            (Some(_), _) if self.result_layout.byte_count() == 0 => {
                zero_sized_computed_value(&self.result_layout)
            }
            (Some(pointer), _) => ComputedValue::Address(pointer),
            (None, Some(_)) => ComputedValue::BlockResults(call),
            (None, None) => {
                let value = builder.inst_results(call)[0];
                let scalar = self
                    .result_layout
                    .as_scalar()
                    .expect("direct scalar function");
                ComputedValue::Scalar(mask_value(builder, value, scalar))
            }
        })
    }
}

/// Values for the hidden arguments at either end of a call. Omitted buffers
/// are never accessed by the compiled body or any transitive callee.
pub(super) struct EntryBuffers {
    pub output_pointer: Value,
    pub scratch_pointer: Value,
    pub execution_context: Value,
    pub next_state: Option<Value>,
    pub event_base: Option<Value>,
}

impl EntryBuffers {
    /// Bind addresses by argument role in the same order the caller uses.
    pub fn bind(
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        abi: &CallAbi<'_>,
        pointer_type: Type,
    ) -> Self {
        // Direct calls can omit buffers. Emit a single null value for
        // those unused addresses without adding instructions to checked
        // entries.
        let unused = (!abi.is_checked()).then(|| builder.ins().iconst(pointer_type, 0));
        let argument = |role| {
            abi.arguments
                .iter()
                .position(|&arg| arg == role)
                .map(|i| builder.block_params(entry)[i])
        };
        Self {
            output_pointer: argument(AbiArgument::Output)
                .or(unused)
                .expect("result buffer"),
            scratch_pointer: argument(AbiArgument::Scratch)
                .or(unused)
                .expect("scratch buffer"),
            execution_context: argument(AbiArgument::Context)
                .or(unused)
                .expect("execution context"),
            next_state: argument(AbiArgument::NextState),
            event_base: argument(AbiArgument::EventBase),
        }
    }
}
