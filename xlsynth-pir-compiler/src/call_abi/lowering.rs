// SPDX-License-Identifier: Apache-2.0

//! Cranelift lowering shared by native entry points and internal calls.

use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, InstBuilder, MemFlags, Signature, Type, Value, types,
};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::NodeRef;

use super::{
    CallAbi, InputBuffer, InputLocation, InputSource, NativeArgument, NativeCallAbi,
    OutputLocation, RegisterStorage,
};
use crate::{
    CallScratchPlan, CompilerError, ComputedValue, NativeValueLayout, PlannedFunction,
    address_value_for, block, load_value_from_storage, mask_value, memo, pointer_at_offset,
    scalar_value_for, zero_sized_computed_value,
};

/// Register pointers for one child call. Stateless calls need none.
#[derive(Default)]
pub(crate) struct ChildRegisterPointers {
    in_place: Option<Value>,
    current: Option<Value>,
    pub next_state: Option<Value>,
}

impl ChildRegisterPointers {
    /// State inputs follow the ports. Next state is a hidden argument.
    pub fn inputs(&self) -> impl Iterator<Item = Value> {
        self.in_place.into_iter().chain(self.current)
    }
}

impl CallAbi {
    /// Resolve a block result or register write to its destination. Direct
    /// returns use the same unused address as other unbuffered scalars.
    pub fn store_address(
        &self,
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        store: block::Store,
        unused: Value,
    ) -> Value {
        let CallAbi::Block(abi) = self else {
            unreachable!("only blocks have independent stores")
        };
        let (argument, offset) = match store {
            block::Store::Result(index) => match abi.output_ports[index] {
                OutputLocation::BufferOffset { argument, offset } => (argument, offset),
                // Direct scalar returns have no materialized destination.
                OutputLocation::NativeReturnValue(_) => return unused,
                OutputLocation::ByPointer(_) => unreachable!("packed block results"),
            },
            block::Store::Register(index) => {
                let RegisterStorage::Separate { next, offset, .. } = abi.registers[index] else {
                    unreachable!("in-place writes use their operand address")
                };
                (next, offset)
            }
        };
        pointer_at_offset(builder, builder.block_params(entry)[argument.0], offset)
    }

    /// Read a source from its native carrier, following a table pointer and
    /// adding a register offset only when required by the logical mapping.
    pub fn bind_parameter(
        &self,
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        parameter: usize,
        layout: &NativeValueLayout,
        pointer_type: Type,
    ) -> ComputedValue {
        let (source, offset) = self.source(parameter);
        let args = builder.block_params(entry);
        let pointer = match source {
            InputLocation::ByValue(id) => {
                let NativeArgument::Scalar { layout, .. } = self.native().arguments[id.0] else {
                    unreachable!("scalar argument")
                };
                return ComputedValue::Scalar(mask_value(builder, args[id.0], layout));
            }
            _ => Self::input_pointer(builder, entry, source, pointer_type),
        };
        let pointer = pointer_at_offset(builder, pointer, offset);
        load_value_from_storage(builder, pointer, layout)
    }

    fn input_pointer(
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        source: InputLocation,
        pointer_type: Type,
    ) -> Value {
        let args = builder.block_params(entry);
        match source {
            InputLocation::ByValue(_) => unreachable!("a register bank cannot be passed by value"),
            InputLocation::ByPointer(id) => args[id.0],
            InputLocation::PointerTableEntry { argument, index } => {
                let table = args[argument.0];
                builder.ins().load(
                    pointer_type,
                    MemFlags::new(),
                    table,
                    (index * std::mem::size_of::<*const u8>()) as i32,
                )
            }
        }
    }

    /// Address the child's register storage within the parent's buffers.
    pub(crate) fn emit_child_register_pointers(
        &self,
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        call: &block::BlockCall,
        next_state: Option<Value>,
        pointer_type: Type,
    ) -> ChildRegisterPointers {
        if call.registers.is_empty() {
            return ChildRegisterPointers::default();
        }
        let CallAbi::Block(abi) = self else {
            unreachable!("retained child outside a block")
        };
        let mut ordinary = None;
        let mut in_place = None;
        for reg in &abi.registers[call.registers.clone()] {
            match *reg {
                RegisterStorage::Separate { current, .. } => ordinary = Some(current),
                RegisterStorage::InPlace { current, .. } => in_place = Some(current),
            }
        }
        let in_place = in_place.map(|source| {
            let base = Self::input_pointer(builder, entry, source, pointer_type);
            pointer_at_offset(builder, base, call.in_place_offset)
        });
        // An all-in-place child still takes empty current and next buffers.
        let current = if let Some(source) = ordinary {
            let base = Self::input_pointer(builder, entry, source, pointer_type);
            pointer_at_offset(builder, base, call.current_offset)
        } else {
            builder.ins().iconst(pointer_type, 0)
        };
        let next = pointer_at_offset(
            builder,
            next_state.expect("stateful parent"),
            call.current_offset,
        );
        ChildRegisterPointers {
            in_place,
            current: Some(current),
            next_state: Some(next),
        }
    }
}

impl NativeCallAbi {
    /// Declare the same signature for JIT, captured CLIF and AOT code.
    pub fn signature(&self, mut sig: Signature, pointer: Type) -> Signature {
        for argument in &self.arguments {
            let ty = match argument {
                NativeArgument::Scalar { layout, .. } => layout.clif_type(),
                NativeArgument::EventBase => types::I32,
                _ => pointer,
            };
            sig.params.push(AbiParam::new(ty));
        }
        sig.returns.extend(
            self.returns
                .iter()
                .map(|r| AbiParam::new(r.layout.clif_type())),
        );
        sig
    }

    /// Assign hidden parameters by role after the table or direct operands.
    fn append_buffers(&self, args: &mut Vec<Value>, buffers: EntryBuffers) {
        for argument in &self.arguments[args.len()..] {
            args.push(match argument {
                NativeArgument::OutputBuffer { .. } | NativeArgument::PackedOutputBuffer { .. } => {
                    buffers.output_pointer
                }
                NativeArgument::Scratch(_) => buffers.scratch_pointer,
                NativeArgument::Context => buffers.execution_context,
                NativeArgument::NextState(_) => buffers.next_state.expect("stateful block"),
                NativeArgument::EventBase => buffers.event_base.expect("retained event base"),
                _ => unreachable!("input parameters already supplied"),
            });
        }
    }
    /// Invoke a pointer-table target that writes its result into the output
    /// buffer.
    pub fn emit_pointer_table_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target: FuncRef,
        inputs_pointer: Value,
        buffers: EntryBuffers,
    ) {
        debug_assert!(self.uses_pointer_table());
        let mut args = Vec::with_capacity(self.arguments.len());
        args.push(inputs_pointer);
        self.append_buffers(&mut args, buffers);
        builder.ins().call(target, &args);
    }
}

impl InputSource {
    fn operand(self) -> usize {
        match self {
            Self::FunctionArgument(i) | Self::InputPort(i) => i,
        }
    }
}

impl PlannedFunction<'_> {
    /// Forward addresses for memory-backed inputs and pass computed scalars
    /// without allocating temporary storage or an argument pointer table.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_direct_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target: FuncRef,
        operands: &[NodeRef],
        registers: ChildRegisterPointers,
        values: &mut [Option<ComputedValue>],
        site: Option<&CallScratchPlan>,
        scratch: Value,
        execution_context: Value,
        event_base: Option<Value>,
        config: TargetFrontendConfig,
    ) -> Result<ComputedValue, CompilerError> {
        let native = self.abi.native();
        debug_assert!(!native.uses_pointer_table());
        let layouts = &self.param_layouts;
        if operands.len() + registers.inputs().count() != layouts.len() {
            return Err(CompilerError::InvalidFunction(
                "internal call argument count mismatch".into(),
            ));
        }
        let mut args = Vec::with_capacity(native.arguments.len());
        for argument in &native.arguments[..operands.len()] {
            let value = match argument {
                NativeArgument::Scalar { source, layout } => {
                    if layout.bit_count == 0 {
                        builder.ins().iconst(layout.clif_type(), 0)
                    } else {
                        scalar_value_for(builder, values, operands[source.operand()])?
                    }
                }
                NativeArgument::InputBuffer(InputBuffer::Value {
                    source,
                    requirements,
                }) => {
                    let operand = source.operand();
                    if requirements.byte_count == 0 {
                        // The callee never dereferences a zero-sized input.
                        let ty = builder.func.dfg.value_type(scratch);
                        builder.ins().iconst(ty, 0)
                    } else {
                        address_value_for(values, operands[operand])?
                    }
                }
                _ => unreachable!("direct operands precede buffers"),
            };
            args.push(value);
        }
        args.extend(registers.inputs());
        let output = if self.abi.uses_result_buffer() {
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
        native.append_buffers(
            &mut args,
            EntryBuffers {
                // A direct scalar return omits Output from the argument list.
                output_pointer: output.unwrap_or(scratch),
                scratch_pointer: scratch,
                execution_context,
                next_state: registers.next_state,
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
        Ok(match (output, &self.abi) {
            (Some(_), _) if self.result_layout.byte_count() == 0 => {
                zero_sized_computed_value(&self.result_layout)
            }
            (Some(pointer), _) => ComputedValue::Address(pointer),
            (None, CallAbi::Block(_)) => ComputedValue::BlockResults(call),
            (None, CallAbi::Function(_)) => {
                let value = builder.inst_results(call)[0];
                let scalar = native.returns[0].layout;
                ComputedValue::Scalar(mask_value(builder, value, scalar))
            }
        })
    }
}

/// Values for the hidden arguments at either end of a call. Omitted buffers
/// are never accessed by the compiled body or any transitive callee.
pub(crate) struct EntryBuffers {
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
        abi: &NativeCallAbi,
        pointer_type: Type,
    ) -> Self {
        // Direct calls can omit buffers. Emit a single null value for
        // those unused addresses. Pointer-table entries take all buffers.
        let unused = (!abi.uses_pointer_table()).then(|| builder.ins().iconst(pointer_type, 0));
        let argument = |matches: fn(&NativeArgument) -> bool| {
            abi.arguments
                .iter()
                .position(matches)
                .map(|i| builder.block_params(entry)[i])
        };
        Self {
            output_pointer: argument(NativeArgument::is_output)
                .or(unused)
                .expect("result buffer"),
            scratch_pointer: argument(|a| matches!(a, NativeArgument::Scratch(_)))
                .or(unused)
                .expect("scratch buffer"),
            execution_context: argument(|a| matches!(a, NativeArgument::Context))
                .or(unused)
                .expect("execution context"),
            next_state: argument(|a| matches!(a, NativeArgument::NextState(_))),
            event_base: argument(|a| matches!(a, NativeArgument::EventBase)),
        }
    }
}
