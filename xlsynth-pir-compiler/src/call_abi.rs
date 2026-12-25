// SPDX-License-Identifier: Apache-2.0

//! Pointer-table and direct calling conventions for compiled PIR bodies.
//! Select a physical signature once, then use it at both ends of every call.

mod entrypoint;
#[cfg(test)]
mod tests;

pub(super) use entrypoint::{NativeEntrypoint, RegisterBuffers};

use std::collections::HashMap;

use cranelift_codegen::ir::{
    AbiParam, Block, FuncRef, InstBuilder, MemFlags, Signature, Type, Value, types,
};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::FunctionBuilder;
use xlsynth_pir::ir::{NodePayload, NodeRef};

use super::{
    Body, CallScratchPlan, CompilerError, ComputedValue, NativeValueLayout, PlannedFunction,
    address_value_for, block, emit_nonoverlapping_memory_copy, load_value_from_storage, mask_value,
    memo, pointer_at_offset, scalar_value_for, zero_sized_computed_value,
};

/// The next-state slot which reuses a register address. A field index
/// names the updated array in a tuple whose other fields get ordinary stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegisterResult {
    pub slot: usize,
    pub array_field: Option<usize>,
}

/// Physical arguments in native signature order. Indices refer to function
/// parameters or input ports. Register buffers have their own arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AbiArgument {
    InputTable,
    Scalar(usize),
    Pointer(usize),
    OutputBuffer,
    OutputTable,
    Scratch,
    Context,
    CurrentState,
    NextState,
    InPlaceState,
    EventBase,
}

/// Identity in the PIR signature or the elaborated register snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputSource {
    FunctionArgument(usize),
    InputPort(usize),
    Register(usize),
}

/// Direct arguments use native parameter indices. State offsets are in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputLocation {
    NativeScalar(usize),
    NativePointer(usize),
    InputTableEntry(usize),
    CurrentState { offset: usize },
    InPlaceState { offset: usize },
}

/// A logical input and the location from which the callee reads it.
#[derive(Debug)]
pub(super) struct AbiInput {
    pub source: InputSource,
    pub layout: NativeValueLayout,
    pub location: InputLocation,
}

/// Original port and register indices survive filtering by settle and commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputDestination {
    FunctionResult,
    OutputPort(usize),
    NextRegister(usize),
    /// Original sample slot used to check simultaneous register writes.
    WriteConflictControl(usize),
}

/// A native result index, a byte offset, or the logical input updated in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputLocation {
    NativeReturnValue(usize),
    OutputTableEntry(usize),
    OutputBuffer { offset: usize },
    NextState { offset: usize },
    InPlace(usize),
}

/// A logical output and the location where the caller receives it.
#[derive(Debug)]
pub(super) struct AbiOutput {
    pub destination: OutputDestination,
    pub layout: NativeValueLayout,
    pub location: OutputLocation,
}

/// Logical data inputs and outputs precede state in snapshot order. Several
/// values can share one physical argument, such as the next-state pointer.
pub(super) struct CallAbi {
    pub inputs: Vec<AbiInput>,
    pub outputs: Vec<AbiOutput>,
    pub arguments: Vec<AbiArgument>,
}

impl Body<'_> {
    /// A tuple-valued function still returns one value. Block ports and
    /// conflict controls have separate identities even when packed together.
    fn plan_data_outputs(self, output_table: bool) -> Result<Vec<AbiOutput>, CompilerError> {
        match self {
            Self::Function(f) => Ok(vec![AbiOutput {
                destination: OutputDestination::FunctionResult,
                layout: NativeValueLayout::from_type(&f.ret_ty)?,
                location: OutputLocation::OutputBuffer { offset: 0 },
            }]),
            Self::Block(b) => {
                let NativeValueLayout::Tuple { fields, .. } = &b.result_layout else {
                    unreachable!("block results are packed as a tuple")
                };
                Ok(b.result_slots
                    .iter()
                    .map(|slot| {
                        let field = &fields[slot.field_index];
                        AbiOutput {
                            destination: slot.destination,
                            layout: (*field.layout).clone(),
                            location: if output_table {
                                OutputLocation::OutputTableEntry(slot.field_index)
                            } else {
                                OutputLocation::OutputBuffer {
                                    offset: field.offset,
                                }
                            },
                        }
                    })
                    .collect())
            }
        }
    }
}

/// Resources needed by a direct call, including all its transitive callees.
struct Requirements {
    scratch: bool,
    context: bool,
}

impl Requirements {
    /// A direct caller forwards any buffers its callees take. Pointer-table
    /// callees always take both scratch and the execution context.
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
                NodePayload::Invoke { to_apply, .. }
                | NodePayload::Map { to_apply, .. }
                | NodePayload::CountedFor { body: to_apply, .. } => {
                    let callee = &callees[to_apply].abi;
                    scratch |= callee.arguments.contains(&AbiArgument::Scratch);
                    context |= callee.arguments.contains(&AbiArgument::Context);
                }
                _ => {} // Local operations use this body's scratch and event plans.
            }
        }
        Some(Self { scratch, context })
    }
}

impl CallAbi {
    /// Plan callees first. Top-level and map or loop entries always keep
    /// their public pointer-table contract even if also called by an invoke.
    pub fn plan(
        body: Body<'_>,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
        is_top: bool,
        pointer_table_target: bool,
        needs_scratch: bool,
        has_events: bool,
    ) -> Result<Self, CompilerError> {
        let param_layouts = body.param_layouts()?;
        let output_table = is_top && matches!(body, Body::Block(_));
        let mut outputs = body.plan_data_outputs(output_table)?;
        // Bound native stack arguments for designs with many ports.
        let direct = if is_top || pointer_table_target || param_layouts.len() > 64 {
            None
        } else {
            Requirements::for_direct_call(body, order, callees, needs_scratch, has_events)
        };
        let mut arguments = Vec::new();
        let mut inputs = Vec::with_capacity(param_layouts.len());
        for (i, layout) in param_layouts.into_iter().enumerate() {
            let source = match body {
                Body::Function(_) => InputSource::FunctionArgument(i),
                Body::Block(_) => InputSource::InputPort(i),
            };
            let location = if direct.is_none() {
                InputLocation::InputTableEntry(i)
            } else if layout.as_scalar().is_some() {
                arguments.push(AbiArgument::Scalar(i));
                InputLocation::NativeScalar(i)
            } else {
                arguments.push(AbiArgument::Pointer(i));
                InputLocation::NativePointer(i)
            };
            inputs.push(AbiInput {
                source,
                layout,
                location,
            });
        }
        if let Some(needs) = direct {
            // A block with no data outputs needs no result pointer either.
            if outputs.len() <= 2
                && outputs
                    .iter()
                    .all(|o| o.layout.as_scalar().is_some_and(|s| s.bit_count != 0))
            {
                for (index, output) in outputs.iter_mut().enumerate() {
                    output.location = OutputLocation::NativeReturnValue(index);
                }
            } else {
                arguments.push(AbiArgument::OutputBuffer);
            }
            if needs.scratch {
                arguments.push(AbiArgument::Scratch);
            }
            if needs.context {
                arguments.push(AbiArgument::Context);
            }
        } else {
            arguments.extend([
                AbiArgument::InputTable,
                if output_table {
                    AbiArgument::OutputTable
                } else {
                    AbiArgument::OutputBuffer
                },
                AbiArgument::Scratch,
                AbiArgument::Context,
            ]);
        }
        let mut abi = Self {
            inputs,
            outputs,
            arguments,
        };
        if let Body::Block(b) = body {
            for (i, field) in b.storage.fields.iter().enumerate() {
                abi.add_register(i, field.source, &field.layout, b.writes_state);
            }
            if b.storage.current_layout.is_some() {
                abi.arguments.push(AbiArgument::CurrentState);
                if b.writes_state {
                    abi.arguments.push(AbiArgument::NextState);
                }
            }
            if b.storage.in_place_layout.is_some() {
                abi.arguments.push(AbiArgument::InPlaceState);
            }
            if !is_top && !b.events.offsets.is_empty() {
                abi.arguments.push(AbiArgument::EventBase);
            }
        }
        Ok(abi)
    }

    /// Settle reads the same register locations as tick but produces no state.
    fn add_register(
        &mut self,
        index: usize,
        source: block::RegisterSource,
        layout: &NativeValueLayout,
        writes_state: bool,
    ) {
        let (input, output) = match source {
            block::RegisterSource::Current(offset) => (
                InputLocation::CurrentState { offset },
                OutputLocation::NextState { offset },
            ),
            block::RegisterSource::InPlace(offset) => (
                InputLocation::InPlaceState { offset },
                OutputLocation::InPlace(self.inputs.len()),
            ),
        };
        self.inputs.push(AbiInput {
            source: InputSource::Register(index),
            layout: layout.clone(),
            location: input,
        });
        if writes_state {
            self.outputs.push(AbiOutput {
                destination: OutputDestination::NextRegister(index),
                layout: layout.clone(),
                location: output,
            });
        }
    }

    /// Explicit operands exclude register inputs passed through state pointers.
    pub fn data_inputs(&self) -> &[AbiInput] {
        &self.inputs[..self
            .inputs
            .partition_point(|input| !matches!(input.source, InputSource::Register(_)))]
    }

    /// Data results exclude register writes even when they reuse an input.
    pub fn data_outputs(&self) -> &[AbiOutput] {
        &self.outputs[..self.outputs.partition_point(|output| {
            !matches!(output.destination, OutputDestination::NextRegister(_))
        })]
    }

    /// Layouts expected by the external input pointer table.
    pub fn param_layouts(&self) -> Vec<NativeValueLayout> {
        self.data_inputs()
            .iter()
            .map(|input| input.layout.clone())
            .collect()
    }

    /// A direct call can omit the output pointer for a proven whole-buffer
    /// update. Pointer-table calls always keep their output argument.
    pub fn enable_in_place(&mut self, index: usize) {
        let input = &self.data_inputs()[index];
        let [output] = self.data_outputs() else {
            unreachable!("only single-result calls update an argument")
        };
        assert!(input.layout.is_memory_backed() && input.layout.byte_count() > 0);
        assert_eq!(input.layout, output.layout);
        if !self.uses_pointer_table() {
            assert_eq!(output.location, OutputLocation::OutputBuffer { offset: 0 });
            assert_eq!(input.location, InputLocation::NativePointer(index));
            self.arguments
                .retain(|&arg| arg != AbiArgument::OutputBuffer);
            self.outputs[0].location = OutputLocation::InPlace(index);
        }
    }

    /// Only a data result can reuse an operand supplied by the caller.
    fn in_place_result(&self) -> Option<usize> {
        match self.data_outputs() {
            [
                AbiOutput {
                    location: OutputLocation::InPlace(i),
                    ..
                },
            ] => Some(*i),
            _ => None,
        }
    }

    /// State-only direct calls and native scalar returns need no result slot.
    pub fn needs_result_storage(&self) -> bool {
        self.uses_pointer_table()
            || self
                .data_outputs()
                .first()
                .is_some_and(|o| !matches!(o.location, OutputLocation::NativeReturnValue(_)))
    }

    /// Resolve a graph store after the signature and register layout are fixed.
    pub fn store_location(&self, store: block::Store) -> OutputLocation {
        let i = match store {
            block::Store::Result(i) => i,
            block::Store::Register(i) => self.data_outputs().len() + i,
        };
        self.outputs[i].location
    }

    pub fn uses_pointer_table(&self) -> bool {
        self.arguments.first() == Some(&AbiArgument::InputTable)
    }

    pub fn takes_event_base(&self) -> bool {
        self.arguments.last() == Some(&AbiArgument::EventBase)
    }

    /// Construct the signature shared by JIT, captured CLIF and AOT code.
    pub fn signature(&self, mut sig: Signature, pointer: Type) -> Signature {
        for &argument in &self.arguments {
            let ty = match argument {
                AbiArgument::Scalar(index) => self.inputs[index]
                    .layout
                    .as_scalar()
                    .expect("scalar argument")
                    .clif_type(),
                AbiArgument::EventBase => types::I32,
                _ => pointer,
            };
            sig.params.push(AbiParam::new(ty));
        }
        for output in self.data_outputs() {
            if let OutputLocation::NativeReturnValue(i) = output.location {
                debug_assert_eq!(sig.returns.len(), i);
                let scalar = output.layout.as_scalar().expect("scalar return");
                sig.returns.push(AbiParam::new(scalar.clif_type()));
            }
        }
        sig
    }

    /// Bind declared arguments, data ports, and register reads alike.
    pub fn bind_input(
        &self,
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        index: usize,
        state: StatePointers,
    ) -> ComputedValue {
        let input = &self.inputs[index];
        let args = builder.block_params(entry);
        let pointer = match input.location {
            InputLocation::InputTableEntry(i) => load_table_entry(builder, args[0], i),
            InputLocation::NativeScalar(i) => {
                let scalar = input.layout.as_scalar().expect("scalar argument");
                return ComputedValue::Scalar(mask_value(builder, args[i], scalar));
            }
            InputLocation::NativePointer(i) => args[i],
            InputLocation::CurrentState { offset } => {
                pointer_at_offset(builder, state.current.expect("current state"), offset)
            }
            InputLocation::InPlaceState { offset } => {
                pointer_at_offset(builder, state.in_place.expect("in-place state"), offset)
            }
        };
        load_value_from_storage(builder, pointer, &input.layout)
    }

    /// Assign hidden parameters by role after the table or direct operands.
    fn append_buffers(&self, args: &mut Vec<Value>, buffers: EntryBuffers) {
        for argument in &self.arguments[args.len()..] {
            args.push(match argument {
                AbiArgument::OutputBuffer => buffers.output_pointer,
                AbiArgument::Scratch => buffers.scratch_pointer,
                AbiArgument::Context => buffers.execution_context,
                AbiArgument::CurrentState => buffers.state.current.expect("current state"),
                AbiArgument::NextState => buffers.state.next.expect("next state"),
                AbiArgument::InPlaceState => buffers.state.in_place.expect("in-place state"),
                AbiArgument::EventBase => buffers.event_base.expect("retained event base"),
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

    /// Forward addresses for memory-backed inputs and pass computed scalars
    /// without an argument pointer table. A forwarded result either aliases
    /// the approved input or names a disjoint destination. For a mutable
    /// argument, the caller must initialize the forwarded storage first.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_direct_call(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target: FuncRef,
        operands: &[NodeRef],
        result_layout: &NativeValueLayout,
        values: &mut [Option<ComputedValue>],
        site: Option<&CallScratchPlan>,
        forwarded: Option<Value>,
        scratch: Value,
        state: StatePointers,
        execution_context: Value,
        event_base: Option<Value>,
        config: TargetFrontendConfig,
    ) -> Result<ComputedValue, CompilerError> {
        debug_assert!(!self.uses_pointer_table());
        let inputs = self.data_inputs();
        let in_place = self.in_place_result();
        if operands.len() != inputs.len() {
            return Err(CompilerError::InvalidFunction(
                "internal call argument count mismatch".into(),
            ));
        }
        let output = if let Some(destination) = forwarded {
            debug_assert!(self.needs_result_storage());
            Some(destination)
        } else if self.needs_result_storage() {
            let pointer = match site.and_then(|s| s.output_offset) {
                Some(offset) => pointer_at_offset(builder, scratch, offset),
                None if result_layout.byte_count() == 0 => {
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
        let mut args = Vec::with_capacity(self.arguments.len());
        for &argument in &self.arguments[..operands.len()] {
            let value = match argument {
                AbiArgument::Scalar(i) => {
                    let scalar = inputs[i].layout.as_scalar().expect("scalar argument");
                    if scalar.bit_count == 0 {
                        builder.ins().iconst(scalar.clif_type(), 0)
                    } else {
                        scalar_value_for(builder, values, operands[i])?
                    }
                }
                AbiArgument::Pointer(i) if inputs[i].layout.byte_count() == 0 => {
                    // The callee never dereferences a zero-sized input.
                    let ty = builder.func.dfg.value_type(scratch);
                    builder.ins().iconst(ty, 0)
                }
                AbiArgument::Pointer(i) if in_place == Some(i) => {
                    let destination = output.expect("in-place result buffer");
                    if forwarded.is_none() {
                        // The caller still needs the original. Initialize the
                        // disjoint call-site result slot before the update.
                        let source = address_value_for(values, operands[i])?;
                        emit_nonoverlapping_memory_copy(
                            builder,
                            destination,
                            source,
                            inputs[i].layout.byte_count(),
                        )?;
                    }
                    destination
                }
                AbiArgument::Pointer(i) => address_value_for(values, operands[i])?,
                _ => unreachable!("direct operands precede buffers"),
            };
            args.push(value);
        }
        self.append_buffers(
            &mut args,
            EntryBuffers {
                // A direct scalar return omits OutputBuffer from the argument
                // list.
                output_pointer: output.unwrap_or(scratch),
                scratch_pointer: scratch,
                execution_context,
                state,
                event_base,
            },
        );
        // The top-level block may cache a pure function call. Compare its
        // declared inputs only, excluding the trailing hidden pointers.
        // Cached outputs must remain in their own persistent call-site slot.
        if in_place.is_none()
            && forwarded.is_none()
            && let Some(offset) = site.and_then(|s| s.memo_offset)
        {
            let key = args
                .iter()
                .zip(inputs)
                .map(|(&value, input)| match input.layout.as_scalar() {
                    Some(scalar) => memo::Input::Scalar(value, scalar),
                    None => memo::Input::Buffer(value, input.layout.byte_count()),
                })
                .collect::<Vec<_>>();
            let result = match output {
                Some(ptr) => memo::Output::Buffer(ptr, result_layout.byte_count()),
                None => memo::Output::Scalar(
                    result_layout.as_scalar().expect("memoized scalar function"),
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
        Ok(match (output, result_layout) {
            (Some(_), layout) if layout.byte_count() == 0 => zero_sized_computed_value(layout),
            (Some(pointer), _) => ComputedValue::Address(pointer),
            // Only an unbuffered tuple represents direct block results.
            (None, NativeValueLayout::Tuple { .. }) => ComputedValue::BlockResults(call),
            (None, NativeValueLayout::Scalar(scalar)) => {
                let value = builder.inst_results(call)[0];
                ComputedValue::Scalar(mask_value(builder, value, *scalar))
            }
            (None, _) => unreachable!("other result layouts require an output buffer"),
        })
    }
}

/// Resolve one port pointer at the point of use. This keeps output addresses
/// for large blocks out of the live set until the corresponding store.
pub(super) fn load_table_entry(
    builder: &mut FunctionBuilder<'_>,
    table: Value,
    index: usize,
) -> Value {
    let pointer_type = builder.func.dfg.value_type(table);
    let slot = pointer_at_offset(builder, table, index * pointer_type.bytes() as usize);
    builder.ins().load(pointer_type, MemFlags::new(), slot, 0)
}

/// CLIF base addresses for the state regions bound to this invocation.
#[derive(Clone, Copy, Default)]
pub(super) struct StatePointers {
    pub current: Option<Value>,
    pub next: Option<Value>,
    pub in_place: Option<Value>,
}

impl StatePointers {
    /// Ordinary state has matching current/next offsets. Settle reads only.
    pub fn for_child(
        self,
        builder: &mut FunctionBuilder<'_>,
        offsets: block::StateOffsets,
    ) -> Self {
        let mut at = |base: Option<Value>, offset: Option<usize>| {
            base.zip(offset)
                .map(|(p, n)| pointer_at_offset(builder, p, n))
        };
        Self {
            current: at(self.current, offsets.current),
            next: at(self.next, offsets.current),
            in_place: at(self.in_place, offsets.in_place),
        }
    }
}

/// Values for the hidden arguments at either end of a call. Omitted buffers
/// are never accessed by the compiled body or any transitive callee.
pub(super) struct EntryBuffers {
    /// Top-level blocks take a pointer table. Other calls use a result buffer.
    pub output_pointer: Value,
    pub scratch_pointer: Value,
    pub execution_context: Value,
    pub state: StatePointers,
    pub event_base: Option<Value>,
}

impl EntryBuffers {
    /// Bind addresses by argument role in the same order the caller uses.
    pub fn bind(
        builder: &mut FunctionBuilder<'_>,
        entry: Block,
        abi: &CallAbi,
        pointer_type: Type,
    ) -> Self {
        // Direct calls can omit buffers. Emit a single null value for
        // those unused addresses. Pointer-table entries take all buffers.
        let unused = (!abi.uses_pointer_table()).then(|| builder.ins().iconst(pointer_type, 0));
        let argument = |role| {
            abi.arguments
                .iter()
                .position(|&arg| arg == role)
                .map(|i| builder.block_params(entry)[i])
        };
        Self {
            output_pointer: argument(AbiArgument::OutputBuffer)
                .or_else(|| argument(AbiArgument::OutputTable))
                .or_else(|| {
                    abi.in_place_result()
                        .and_then(|i| argument(AbiArgument::Pointer(i)))
                })
                .or(unused)
                .expect("result buffer"),
            scratch_pointer: argument(AbiArgument::Scratch)
                .or(unused)
                .expect("scratch buffer"),
            execution_context: argument(AbiArgument::Context)
                .or(unused)
                .expect("execution context"),
            state: StatePointers {
                current: argument(AbiArgument::CurrentState),
                next: argument(AbiArgument::NextState),
                in_place: argument(AbiArgument::InPlaceState),
            },
            event_base: argument(AbiArgument::EventBase),
        }
    }
}
