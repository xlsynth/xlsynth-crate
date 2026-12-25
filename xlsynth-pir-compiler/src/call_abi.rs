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
    ScalarLayout, address_value_for, block, emit_nonoverlapping_memory_copy,
    load_value_from_storage, mask_value, memo, pointer_at_offset, scalar_value_for,
    zero_sized_computed_value,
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
    Inputs,
    Scalar(usize),
    Pointer(usize),
    Output,
    Scratch,
    Context,
    CurrentState,
    NextState,
    InPlaceState,
    EventBase,
}

/// Where a call produces its data result. Register updates use separate
/// state arguments, even when a block has no data result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ResultStorage {
    /// A direct block call with no result fields.
    None,
    /// One native function return or up to two scalar block fields.
    Scalars(Vec<ScalarLayout>),
    /// An explicit output pointer. A pointer-table caller may supply the
    /// designated input's address instead of a disjoint buffer.
    OutputBuffer { may_alias_input: Option<usize> },
    /// A direct call writes its result through this input argument.
    InPlace(usize),
}

impl ResultStorage {
    /// Choose native returns for scalar functions and small scalar block
    /// results. Only block tuples are consumed solely through projections.
    fn for_direct_call(body: Body<'_>, layout: &NativeValueLayout) -> Self {
        let scalars = match (body, layout) {
            (Body::Function(_), NativeValueLayout::Scalar(s)) if s.bit_count != 0 => Some(vec![*s]),
            (Body::Block(_), NativeValueLayout::Tuple { fields, .. }) if fields.len() <= 2 => {
                fields
                    .iter()
                    .map(|f| f.layout.as_scalar().filter(|s| s.bit_count != 0))
                    .collect()
            }
            _ => None,
        };
        match scalars {
            Some(fields) if fields.is_empty() => Self::None,
            Some(fields) => Self::Scalars(fields),
            None => Self::OutputBuffer {
                may_alias_input: None,
            },
        }
    }

    /// Both a dedicated output and an in-place update need writable storage.
    pub fn is_memory_backed(&self) -> bool {
        matches!(self, Self::OutputBuffer { .. } | Self::InPlace(_))
    }

    /// A caller may reuse this input once it no longer needs the old value.
    pub fn reusable_input(&self) -> Option<usize> {
        match *self {
            Self::None | Self::Scalars(_) => None,
            Self::OutputBuffer { may_alias_input } => may_alias_input,
            Self::InPlace(index) => Some(index),
        }
    }
}

/// Layouts and locations of every argument and result of one compiled body.
/// A pointer-table call writes its result to a caller-supplied buffer.
/// A direct call can also return scalars or update an input in place.
pub(super) struct CallAbi<'a> {
    pub param_layouts: Vec<NativeValueLayout>,
    pub result_layout: NativeValueLayout,
    pub arguments: Vec<AbiArgument>,
    pub result_storage: ResultStorage,
    /// The block layout maps read and write nodes to their storage locations.
    block: Option<&'a block::LoweredBlock>,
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

impl<'a> CallAbi<'a> {
    /// Plan callees first. Top-level and map or loop entries always keep
    /// their public pointer-table contract even if also called by an invoke.
    pub fn plan(
        body: Body<'a>,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
        is_top: bool,
        pointer_table_target: bool,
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
        let direct = if is_top || pointer_table_target || param_layouts.len() > 64 {
            None
        } else {
            Requirements::for_direct_call(body, order, callees, needs_scratch, has_events)
        };
        let mut arguments = Vec::new();
        let result_storage = if let Some(needs) = direct {
            for (index, layout) in param_layouts.iter().enumerate() {
                arguments.push(if layout.as_scalar().is_some() {
                    AbiArgument::Scalar(index)
                } else {
                    AbiArgument::Pointer(index)
                });
            }
            let storage = ResultStorage::for_direct_call(body, &result_layout);
            if matches!(storage, ResultStorage::OutputBuffer { .. }) {
                arguments.push(AbiArgument::Output);
            }
            if needs.scratch {
                arguments.push(AbiArgument::Scratch);
            }
            if needs.context {
                arguments.push(AbiArgument::Context);
            }
            storage
        } else {
            arguments.extend([
                AbiArgument::Inputs,
                AbiArgument::Output,
                AbiArgument::Scratch,
                AbiArgument::Context,
            ]);
            ResultStorage::OutputBuffer {
                may_alias_input: None,
            }
        };
        if let Some(b) = block {
            if b.storage.current_layout.is_some() {
                arguments.push(AbiArgument::CurrentState);
                if b.writes_state {
                    arguments.push(AbiArgument::NextState);
                }
            }
            if b.storage.in_place_layout.is_some() {
                arguments.push(AbiArgument::InPlaceState);
            }
            if !is_top && !b.events.offsets.is_empty() {
                arguments.push(AbiArgument::EventBase);
            }
        }
        Ok(Self {
            param_layouts,
            result_layout,
            arguments,
            result_storage,
            block,
        })
    }

    /// Record a whole-buffer update after scheduling all old-value reads.
    /// A direct call binds both roles to a single pointer. Pointer-table
    /// signatures keep their argument order and expose the pairing to the
    /// caller.
    pub fn enable_in_place(&mut self, index: usize) {
        let layout = &self.param_layouts[index];
        assert_eq!(
            self.result_storage,
            ResultStorage::OutputBuffer {
                may_alias_input: None
            }
        );
        assert!(layout.is_memory_backed() && layout.byte_count() > 0);
        assert_eq!(layout.byte_count(), self.result_layout.byte_count());
        assert_eq!(layout.alignment(), self.result_layout.alignment());
        self.result_storage = if self.uses_pointer_table() {
            ResultStorage::OutputBuffer {
                may_alias_input: Some(index),
            }
        } else {
            assert_eq!(self.arguments[index], AbiArgument::Pointer(index));
            self.arguments.retain(|&arg| arg != AbiArgument::Output);
            ResultStorage::InPlace(index)
        };
    }

    pub fn uses_pointer_table(&self) -> bool {
        self.arguments.first() == Some(&AbiArgument::Inputs)
    }

    pub fn takes_event_base(&self) -> bool {
        self.arguments.last() == Some(&AbiArgument::EventBase)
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
        if let ResultStorage::Scalars(returns) = &self.result_storage {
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
        index: usize,
        layout: &NativeValueLayout,
        pointer_type: Type,
        state: StatePointers,
    ) -> ComputedValue {
        if let Some(block) = self.block
            && index >= self.param_layouts.len()
        {
            let field = &block.storage.fields[index - self.param_layouts.len()];
            let (base, offset) = field.source.resolve(state.current, state.in_place);
            let pointer = pointer_at_offset(builder, base.expect("register state"), offset);
            return load_value_from_storage(builder, pointer, layout);
        }
        let args = builder.block_params(entry);
        let pointer = if self.uses_pointer_table() {
            let table = args[0];
            builder.ins().load(
                pointer_type,
                MemFlags::new(),
                table,
                (index * std::mem::size_of::<*const u8>()) as i32,
            )
        } else {
            let arg = args[index];
            if let AbiArgument::Scalar(i) = self.arguments[index] {
                let scalar = self.param_layouts[i].as_scalar().expect("scalar argument");
                return ComputedValue::Scalar(mask_value(builder, arg, scalar));
            }
            arg
        };
        load_value_from_storage(builder, pointer, layout)
    }

    /// Assign hidden parameters by role after the table or direct operands.
    fn append_buffers(&self, args: &mut Vec<Value>, buffers: EntryBuffers) {
        for argument in &self.arguments[args.len()..] {
            args.push(match argument {
                AbiArgument::Output => buffers.output_pointer,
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
        let layouts = &self.param_layouts;
        if operands.len() != layouts.len() {
            return Err(CompilerError::InvalidFunction(
                "internal call argument count mismatch".into(),
            ));
        }
        let output = if let Some(destination) = forwarded {
            debug_assert!(self.result_storage.is_memory_backed());
            Some(destination)
        } else if self.result_storage.is_memory_backed() {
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
                AbiArgument::Pointer(i) if self.result_storage == ResultStorage::InPlace(i) => {
                    let destination = output.expect("in-place result buffer");
                    if forwarded.is_none() {
                        // The caller still needs the original. Initialize the
                        // disjoint call-site result slot before the update.
                        let source = address_value_for(values, operands[i])?;
                        emit_nonoverlapping_memory_copy(
                            builder,
                            destination,
                            source,
                            layouts[i].byte_count(),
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
                // A direct scalar return omits Output from the argument list.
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
        if !matches!(self.result_storage, ResultStorage::InPlace(_))
            && forwarded.is_none()
            && let Some(offset) = site.and_then(|s| s.memo_offset)
        {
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
        abi: &CallAbi<'_>,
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
            output_pointer: match abi.result_storage {
                ResultStorage::OutputBuffer { .. } => argument(AbiArgument::Output),
                ResultStorage::InPlace(i) => argument(AbiArgument::Pointer(i)),
                ResultStorage::None | ResultStorage::Scalars(_) => unused,
            }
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
