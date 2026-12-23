// SPDX-License-Identifier: Apache-2.0

mod native;
pub use native::{NativeBlock, NativeField, NativeRecord, NativeType};

use std::{mem, ptr};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockEvalError, BlockRegisterSource, BlockState, BlockValueKind, RegisterInit,
};

use super::{CompiledBlock, CompiledBlockError};
use crate::{
    CompilerError, ExecutionContext, ExecutionOptions, NativeTupleFieldLayout, NativeValueLayout,
    NativeValueStorage, PirFunctionCompiler, read_ir_value_from_native, write_ir_value_to_native,
};

/// Binds a caller's complete input order to one compiled block's data ports.
pub struct BlockInputBinding<'block> {
    block: &'block CompiledBlock,
    indices: Vec<usize>,
}

/// Identifies a single output on one compiled block, shared by its
/// continuations.
pub struct BlockOutputPort<'block> {
    block: &'block CompiledBlock,
    index: usize,
}

/// The immutable cycle result shared by write selection and commit.
pub(super) struct Samples<'a> {
    storage: &'a NativeValueStorage,
    fields: &'a [Option<NativeTupleFieldLayout>],
}

impl Samples<'_> {
    /// Read a control bit or array index. Native scalar alignment keeps the
    /// entire field in a single storage word.
    pub(super) fn scalar(&self, index: usize) -> u64 {
        let field = self.fields[index]
            .as_ref()
            .expect("scheduled write operand");
        let layout = field.layout.as_scalar().expect("verified scalar sample");
        let word = self.storage.words[field.offset / 8];
        let byte = field.offset % 8;
        let shift = if cfg!(target_endian = "little") {
            byte
        } else {
            8 - byte - layout.byte_count
        };
        (word >> (8 * shift)) & layout.mask()
    }

    /// A sample can start partway through a storage word.
    pub(super) fn bytes(&self, index: usize) -> &[u8] {
        let field = self.fields[index]
            .as_ref()
            .expect("scheduled write operand");
        let bytes: &[u8] = bytemuck::cast_slice(&self.storage.words);
        &bytes[field.offset..field.offset + field.layout.byte_count()]
    }
}

/// Legacy name for the event-driven API, including atomic convenience ticks.
pub type BlockContinuation<'block> = BlockEventContinuation<'block>;

/// A simulation with independently scheduled combinational and edge logic.
/// The owned input buffers remain valid across any number of settles.
pub struct BlockEventContinuation<'block> {
    state: BlockTickContinuation<'block>,
    settle: NativeSchedule<'block>,
    settled: bool,
}

/// One native schedule and its per-simulation scratch and event collection.
/// Memoized results persist across calls, so different schedules must not
/// overwrite one another's validity bits or cache entries.
struct NativeSchedule<'block> {
    compiler: &'block PirFunctionCompiler,
    scratch: Vec<u64>,
    context: ExecutionContext<'block>,
}

impl<'block> NativeSchedule<'block> {
    fn new(compiler: &'block PirFunctionCompiler, options: ExecutionOptions) -> Self {
        Self {
            compiler,
            scratch: vec![0; compiler.scratch_byte_count().div_ceil(size_of::<u64>())],
            context: ExecutionContext::new_in_execution_order(compiler.metadata(), options),
        }
    }
}

/// Cycle-driven simulation. Each tick samples outputs from the old state
/// and advances registers in one native call. Supply every input, including
/// reset, on each tick. Output accessors return independent, owned values.
pub struct BlockTickContinuation<'block> {
    block: &'block CompiledBlock,
    // Only IrValue drives need staging buffers.
    inputs: Vec<NativeValueStorage>,
    // Ordinary registers swap as a unit. Indexed RAMs have one copy and
    // are updated only after the edge has passed every conflict check.
    registers: Registers,
    next: NativeValueStorage,
    sources: Vec<BlockRegisterSource<'block>>,
    resets: Vec<Option<NativeValueStorage>>,
    samples: NativeValueStorage,
    last_samples: NativeValueStorage,
    fields: &'block [NativeTupleFieldLayout],
    entry: NativeSchedule<'block>,
    pointers: Vec<*const u8>,
    has_outputs: bool,
    // The caller lends us inputs for one tick. After an idle tick, keep a
    // copy so we can reuse the outputs while those inputs repeat. A state
    // change, settle or restore invalidates the copy.
    idle_inputs: Option<Vec<IrValue>>,
}

/// Committed state in the two storage classes of the root cycle.
struct Registers {
    current: NativeValueStorage,
    ram: NativeValueStorage,
}

impl Registers {
    /// Encode a validated snapshot using the compiled block's register layout.
    fn from_block_state(state: &BlockState, block: &CompiledBlock) -> Result<Self, CompilerError> {
        let mut layouts = block.top.param_layouts[block.inputs().len()..].iter();
        let mut allocate = || {
            layouts
                .next()
                .map(NativeValueStorage::zeroed)
                .unwrap_or_else(|| NativeValueStorage { words: Vec::new() })
        };
        let mut ram = if block.storage.has_ram {
            allocate()
        } else {
            NativeValueStorage { words: Vec::new() }
        };
        let mut current = allocate();
        for (i, (field, value)) in block.storage.fields.iter().zip(state.values()).enumerate() {
            let storage = if block.storage.ram[i] {
                &mut ram
            } else {
                &mut current
            };
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut storage.words);
            let dest = &mut bytes[field.offset..field.offset + field.layout.byte_count()];
            // SAFETY: each field's absolute offset respects its alignment
            // within the native tuple. The state was validated by the plan.
            unsafe { write_ir_value_to_native(dest.as_mut_ptr(), &field.layout, value)? };
        }
        Ok(Self { current, ram })
    }
}

impl CompiledBlock {
    /// Backward-compatible constructor for an event-driven simulation.
    pub fn new_continuation(
        &self,
        init: RegisterInit,
    ) -> Result<BlockContinuation<'_>, CompiledBlockError> {
        self.new_event_continuation(init)
    }

    /// Backward-compatible constructor with explicit observation options.
    pub fn new_continuation_with_options(
        &self,
        init: RegisterInit,
        options: ExecutionOptions,
    ) -> Result<BlockContinuation<'_>, CompiledBlockError> {
        self.new_event_continuation_with_options(init, options)
    }

    /// Create a simulation that can settle repeatedly between clock edges.
    pub fn new_event_continuation(
        &self,
        init: RegisterInit,
    ) -> Result<BlockEventContinuation<'_>, CompiledBlockError> {
        self.new_event_continuation_with_options(init, ExecutionOptions::collect_all())
    }

    /// Prepare both schedules before accepting the first drive.
    pub fn new_event_continuation_with_options(
        &self,
        init: RegisterInit,
        options: ExecutionOptions,
    ) -> Result<BlockEventContinuation<'_>, CompiledBlockError> {
        let state = self.plan.initial_state(init)?;
        let mut continuation = self.native_event_continuation(&state, options)?;
        continuation.state.allocate_inputs();
        Ok(continuation)
    }

    /// Create a cycle-driven simulation with a single schedule.
    pub fn new_tick_continuation(
        &self,
        init: RegisterInit,
    ) -> Result<BlockTickContinuation<'_>, CompiledBlockError> {
        self.new_tick_continuation_with_options(init, ExecutionOptions::collect_all())
    }

    /// Create a cycle-driven simulation with explicit observations.
    pub fn new_tick_continuation_with_options(
        &self,
        init: RegisterInit,
        options: ExecutionOptions,
    ) -> Result<BlockTickContinuation<'_>, CompiledBlockError> {
        let state = self.plan.initial_state(init)?;
        self.continuation_from_state(&state, options)
    }

    /// Convert a validated state to native storage without cloning its values.
    pub(super) fn continuation_from_state(
        &self,
        state: &BlockState,
        options: ExecutionOptions,
    ) -> Result<BlockTickContinuation<'_>, CompiledBlockError> {
        let mut continuation = self.native_continuation(state, options)?;
        continuation.allocate_inputs();
        Ok(continuation)
    }

    /// Build both event schedules against the same saved inputs and state.
    fn native_event_continuation(
        &self,
        state: &BlockState,
        options: ExecutionOptions,
    ) -> Result<BlockEventContinuation<'_>, CompiledBlockError> {
        let code = self.event_code()?;
        let resolve = |body| match body {
            Some(compiler) => Ok(compiler),
            None => self.tick_code(),
        };
        let settle = resolve(code.settle.as_ref())?;
        let commit = resolve(code.commit.as_ref())?;
        Ok(BlockEventContinuation {
            state: self.allocate_state(state, options, commit)?,
            settle: NativeSchedule::new(settle, ExecutionOptions::NO_EVENTS),
            settled: false,
        })
    }

    /// Allocate registers and samples without allocating input buffers.
    fn native_continuation(
        &self,
        state: &BlockState,
        options: ExecutionOptions,
    ) -> Result<BlockTickContinuation<'_>, CompiledBlockError> {
        self.allocate_state(state, options, self.tick_code()?)
    }

    /// Every schedule preserves the top register layout and result offsets.
    fn allocate_state<'a>(
        &'a self,
        state: &BlockState,
        options: ExecutionOptions,
        compiler: &'a PirFunctionCompiler,
    ) -> Result<BlockTickContinuation<'a>, CompiledBlockError> {
        let updates = self.plan.register_updates();
        let resets = self
            .storage
            .checked
            .iter()
            .map(|&reg| {
                if self.storage.ram[reg]
                    && let Some((_, _, value)) = &updates[reg].reset
                {
                    NativeValueStorage::from_ir_value(&self.storage.fields[reg].layout, value)
                        .map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<_, CompilerError>>()?;
        let registers = Registers::from_block_state(state, self)?;
        let next = NativeValueStorage {
            words: vec![0; registers.current.words.len()],
        };
        let NativeValueLayout::Tuple { fields, .. } = compiler.result_layout() else {
            return Err(
                CompilerError::InvalidFunction("invalid native output layout".into()).into(),
            );
        };
        Ok(BlockTickContinuation {
            block: self,
            inputs: Vec::new(),
            registers,
            next,
            sources: vec![BlockRegisterSource::Hold; self.storage.checked.len()],
            resets,
            samples: NativeValueStorage::zeroed(compiler.result_layout()),
            last_samples: NativeValueStorage::zeroed(compiler.result_layout()),
            fields,
            entry: NativeSchedule::new(compiler, options),
            pointers: vec![ptr::null(); compiler.param_layouts().len()],
            has_outputs: false,
            idle_inputs: None,
        })
    }

    /// Binds one name per data input. Subsequent ticks take values in this
    /// order.
    pub fn bind_inputs(&self, names: &[&str]) -> Result<BlockInputBinding<'_>, CompiledBlockError> {
        let inputs = self.plan.inputs();
        let mut indices = Vec::with_capacity(names.len());
        let mut seen = vec![false; inputs.len()];
        for name in names {
            let index = inputs
                .iter()
                .position(|port| port.name == *name)
                .ok_or_else(|| {
                    CompilerError::InvalidArgument(format!("unknown block input '{name}'"))
                })?;
            if mem::replace(&mut seen[index], true) {
                return Err(CompilerError::InvalidArgument(format!(
                    "duplicate block input '{name}'"
                ))
                .into());
            }
            indices.push(index);
        }
        if let Some(index) = seen.iter().position(|seen| !seen) {
            return Err(CompilerError::InvalidArgument(format!(
                "missing block input '{}'",
                inputs[index].name
            ))
            .into());
        }
        Ok(BlockInputBinding {
            block: self,
            indices,
        })
    }

    /// Binds a named output once for use with any continuation of this compiled
    /// block.
    pub fn bind_output(&self, name: &str) -> Result<BlockOutputPort<'_>, CompiledBlockError> {
        let index = self
            .plan
            .outputs()
            .iter()
            .position(|port| port.name == name)
            .ok_or_else(|| {
                CompilerError::InvalidArgument(format!("unknown block output '{name}'"))
            })?;
        Ok(BlockOutputPort { block: self, index })
    }
}

impl BlockEventContinuation<'_> {
    /// Evaluate and publish only combinational outputs. Every successful
    /// settle replaces the pending drives, even when the outputs are equal.
    pub fn settle(&mut self, inputs: &[IrValue]) -> Result<(), CompiledBlockError> {
        self.settled = false;
        self.state.idle_inputs = None;
        self.state
            .prepare_inputs(inputs, 0..self.state.inputs.len())?;
        // SAFETY: all ports are backed by owned storage until the next drive.
        unsafe { self.settle_native() }
    }

    /// Evaluate the output schedule with prepared drives.
    ///
    /// # Safety
    /// The prepared pointers must reference valid native inputs, disjoint
    /// from all writes, and remain valid and unchanged through commit.
    unsafe fn settle_native(&mut self) -> Result<(), CompiledBlockError> {
        self.settled = false;
        // SAFETY: the caller prepared all data pointers.
        unsafe { self.state.evaluate_schedule(Some(&mut self.settle))? };
        self.state.publish_outputs();
        self.settled = true;
        Ok(())
    }

    /// Evaluate edge logic and report events once for the final drives.
    /// A failed edge leaves committed registers and published outputs intact.
    /// Every commit attempt consumes the previous successful settle.
    pub fn commit(&mut self) -> Result<BlockCycleEvents, CompiledBlockError> {
        if !mem::take(&mut self.settled) {
            return Err(CompilerError::InvalidArgument(
                "commit requires a fresh successful settle".into(),
            )
            .into());
        }
        // SAFETY: settle saved each validated drive in continuation-owned
        // storage. Every operation that can replace them cancels the edge.
        unsafe { self.state.evaluate_native()? };
        self.state.apply_edge(true).map(|(events, _)| events)
    }

    /// Sample and advance atomically. Publish outputs only after a successful
    /// edge.
    pub fn tick(&mut self, inputs: &[IrValue]) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.state.inputs.len(), true)
    }

    /// As with tick, masking assertion failures on this edge only.
    pub fn tick_without_assertions(
        &mut self,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.state.inputs.len(), false)
    }

    /// Sample a complete drive in the order established by the binding.
    pub fn tick_bound(
        &mut self,
        binding: &BlockInputBinding<'_>,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.settled = false;
        self.state.check_binding(binding)?;
        self.tick_in_order(inputs, binding.indices.iter().copied(), true)
    }

    /// Run both phases privately in the same sample allocation. The edge
    /// writes only the control suffix, preserving staged output fields.
    fn tick_in_order(
        &mut self,
        inputs: &[IrValue],
        order: impl Iterator<Item = usize> + Clone,
        check_assertions: bool,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.settled = false;
        self.state
            .tick_in_order(inputs, order, check_assertions, Some(&mut self.settle))
    }

    /// Read a port from the most recent successful settle or tick.
    pub fn output(&self, index: usize) -> Result<IrValue, CompiledBlockError> {
        self.state.output(index)
    }

    /// Read a port through its compiled binding.
    pub fn read_output(&self, port: &BlockOutputPort<'_>) -> Result<IrValue, CompiledBlockError> {
        self.state.read_output(port)
    }

    /// Return committed registers, including between settle and commit.
    pub fn snapshot(&self) -> Result<BlockState, CompiledBlockError> {
        self.state.snapshot()
    }

    /// Restore committed registers, invalidating any pending edge.
    pub fn restore(&mut self, state: &BlockState) -> Result<(), CompiledBlockError> {
        self.settled = false;
        self.state.restore(state)
    }
}

impl<'block> BlockTickContinuation<'block> {
    /// Allocate staging only for typed drives. Generated bindings lend the
    /// native input record directly for the duration of each clock.
    fn allocate_inputs(&mut self) {
        self.inputs = self.entry.compiler.param_layouts()[..self.block.inputs().len()]
            .iter()
            .map(NativeValueStorage::zeroed)
            .collect();
    }

    /// Advances one edge with inputs in the block's declared order.
    /// Events respect token and data dependencies. Independent events may
    /// appear in any order, including multiple failures on the same edge.
    pub fn tick(&mut self, inputs: &[IrValue]) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.inputs.len(), true, None)
    }

    /// Advances one edge with inputs in declaration order, masking assertion
    /// failures throughout the block and its callees. Callers that mask
    /// assertions during reset must check the reset signal themselves. Write
    /// conflicts, traces and covers behave as in [`Self::tick`].
    pub fn tick_without_assertions(
        &mut self,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.inputs.len(), false, None)
    }

    /// Advances one edge with inputs in the order established by the binding.
    /// Events follow the same ordering rules as [`Self::tick`].
    pub fn tick_bound(
        &mut self,
        binding: &BlockInputBinding<'_>,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.check_binding(binding)?;
        self.tick_in_order(inputs, binding.indices.iter().copied(), true, None)
    }

    fn check_binding(&self, binding: &BlockInputBinding<'_>) -> Result<(), CompiledBlockError> {
        if !ptr::eq(self.block, binding.block) {
            return Err(CompilerError::InvalidArgument(
                "input binding belongs to another compiled block".into(),
            )
            .into());
        }
        Ok(())
    }

    /// Save all drives, including inputs outside the output cone.
    fn prepare_inputs(
        &mut self,
        inputs: &[IrValue],
        order: impl Iterator<Item = usize>,
    ) -> Result<(), CompiledBlockError> {
        if inputs.len() != self.inputs.len() {
            return Err(BlockEvalError::ValueCount {
                kind: BlockValueKind::Input,
                expected: self.inputs.len(),
                actual: inputs.len(),
            }
            .into());
        }
        let compiler = self.entry.compiler;
        for (value, index) in inputs.iter().zip(order) {
            self.block.plan.inputs()[index].validate(BlockValueKind::Input, value)?;
            // SAFETY: the storage was sized and aligned for this exact layout,
            // and the port validation checks the complete PIR type.
            unsafe {
                write_ir_value_to_native(
                    self.inputs[index].as_mut_ptr(),
                    &compiler.param_layouts()[index],
                    value,
                )?;
            }
            self.pointers[index] = self.inputs[index].as_ptr();
        }
        Ok(())
    }

    /// Run the block with the prepared data pointers.
    ///
    /// # Safety
    /// Each data pointer must remain valid for its aligned, initialized
    /// native layout until this call returns, disjoint from all writes.
    unsafe fn evaluate_native(&mut self) -> Result<(), CompiledBlockError> {
        // SAFETY: the caller prepared the inputs for this invocation.
        unsafe { self.evaluate_schedule(None) }
    }

    /// Select an entire native schedule before entering generated code.
    ///
    /// # Safety
    /// Same drive lifetime, alignment and disjointness as evaluate_native.
    unsafe fn evaluate_schedule(
        &mut self,
        settle: Option<&mut NativeSchedule<'block>>,
    ) -> Result<(), CompiledBlockError> {
        // A successful tick swaps current and next. Restore can replace
        // both input allocations, so always refresh their base addresses.
        let mut state_args = self.pointers[self.block.inputs().len()..].iter_mut();
        if self.block.storage.has_ram {
            *state_args.next().expect("RAM parameter") = self.registers.ram.as_ptr();
        }
        let next = state_args.next().map(|current| {
            *current = self.registers.current.as_ptr();
            self.next.as_mut_ptr()
        });
        let (run, next) = match settle {
            Some(run) => (run, None),
            None => (&mut self.entry, next),
        };
        run.context.clear();
        // SAFETY: argument storage matches the input/register layouts, sample
        // storage matches output and control layouts, and next has the same
        // size and alignment as current. All four allocations and the u64
        // scratch slab are disjoint and live for the entire call.
        unsafe {
            run.compiler.run_native_entry(
                &self.pointers,
                self.samples.as_mut_ptr(),
                run.scratch.as_mut_ptr().cast(),
                run.scratch.len() * size_of::<u64>(),
                &mut run.context,
                next,
            )?;
        }
        Ok(())
    }

    /// Checks edge events and writes before publishing registers and outputs.
    fn tick_in_order(
        &mut self,
        inputs: &[IrValue],
        order: impl Iterator<Item = usize> + Clone,
        check_assertions: bool,
        settle: Option<&mut NativeSchedule<'block>>,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        // Bindings can change between ticks, so compare by port. A match
        // skips prepare_inputs(), including its input validation. Iterator
        // equality checks the count and IrValue equality includes the type.
        if let Some(saved) = &self.idle_inputs
            && order.clone().map(|i| &saved[i]).eq(inputs)
        {
            return Ok(BlockCycleEvents::default());
        }
        self.prepare_inputs(inputs, order.clone())?;
        // SAFETY: the saved drives are valid for both phases. Neither phase
        // writes the other phase's region of the result allocation.
        unsafe {
            if let Some(run) = settle {
                self.evaluate_schedule(Some(run))?;
            }
            self.evaluate_native()?;
        }
        let (events, unchanged) = self.apply_edge(check_assertions)?;
        if unchanged {
            let saved = self
                .idle_inputs
                .get_or_insert_with(|| vec![IrValue::Token; inputs.len()]);
            for (value, i) in inputs.iter().zip(order) {
                saved[i].clone_from(value);
            }
        } else {
            self.idle_inputs = None;
        }
        self.publish_outputs();
        Ok(events)
    }

    /// Apply pending register and RAM writes and report whether a tick
    /// can reuse its outputs on identical inputs.
    fn apply_edge(
        &mut self,
        check_assertions: bool,
    ) -> Result<(BlockCycleEvents, bool), CompiledBlockError> {
        let mut result = self.entry.context.result();
        if !check_assertions {
            result.assertion_failures.clear();
        }
        let events = self.block.decode_events(result)?;
        let storage = &self.block.storage;
        let samples = Samples {
            storage: &self.samples,
            fields: &storage.write_fields,
        };
        // Preserve declaration order for diagnostics. No RAM is modified if
        // a later register has multiple enabled writers.
        for (&reg, source) in storage.checked.iter().zip(&mut self.sources) {
            *source = self
                .block
                .plan
                .resolve_write(reg, |index| samples.scalar(index) != 0)?;
        }

        // Both allocations start zeroed, including padding. A difference in
        // padding can at most prevent an idle cache hit. RAM is excluded so
        // testing for idle never scans the contents of a projected memory.
        let mut unchanged = self.entry.compiler.metadata().event_sites.is_empty()
            && self.registers.current.words == self.next.words;
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut self.registers.ram.words);
        for (i, &reg) in storage.checked.iter().enumerate() {
            if !storage.ram[reg] {
                continue;
            }
            let field = &storage.fields[reg];
            let dest = &mut bytes[field.offset..field.offset + field.layout.byte_count()];
            match self.sources[i] {
                BlockRegisterSource::Hold => continue,
                BlockRegisterSource::Reset(_) => {
                    unchanged = false;
                    let reset = self.resets[i].as_ref().expect("prepared reset value");
                    dest.copy_from_slice(&bytemuck::cast_slice(&reset.words)[..dest.len()]);
                }
                BlockRegisterSource::Sample(index) => {
                    if let Some(write) = self
                        .block
                        .deferred_ram_writes
                        .get(index)
                        .and_then(Option::as_deref)
                    {
                        unchanged &= write.commit(dest, &samples);
                    } else {
                        // Another port on the same RAM writes a full image.
                        dest.copy_from_slice(samples.bytes(index));
                        unchanged = false;
                    }
                }
            }
        }
        mem::swap(&mut self.registers.current, &mut self.next);

        Ok((events, unchanged))
    }

    /// Exposes the completed samples and recycles the previous output buffer.
    fn publish_outputs(&mut self) {
        mem::swap(&mut self.samples, &mut self.last_samples);
        self.has_outputs = true;
    }

    /// Reads an owned, typed output from the last successful tick or settle.
    pub fn output(&self, index: usize) -> Result<IrValue, CompiledBlockError> {
        if index >= self.block.plan.outputs().len() {
            return Err(CompilerError::InvalidArgument(format!(
                "invalid block output index {index}"
            ))
            .into());
        }
        if !self.has_outputs {
            return Err(CompilerError::InvalidArgument(
                "block outputs require a successful tick or settle".into(),
            )
            .into());
        }
        let field = &self.fields[index];
        // SAFETY: output fields prefix the native result tuple, whose storage
        // remains intact until outputs are published or the continuation is
        // restored.
        Ok(unsafe {
            read_ir_value_from_native(self.last_samples.as_ptr().add(field.offset), &field.layout)?
        })
    }

    /// Reads an owned output through a port previously bound by this block.
    pub fn read_output(&self, port: &BlockOutputPort<'_>) -> Result<IrValue, CompiledBlockError> {
        if !ptr::eq(self.block, port.block) {
            return Err(CompilerError::InvalidArgument(
                "output port belongs to another compiled block".into(),
            )
            .into());
        }
        self.output(port.index)
    }

    /// Takes an independent typed snapshot of the committed registers.
    pub fn snapshot(&self) -> Result<BlockState, CompiledBlockError> {
        let mut values = Vec::with_capacity(self.block.storage.fields.len());
        for (i, field) in self.block.storage.fields.iter().enumerate() {
            let storage = if self.block.storage.ram[i] {
                &self.registers.ram
            } else {
                &self.registers.current
            };
            let bytes: &[u8] = bytemuck::cast_slice(&storage.words);
            let source = &bytes[field.offset..field.offset + field.layout.byte_count()];
            // SAFETY: the native tuple layout provides an aligned, initialized
            // field within the live register allocation.
            values.push(unsafe { read_ir_value_from_native(source.as_ptr(), &field.layout)? });
        }
        Ok(self
            .block
            .plan
            .initial_state(RegisterInit::Supplied(values))?)
    }

    /// Restores registers from this compiled block and clears sampled outputs.
    pub fn restore(&mut self, state: &BlockState) -> Result<(), CompiledBlockError> {
        self.block.plan.validate_state(state)?;
        self.registers = Registers::from_block_state(state, self.block)?;
        self.idle_inputs = None;
        self.has_outputs = false;
        Ok(())
    }
}
