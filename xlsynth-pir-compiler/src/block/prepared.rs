// SPDX-License-Identifier: Apache-2.0

mod native;
pub use native::{NativeBlock, NativeField, NativeRecord, NativeType};

use std::{alloc::Layout, mem, ptr};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockEvalError, BlockState, BlockValueKind, RegisterInit,
};

use super::{CompiledBlock, CompiledBlockError};
use crate::{
    CompilerError, ExecutionContext, ExecutionOptions, NativeTupleFieldLayout, NativeValueLayout,
    NativeValueStorage, PirFunctionCompiler, RegisterBuffers, read_ir_value_from_native,
    write_ir_value_to_native,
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
        assert!(compiler.scratch_alignment() <= align_of::<u64>());
        Self {
            compiler,
            scratch: vec![0; compiler.scratch_byte_count().div_ceil(size_of::<u64>())],
            context: ExecutionContext::new_in_execution_order(compiler.metadata(), options),
        }
    }
}

/// Physical backing for public ports, with byte offsets in block port order.
/// Conflict controls live separately and never enter a generated Rust record.
struct OutputLayout {
    layout: Layout,
    offsets: Vec<usize>,
}

/// One half of a double-buffered output record and its native pointer table.
/// The fixed Vec allocation and table move together when publishing outputs.
struct OutputBuffer {
    _words: Vec<u64>,
    base: *mut u8,
    pointers: Vec<*mut u8>,
}

impl OutputLayout {
    /// Preserve the compiler's packed offsets for the ordinary IrValue API.
    fn packed(ports: &[NativeTupleFieldLayout]) -> Self {
        let bytes = ports.last().map_or(0, |p| p.offset + p.layout.byte_count());
        Self {
            layout: Layout::from_size_align(bytes, align_of::<u64>())
                .expect("validated native output size"),
            offsets: ports.iter().map(|p| p.offset).collect(),
        }
    }

    /// Bind once. The allocations are never resized or mutably borrowed as
    /// slices, so moving the continuation preserves the cached pointers.
    fn allocate(&self, controls: impl Iterator<Item = *mut u8>) -> OutputBuffer {
        // A generated record can have stricter alignment than its fields.
        let extra = self.layout.align().saturating_sub(align_of::<u64>());
        let mut words = vec![0u64; (self.layout.size() + extra).div_ceil(size_of::<u64>())];
        let start = words.as_mut_ptr().cast::<u8>();
        let base = start.wrapping_add(start.align_offset(self.layout.align()));
        let pointers = self
            .offsets
            .iter()
            .map(|&offset| base.wrapping_add(offset))
            .chain(controls)
            .collect();
        OutputBuffer {
            _words: words,
            base,
            pointers,
        }
    }
}

/// A failed edge cannot publish double-buffered state. In-place state
/// requires either an undo copy or an explicit restore after failure.
enum EdgeRecovery {
    Ready,
    NeedsRestore,
    Saved(Box<[u64]>),
}

/// Cycle-driven simulation. Each tick samples outputs from the old state
/// and advances registers in one native call. Supply every input, including
/// reset, on each tick. Output accessors return independent, owned values.
/// A failed edge that may have written registers in place requires a
/// successful restore or a new continuation. Rejected drives leave the
/// simulation usable.
pub struct BlockTickContinuation<'block> {
    block: &'block CompiledBlock,
    // Only IrValue drives need staging buffers.
    inputs: Vec<NativeValueStorage>,
    // Ordinary registers swap after event and conflict checks.
    registers: Registers,
    recovery: EdgeRecovery,
    next: NativeValueStorage,
    samples: OutputBuffer,
    last_samples: OutputBuffer,
    // Both pointer tables use the same edge-only conflict controls.
    controls: Vec<u8>,
    fields: &'block [NativeTupleFieldLayout],
    entry: NativeSchedule<'block>,
    pointers: Vec<*const u8>,
    has_outputs: bool,
    // The caller lends us inputs for one tick. After an idle tick, keep a
    // copy so we can reuse the outputs while those inputs repeat. A state
    // change, settle or restore invalidates the copy.
    idle_inputs: Option<Vec<IrValue>>,
}

/// Committed registers in snapshot order.
struct Registers {
    current: NativeValueStorage,
    in_place: NativeValueStorage,
}

impl Registers {
    /// Encode a validated snapshot using the compiled block's register layout.
    fn from_block_state(state: &BlockState, block: &CompiledBlock) -> Result<Self, CompilerError> {
        let allocate = |layout: &Option<NativeValueLayout>| {
            layout
                .as_ref()
                .map(NativeValueStorage::zeroed)
                .unwrap_or_else(|| NativeValueStorage { words: Vec::new() })
        };
        let mut current = allocate(&block.top.storage.current_layout);
        let mut in_place = allocate(&block.top.storage.in_place_layout);
        for (field, value) in block.top.storage.fields.iter().zip(state.values()) {
            let (words, offset) = field
                .source
                .resolve(&mut current.words, &mut in_place.words);
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(words);
            let dest = &mut bytes[offset..offset + field.layout.byte_count()];
            // SAFETY: each field's absolute offset respects its alignment
            // within the native tuple. The state was validated by the plan.
            unsafe { write_ir_value_to_native(dest.as_mut_ptr(), &field.layout, value)? };
        }
        Ok(Self { current, in_place })
    }
}

impl CompiledBlock {
    /// Backward-compatible constructor for an event-driven simulation.
    pub fn new_continuation(
        &self,
        init: RegisterInit,
    ) -> Result<BlockEventContinuation<'_>, CompiledBlockError> {
        self.new_event_continuation(init)
    }

    /// Backward-compatible constructor with explicit observation options.
    pub fn new_continuation_with_options(
        &self,
        init: RegisterInit,
        options: ExecutionOptions,
    ) -> Result<BlockEventContinuation<'_>, CompiledBlockError> {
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
        let mut continuation = self.allocate_state(state, options, self.tick_code()?, None)?;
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
        let mut state = self.allocate_state(state, options, commit, None)?;
        let words = state.registers.in_place.words.len();
        if words > 0 && self.has_edge_checks(commit) {
            state.recovery = EdgeRecovery::Saved(vec![0; words].into_boxed_slice());
        }
        Ok(BlockEventContinuation {
            state,
            settle: NativeSchedule::new(settle, ExecutionOptions::NO_EVENTS),
            settled: false,
        })
    }

    /// Every schedule preserves the top register layout and result slots.
    fn allocate_state<'a>(
        &'a self,
        state: &BlockState,
        options: ExecutionOptions,
        compiler: &'a PirFunctionCompiler,
        output_layout: Option<OutputLayout>,
    ) -> Result<BlockTickContinuation<'a>, CompiledBlockError> {
        let registers = Registers::from_block_state(state, self)?;
        let next = NativeValueStorage {
            words: registers.current.words.clone(),
        };
        let NativeValueLayout::Tuple { fields, .. } = compiler.result_layout() else {
            return Err(
                CompilerError::InvalidFunction("invalid native output layout".into()).into(),
            );
        };
        let port_count = self.outputs().len();
        // Each private entry is backed by just one byte. Check this before
        // handing the JIT any writable addresses, including in release builds.
        if fields.len() < port_count
            || fields[port_count..]
                .iter()
                .any(|field| field.layout.byte_count() != 1)
        {
            return Err(
                CompilerError::InvalidFunction("invalid block output table layout".into()).into(),
            );
        }
        let ports = output_layout.unwrap_or_else(|| OutputLayout::packed(&fields[..port_count]));
        assert_eq!(ports.offsets.len(), port_count);
        let mut controls = vec![0u8; fields.len() - port_count];
        let control_base = controls.as_mut_ptr();
        let control_pointers = (0..controls.len()).map(|i| control_base.wrapping_add(i));
        Ok(BlockTickContinuation {
            block: self,
            inputs: Vec::new(),
            registers,
            recovery: EdgeRecovery::Ready,
            next,
            samples: ports.allocate(control_pointers.clone()),
            last_samples: ports.allocate(control_pointers),
            controls,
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
        unsafe { self.state.execute_edge(true) }.map(|(events, _)| events)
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

    /// Run both phases privately. The edge writes only conflict controls,
    /// preserving staged output fields.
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
        self.inputs = self
            .entry
            .compiler
            .param_layouts()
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
        let run = settle.unwrap_or(&mut self.entry);
        run.context.clear();
        // SAFETY: the caller supplied valid drives. The output table was
        // bound to aligned, disjoint port and control fields shared by all
        // schedules. Each schedule owns its scratch and context. The three
        // register buffers share the layouts used to compile the schedules.
        unsafe {
            run.compiler.entrypoint.invoke_block(
                self.pointers.as_ptr(),
                self.samples.pointers.as_ptr(),
                run.scratch.as_mut_ptr().cast(),
                &mut run.context.raw_context(),
                RegisterBuffers {
                    current: &self.registers.current,
                    next: &mut self.next,
                    in_place: &mut self.registers.in_place,
                },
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
        self.check_valid()?;
        // Bindings can change between ticks, so compare by port. A match
        // skips prepare_inputs(), including its input validation. Iterator
        // equality checks the count and IrValue equality includes the type.
        if let Some(saved) = &self.idle_inputs
            && order.clone().map(|i| &saved[i]).eq(inputs)
        {
            return Ok(BlockCycleEvents::default());
        }
        self.prepare_inputs(inputs, order.clone())?;
        // SAFETY: the saved drives are valid for both phases. The two
        // schedules write disjoint output and control fields.
        let (events, unchanged) = unsafe {
            if let Some(run) = settle {
                self.evaluate_schedule(Some(run))?;
            }
            self.execute_edge(check_assertions)?
        };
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

    /// Reject every observation or further edge after a destructive failure.
    fn check_valid(&self) -> Result<(), CompiledBlockError> {
        match self.recovery {
            EdgeRecovery::NeedsRestore => Err(CompiledBlockError::NeedsRestore),
            _ => Ok(()),
        }
    }

    /// Execute one edge, including checks across all retained instances.
    ///
    /// # Safety
    /// Same drive lifetime, alignment and disjointness as evaluate_native.
    unsafe fn execute_edge(
        &mut self,
        check_assertions: bool,
    ) -> Result<(BlockCycleEvents, bool), CompiledBlockError> {
        if let EdgeRecovery::Saved(saved) = &mut self.recovery {
            saved.copy_from_slice(&self.registers.in_place.words);
        }
        // SAFETY: the caller validated the drives before the edge.
        let result =
            unsafe { self.evaluate_native() }.and_then(|()| self.apply_edge(check_assertions));
        if result.is_err() && !self.registers.in_place.words.is_empty() {
            if let EdgeRecovery::Saved(saved) = &self.recovery {
                self.registers.in_place.words.copy_from_slice(saved);
            } else {
                self.recovery = EdgeRecovery::NeedsRestore;
            }
        }
        result
    }

    /// Apply pending register writes and report whether a tick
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
        let storage = &self.block.top.storage;
        let port_count = self.block.outputs().len();
        // Reset and enable controls are bits[1], each stored in one byte.
        // Preserve declaration order for diagnostics, and publish nothing
        // until every register has passed its conflict check.
        for &reg in &storage.checked {
            self.block.plan.resolve_write(reg, |index| {
                let field = storage.write_fields[index].expect("conflict control");
                self.controls[field - port_count] & 1 != 0
            })?;
        }

        // Both allocations start zeroed, including padding. A difference in
        // padding can at most prevent an idle cache hit.
        let unchanged = storage.in_place_layout.is_none()
            && self.entry.compiler.metadata().event_sites.is_empty()
            && self.registers.current.words == self.next.words;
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
        self.check_valid()?;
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
        // SAFETY: the published table points at initialized port fields
        // and remains unchanged while we read this value.
        Ok(unsafe { read_ir_value_from_native(self.last_samples.pointers[index], &field.layout)? })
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
        self.check_valid()?;
        let fields = &self.block.top.storage.fields;
        let mut values = Vec::with_capacity(fields.len());
        for field in fields {
            let (words, offset) = field.source.resolve(
                &self.registers.current.words,
                &self.registers.in_place.words,
            );
            let bytes: &[u8] = bytemuck::cast_slice(words);
            let source = &bytes[offset..offset + field.layout.byte_count()];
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
        self.next.words.clone_from(&self.registers.current.words);
        if matches!(self.recovery, EdgeRecovery::NeedsRestore) {
            self.recovery = EdgeRecovery::Ready;
        }
        self.idle_inputs = None;
        self.has_outputs = false;
        Ok(())
    }
}
