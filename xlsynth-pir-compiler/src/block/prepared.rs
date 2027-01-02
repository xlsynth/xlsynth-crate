// SPDX-License-Identifier: Apache-2.0

mod native;
pub use native::{NativeBlock, NativeField, NativeRecord, NativeType};

use std::{mem, ptr};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockEvalError, BlockState, BlockValueKind, RegisterInit,
};

use super::{CompiledBlock, CompiledBlockError};
use crate::{
    CompilerError, ExecutionContext, ExecutionOptions, NativeTupleFieldLayout, NativeValueLayout,
    NativeValueStorage, read_ir_value_from_native, write_ir_value_to_native,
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

/// A failed destructive tick may have already modified some registers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeState {
    Ready,
    Settled,
    NeedsRestore,
}

/// Both operations call the same code with different writable state.
#[derive(Clone, Copy)]
enum Evaluation {
    Tick,
    Settle,
}

/// Mutable state and reusable buffers for one simulation of a compiled block.
///
/// Supply every input, including reset, when ticking or settling. A tick
/// samples the pre-edge state and advances the registers. Settling samples
/// the current state without an edge. A failed commit leaves the committed
/// registers intact. If a tick fails after running code that can update
/// registers in place, restore a snapshot before using the registers again.
/// Previously published outputs remain available on failure.
pub struct BlockContinuation<'block> {
    block: &'block CompiledBlock,
    // Only IrValue drives need staging buffers.
    inputs: Vec<NativeValueStorage>,
    registers: Registers,
    next: NativeValueStorage,
    // Empty until the first settle. Ticks write the committed bank directly.
    working: NativeValueStorage,
    samples: NativeValueStorage,
    last_samples: NativeValueStorage,
    fields: &'block [NativeTupleFieldLayout],
    // The JIT keeps memoized arguments and results past the temporary region.
    // Zeroed validity bytes make the first access miss, even for all-zero
    // inputs.
    scratch: Vec<u64>,
    pointers: Vec<*const u8>,
    context: ExecutionContext<'block>,
    has_outputs: bool,
    edge: EdgeState,
    // The caller lends us inputs for one tick. After an idle tick, keep a
    // copy so we can reuse the outputs while those inputs repeat. A state
    // change, settle or restore invalidates the copy.
    idle_inputs: Option<Vec<IrValue>>,
}

/// Committed state in the two storage classes of the root cycle.
struct Registers {
    current: NativeValueStorage,
    in_place: NativeValueStorage,
}

impl Registers {
    /// Encode a validated snapshot using the compiled block's register layout.
    fn from_block_state(state: &BlockState, block: &CompiledBlock) -> Result<Self, CompilerError> {
        let mut layouts = block.compiler.param_layouts()[block.inputs().len()..].iter();
        let mut allocate = || {
            layouts
                .next()
                .map(NativeValueStorage::zeroed)
                .unwrap_or_else(|| NativeValueStorage { words: Vec::new() })
        };
        let mut in_place = if block.storage.has_in_place {
            allocate()
        } else {
            NativeValueStorage { words: Vec::new() }
        };
        let mut current = allocate();
        for (i, (field, value)) in block.storage.fields.iter().zip(state.values()).enumerate() {
            let storage = if block.storage.in_place[i] {
                &mut in_place
            } else {
                &mut current
            };
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut storage.words);
            let dest = &mut bytes[field.offset..field.offset + field.layout.byte_count()];
            // SAFETY: each field's absolute offset respects its alignment
            // within the native tuple. The state was validated by the plan.
            unsafe { write_ir_value_to_native(dest.as_mut_ptr(), &field.layout, value)? };
        }
        Ok(Self { current, in_place })
    }
}

impl CompiledBlock {
    /// Creates a continuation that collects all traces and coverage.
    pub fn new_continuation(
        &self,
        init: RegisterInit,
    ) -> Result<BlockContinuation<'_>, CompiledBlockError> {
        self.new_continuation_with_options(init, ExecutionOptions::collect_all())
    }

    /// Creates a continuation with explicit observation options.
    pub fn new_continuation_with_options(
        &self,
        init: RegisterInit,
        options: ExecutionOptions,
    ) -> Result<BlockContinuation<'_>, CompiledBlockError> {
        let state = self.plan.initial_state(init)?;
        self.continuation_from_state(&state, options)
    }

    /// Convert a validated state to native storage without cloning its values.
    pub(super) fn continuation_from_state(
        &self,
        state: &BlockState,
        options: ExecutionOptions,
    ) -> Result<BlockContinuation<'_>, CompiledBlockError> {
        let mut continuation = self.native_continuation(state, options)?;
        let inputs = &self.compiler.param_layouts()[..self.inputs().len()];
        continuation.inputs = inputs.iter().map(NativeValueStorage::zeroed).collect();
        // Each staging buffer owns a fixed allocation for this continuation.
        // Bind once and use that same pointer for all subsequent writes.
        for (slot, storage) in continuation
            .pointers
            .iter_mut()
            .zip(&mut continuation.inputs)
        {
            *slot = storage.as_mut_ptr();
        }
        Ok(continuation)
    }

    /// Allocate registers and samples without allocating input buffers.
    fn native_continuation(
        &self,
        state: &BlockState,
        options: ExecutionOptions,
    ) -> Result<BlockContinuation<'_>, CompiledBlockError> {
        let compiler = &self.compiler;
        let registers = Registers::from_block_state(state, self)?;
        let next = NativeValueStorage {
            words: vec![0; registers.current.words.len()],
        };
        let NativeValueLayout::Tuple { fields, .. } = compiler.result_layout() else {
            return Err(
                CompilerError::InvalidFunction("invalid native output layout".into()).into(),
            );
        };
        let mut scratch = vec![0u64; compiler.scratch_byte_count().div_ceil(size_of::<u64>())];
        compiler.validate_scratch(
            scratch.as_mut_ptr().cast(),
            scratch.len() * size_of::<u64>(),
        )?;
        let arity = self.inputs().len()
            + usize::from(self.storage.has_in_place)
            + usize::from(matches!(
                compiler.entrypoint,
                crate::NativeEntrypoint::Cycle(_)
            ));
        if compiler.param_layouts().len() != arity {
            return Err(CompilerError::InvalidFunction(
                "inconsistent block parameter count".into(),
            )
            .into());
        }
        Ok(BlockContinuation {
            block: self,
            inputs: Vec::new(),
            registers,
            next,
            working: NativeValueStorage { words: Vec::new() },
            samples: NativeValueStorage::zeroed(compiler.result_layout()),
            last_samples: NativeValueStorage::zeroed(compiler.result_layout()),
            fields,
            scratch,
            pointers: vec![ptr::null(); compiler.param_layouts().len()],
            context: ExecutionContext::new_in_execution_order(compiler.metadata(), options),
            has_outputs: false,
            edge: EdgeState::Ready,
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

impl BlockContinuation<'_> {
    /// Makes combinational outputs available for the supplied inputs and
    /// current registers without advancing the clock. Inputs follow declaration
    /// order. Register writes, assertions, traces and covers are only
    /// observed at clock edges.
    pub fn settle(&mut self, inputs: &[IrValue]) -> Result<(), CompiledBlockError> {
        self.idle_inputs = None;
        self.evaluate(inputs, 0..self.inputs.len(), Evaluation::Settle)?;
        self.publish_outputs();
        self.edge = EdgeState::Settled;
        Ok(())
    }

    /// Advance one edge using the most recent settle, without evaluating again.
    /// The caller must settle again if any input has changed. Each settle can
    /// be consumed once, including on an edge error. Outputs remain pre-edge.
    /// Events follow the same ordering rules as [`Self::tick`].
    pub fn commit(&mut self) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.check_valid()?;
        if self.edge != EdgeState::Settled {
            return Err(CompilerError::InvalidArgument(
                "commit requires a fresh successful settle".into(),
            )
            .into());
        }
        self.edge = EdgeState::Ready;
        let events = self.edge_events(true)?;
        mem::swap(&mut self.registers.current, &mut self.next);
        mem::swap(&mut self.registers.in_place, &mut self.working);
        Ok(events)
    }

    /// Advances one edge with inputs in the block's declared order.
    /// Events respect token and data dependencies. Independent events may
    /// appear in any order, including multiple failures on the same edge.
    pub fn tick(&mut self, inputs: &[IrValue]) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.inputs.len(), true)
    }

    /// Advances one edge with inputs in declaration order, masking assertion
    /// failures throughout the block and its callees. Callers that mask
    /// assertions during reset must check the reset signal themselves. Write
    /// conflicts, traces and covers behave as in [`Self::tick`].
    pub fn tick_without_assertions(
        &mut self,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.inputs.len(), false)
    }

    /// Advances one edge with inputs in the order established by the binding.
    /// Events follow the same ordering rules as [`Self::tick`].
    pub fn tick_bound(
        &mut self,
        binding: &BlockInputBinding<'_>,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        if !ptr::eq(self.block, binding.block) {
            self.check_valid()?;
            self.edge = EdgeState::Ready;
            return Err(CompilerError::InvalidArgument(
                "input binding belongs to another compiled block".into(),
            )
            .into());
        }
        self.tick_in_order(inputs, binding.indices.iter().copied(), true)
    }

    /// Guard committed register reads after a destructive error.
    fn check_valid(&self) -> Result<(), CompiledBlockError> {
        if self.edge == EdgeState::NeedsRestore {
            return Err(CompiledBlockError::NeedsRestore);
        }
        Ok(())
    }

    /// Evaluates the input drives and committed registers into private samples.
    fn evaluate(
        &mut self,
        inputs: &[IrValue],
        order: impl Iterator<Item = usize>,
        mode: Evaluation,
    ) -> Result<(), CompiledBlockError> {
        self.check_valid()?;
        self.edge = EdgeState::Ready;
        if inputs.len() != self.inputs.len() {
            return Err(BlockEvalError::ValueCount {
                kind: BlockValueKind::Input,
                expected: self.inputs.len(),
                actual: inputs.len(),
            }
            .into());
        }
        let compiler = &self.block.compiler;
        for (value, index) in inputs.iter().zip(order) {
            self.block.plan.inputs()[index].validate(BlockValueKind::Input, value)?;
            // SAFETY: the storage was sized and aligned for this exact layout,
            // and the port validation checks the complete PIR type.
            unsafe {
                write_ir_value_to_native(
                    self.pointers[index].cast_mut(),
                    &compiler.param_layouts()[index],
                    value,
                )?;
            }
        }
        // SAFETY: all input pointers refer to the validated storage above.
        unsafe { self.evaluate_native(mode) }
    }

    /// Run the block with the prepared data pointers.
    ///
    /// # Safety
    /// Each data pointer must remain valid for its aligned, initialized
    /// native layout until this call returns, disjoint from all writes.
    unsafe fn evaluate_native(&mut self, mode: Evaluation) -> Result<(), CompiledBlockError> {
        let compiler = &self.block.compiler;
        // A successful tick swaps current and next. Restore can replace
        // both input allocations, so always refresh their base addresses.
        let mut state_args = self.pointers[self.block.inputs().len()..].iter_mut();
        if self.block.storage.has_in_place {
            let bank = match mode {
                Evaluation::Tick => &mut self.registers.in_place,
                Evaluation::Settle => {
                    // Always start from committed state, even after another
                    // settle.
                    self.working
                        .words
                        .clone_from(&self.registers.in_place.words);
                    &mut self.working
                }
            };
            *state_args.next().expect("in-place register parameter") = bank.as_mut_ptr();
        }
        let next = state_args.next().map(|current| {
            *current = self.registers.current.as_ptr();
            self.next.as_mut_ptr()
        });
        if !compiler.metadata().event_sites.is_empty() && self.context.has_events() {
            self.context.clear();
        }
        // SAFETY: The in-place bank is exclusively writable. All other
        // inputs are read-only. Output and next-state storage match their
        // layouts. The drives, register banks, outputs and scratch are
        // disjoint and live for the entire call.
        unsafe {
            compiler.run_prevalidated_entry(
                &self.pointers,
                self.samples.as_mut_ptr(),
                self.scratch.as_mut_ptr().cast(),
                &mut self.context,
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
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        // Bindings can change between ticks, so compare by port. A match
        // skips evaluate(), including its input validation. Iterator equality
        // checks the count and IrValue equality includes the type.
        if let Some(saved) = &self.idle_inputs
            && order.clone().map(|i| &saved[i]).eq(inputs)
        {
            return Ok(BlockCycleEvents::default());
        }
        self.evaluate(inputs, order.clone(), Evaluation::Tick)?;
        let (events, unchanged) = self.finish_tick(check_assertions)?;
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

    /// Only decode diagnostics on edges that recorded an event or write
    /// conflict.
    #[inline]
    fn edge_events(&self, check_assertions: bool) -> Result<BlockCycleEvents, CompiledBlockError> {
        if self.block.compiler.metadata().event_sites.is_empty() || !self.context.has_events() {
            return Ok(BlockCycleEvents::default());
        }
        self.block.decode_events(&self.context, check_assertions)
    }

    /// Commit a direct tick. An error can leave the in-place bank partially
    /// updated, even though the ordinary register bank has not been swapped.
    fn finish_tick(
        &mut self,
        check_assertions: bool,
    ) -> Result<(BlockCycleEvents, bool), CompiledBlockError> {
        let events = self.edge_events(check_assertions).inspect_err(|_| {
            if self.block.storage.has_in_place {
                self.edge = EdgeState::NeedsRestore;
            }
        })?;

        // There is no old copy of in-place state to compare for idle ticks.
        let unchanged = !self.block.storage.has_in_place
            && self.block.can_cache_idle_ticks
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
        self.check_valid()?;
        let mut values = Vec::with_capacity(self.block.storage.fields.len());
        for (i, field) in self.block.storage.fields.iter().enumerate() {
            let storage = if self.block.storage.in_place[i] {
                &self.registers.in_place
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
    /// Even a failed restore cancels any pending commit. Only a successful
    /// restore recovers a continuation after a destructive tick failure.
    pub fn restore(&mut self, state: &BlockState) -> Result<(), CompiledBlockError> {
        if self.edge == EdgeState::Settled {
            self.edge = EdgeState::Ready;
        }
        self.block.plan.validate_state(state)?;
        self.registers = Registers::from_block_state(state, self.block)?;
        self.edge = EdgeState::Ready;
        self.idle_inputs = None;
        self.has_outputs = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::block_eval::test_fixtures;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn idle_ticks_with_write_conflict_checks_are_cached() -> Result<(), Box<dyn std::error::Error>>
    {
        let package = Parser::new(test_fixtures::EXCLUSIVE_WRITES).parse_and_validate_package()?;
        let block = CompiledBlock::compile(&package, "dual")?;
        let mut sim = block.new_continuation(RegisterInit::AllZeros)?;
        let hold = [false, false, false].map(IrValue::bool);
        sim.tick(&hold)?;
        assert_eq!(sim.idle_inputs.as_deref(), Some(hold.as_slice()));
        sim.tick(&hold)?;

        let conflict = [false, true, true].map(IrValue::bool);
        assert!(matches!(
            sim.tick(&conflict),
            Err(CompiledBlockError::Evaluation(
                BlockEvalError::ConflictingWrites {
                    first: 7,
                    second: 8,
                    ..
                }
            ))
        ));
        sim.tick(&[false, true, false].map(IrValue::bool))?;
        assert!(sim.idle_inputs.is_none());
        assert_eq!(sim.snapshot()?.values(), &[IrValue::make_ubits(8, 1)?]);
        Ok(())
    }

    /// Neither direct ticks nor successful commits copy an in-place register
    /// bank. Only settling needs a second allocation.
    #[test]
    fn only_settle_allocates_a_working_bank() -> Result<(), Box<dyn std::error::Error>> {
        let ir = r#"package store
top block dut(clk: clock, i: bits[1]) {
  reg mem(bits[32][2])
  i: bits[1] = input_port(name=i, id=1)
  old: bits[32][2] = register_read(register=mem, id=2)
  data: bits[32] = literal(value=42, id=3)
  update: bits[32][2] = array_update(old, data, indices=[i], id=4)
  write: () = register_write(update, register=mem, id=5)
}"#;
        let package = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let block = CompiledBlock::compile(&package, "dut")?;
        let mut sim = block.new_continuation(RegisterInit::AllZeros)?;
        let committed = sim.registers.in_place.as_ptr();
        let inputs = [IrValue::bool(false)];
        sim.tick(&inputs)?;
        assert_eq!(sim.working.words.capacity(), 0);
        assert_eq!(sim.registers.in_place.as_ptr(), committed);

        sim.settle(&inputs)?;
        assert!(!sim.working.words.is_empty());
        let working = sim.working.as_ptr();
        assert_ne!(working, committed);
        sim.settle(&inputs)?;
        assert_eq!(sim.working.as_ptr(), working);
        sim.commit()?;
        assert_eq!(sim.registers.in_place.as_ptr(), working);
        assert_eq!(sim.working.as_ptr(), committed);

        sim.tick(&[IrValue::bool(true)])?;
        assert_eq!(sim.registers.in_place.as_ptr(), working);
        assert_eq!(sim.working.as_ptr(), committed);
        assert_ne!(sim.registers.in_place.words, sim.working.words);
        Ok(())
    }
}
