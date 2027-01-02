// SPDX-License-Identifier: Apache-2.0

mod native;
pub use native::{NativeBlock, NativeField, NativeRecord, NativeType};

use std::{mem, ptr};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockState, BlockValueKind, RegisterInit, validate_values,
};

use super::{CompiledBlock, CompiledBlockError};
use crate::{
    CompilerError, ExecutionContext, ExecutionOptions, NativeTupleFieldLayout, NativeValueLayout,
    NativeValueStorage, read_ir_value_from_native, write_ir_value_to_native,
};

/// Whether samples are readable and an edge is pending. A failed tick can
/// overwrite both the samples and committed state, so it is terminal.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeState {
    Ready,
    Settled,
    Sampled,
    Failed,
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
/// the current state without an edge. A failed commit preserves the settled
/// outputs and committed registers. A failed tick invalidates the continuation.
/// Start a new continuation from a snapshot taken before the failure with
/// `RegisterInit::Supplied(snapshot.values().to_vec())`.
pub struct BlockContinuation<'block> {
    block: &'block CompiledBlock,
    // Only IrValue drives need staging buffers.
    inputs: Vec<NativeValueStorage>,
    registers: Registers,
    next: NativeValueStorage,
    // Empty until the first settle. Ticks write the committed bank directly.
    working: NativeValueStorage,
    samples: NativeValueStorage,
    fields: &'block [NativeTupleFieldLayout],
    // The JIT keeps memoized arguments and results past the temporary region.
    // Zeroed validity bytes make the first access miss, even for all-zero
    // inputs.
    scratch: Vec<u64>,
    pointers: Vec<*const u8>,
    context: ExecutionContext<'block>,
    edge: EdgeState,
    // The caller lends us inputs for one tick. After an idle tick, keep a
    // copy so we can reuse the outputs while those inputs repeat. A state
    // change, settle or reset invalidates the copy.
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
        let in_place = if block.storage.has_in_place {
            allocate()
        } else {
            NativeValueStorage { words: Vec::new() }
        };
        let mut registers = Self {
            current: allocate(),
            in_place,
        };
        registers.write(state, block)?;
        Ok(registers)
    }

    /// Fill the existing register allocations from an already validated state.
    fn write(&mut self, state: &BlockState, block: &CompiledBlock) -> Result<(), CompilerError> {
        for (i, (field, value)) in block.storage.fields.iter().zip(state.values()).enumerate() {
            let storage = if block.storage.in_place[i] {
                &mut self.in_place
            } else {
                &mut self.current
            };
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut storage.words);
            let dest = &mut bytes[field.offset..field.offset + field.layout.byte_count()];
            // SAFETY: each field's absolute offset respects its alignment
            // within the native tuple. The register values were validated
            // first.
            unsafe { write_ir_value_to_native(dest.as_mut_ptr(), &field.layout, value)? };
        }
        Ok(())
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
        let state = self.initial_state(init)?;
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
        if fields.len() != self.outputs().len() {
            return Err(
                CompilerError::InvalidFunction("inconsistent block output count".into()).into(),
            );
        }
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
            fields,
            scratch,
            pointers: vec![ptr::null(); compiler.param_layouts().len()],
            context: ExecutionContext::new_in_execution_order(compiler.metadata(), options),
            edge: EdgeState::Ready,
            idle_inputs: None,
        })
    }
}

impl BlockContinuation<'_> {
    /// Start a new trial in the same buffers, without driving reset or taking
    /// an edge. A successful reset discards pending writes and sampled outputs.
    /// A failed tick requires a fresh continuation.
    pub fn reset(&mut self, init: RegisterInit) -> Result<(), CompiledBlockError> {
        self.check_valid()?;
        let state = self.block.initial_state(init)?;
        self.registers.write(&state, self.block)?;
        self.edge = EdgeState::Ready;
        self.idle_inputs = None;
        self.context.clear();
        Ok(())
    }

    /// Makes combinational outputs available for the supplied inputs and
    /// current registers without advancing the clock. Inputs follow declaration
    /// order. Register writes, assertions, traces and covers are only
    /// observed at clock edges.
    pub fn settle(&mut self, inputs: &[IrValue]) -> Result<(), CompiledBlockError> {
        self.check_valid()?;
        self.edge = EdgeState::Ready;
        self.idle_inputs = None;
        self.evaluate(inputs, Evaluation::Settle)?;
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
        self.edge = EdgeState::Sampled;
        let events = self.edge_events(true)?;
        mem::swap(&mut self.registers.current, &mut self.next);
        mem::swap(&mut self.registers.in_place, &mut self.working);
        Ok(events)
    }

    /// Advances one edge with inputs in the block's declared order.
    /// Events respect token and data dependencies. Independent events may
    /// appear in any order, including multiple failures on the same edge.
    pub fn tick(&mut self, inputs: &[IrValue]) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_with_assertion_check(inputs, true)
    }

    /// Advances one edge with inputs in declaration order, masking assertion
    /// failures throughout the block and its callees. Callers that mask
    /// assertions during reset must check the reset signal themselves.
    /// Traces and covers behave as in [`Self::tick`].
    pub fn tick_without_assertions(
        &mut self,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_with_assertion_check(inputs, false)
    }

    /// Reject all use of a continuation after a failed tick.
    fn check_valid(&self) -> Result<(), CompiledBlockError> {
        if self.edge == EdgeState::Failed {
            return Err(CompiledBlockError::FailedTick);
        }
        Ok(())
    }

    /// Only completed evaluations have readable output storage.
    fn check_sampled(&self) -> Result<(), CompiledBlockError> {
        self.check_valid()?;
        if self.edge == EdgeState::Ready {
            return Err(CompilerError::InvalidArgument("no sampled outputs".into()).into());
        }
        Ok(())
    }

    /// Pack typed inputs into the staging buffers in port order.
    fn evaluate(&mut self, inputs: &[IrValue], mode: Evaluation) -> Result<(), CompiledBlockError> {
        validate_values(BlockValueKind::Input, self.block.inputs(), inputs)?;
        for (index, value) in inputs.iter().enumerate() {
            // SAFETY: the storage was sized and aligned for this exact layout,
            // and the port validation checks the complete PIR type.
            unsafe {
                write_ir_value_to_native(
                    self.pointers[index].cast_mut(),
                    &self.block.compiler.param_layouts()[index],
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
        // Ticks swap current and next. Settles use a separate working bank
        // that becomes the committed in-place bank on a successful commit.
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

    /// A successful idle tick can be repeated with the same typed drives.
    fn tick_with_assertion_check(
        &mut self,
        inputs: &[IrValue],
        check_assertions: bool,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.check_valid()?;
        if self.idle_inputs.as_deref() == Some(inputs) {
            return Ok(BlockCycleEvents::default());
        }
        // Only finish_tick can make the samples and registers readable again.
        self.edge = EdgeState::Failed;
        self.evaluate(inputs, Evaluation::Tick)?;
        let (events, unchanged) = self.finish_tick(check_assertions)?;
        if unchanged {
            inputs.clone_into(self.idle_inputs.get_or_insert_with(Vec::new));
        } else {
            self.idle_inputs = None;
        }
        Ok(events)
    }

    /// Only decode diagnostics on edges that recorded an event.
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
        let events = self.edge_events(check_assertions)?;
        // There is no old copy of in-place state to compare for idle ticks.
        let unchanged = !self.block.storage.has_in_place
            && self.block.compiler.metadata().event_sites.is_empty()
            && self.registers.current.words == self.next.words;
        mem::swap(&mut self.registers.current, &mut self.next);
        self.edge = EdgeState::Sampled;
        Ok((events, unchanged))
    }

    /// Read a sampled output by its index in [`CompiledBlock::outputs`].
    pub fn output(&self, index: usize) -> Result<IrValue, CompiledBlockError> {
        self.check_sampled()?;
        let field = self.fields.get(index).ok_or_else(|| {
            CompilerError::InvalidArgument(format!("invalid block output index {index}"))
        })?;
        // SAFETY: the output field lies within the initialized sample buffer.
        Ok(unsafe {
            read_ir_value_from_native(self.samples.as_ptr().add(field.offset), &field.layout)?
        })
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
        self.block.initial_state(RegisterInit::Supplied(values))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;

    /// An idle result must not survive a trial reset with different registers.
    #[test]
    fn reset_reuses_buffers_and_discards_idle_samples() -> Result<(), Box<dyn std::error::Error>> {
        let ir = r#"package delay
top block dut(clk: clock, d: bits[8], out: bits[8]) {
  reg q(bits[8])
  d: bits[8] = input_port(name=d, id=1)
  q: bits[8] = register_read(register=q, id=2)
  w: () = register_write(d, register=q, id=3)
  out: () = output_port(q, name=out, id=4)
}"#;
        let package = Parser::new(ir).parse_and_validate_package()?;
        let block = CompiledBlock::compile(&package, "dut")?;
        let mut sim = block.new_continuation(RegisterInit::AllZeros)?;
        let inputs = [IrValue::make_ubits(8, 0)?];
        let samples = sim.samples.as_ptr();
        sim.tick(&inputs)?;
        assert_eq!(sim.idle_inputs.as_deref(), Some(inputs.as_slice()));
        sim.tick(&inputs)?;
        assert_eq!(sim.output(0)?, inputs[0]);

        let current = sim.registers.current.as_ptr();
        let initial = IrValue::make_ubits(8, 7)?;
        sim.reset(RegisterInit::Supplied(vec![initial.clone()]))?;
        assert_eq!(sim.registers.current.as_ptr(), current);
        assert!(sim.output(0).is_err());
        sim.tick(&inputs)?;
        assert_eq!(sim.samples.as_ptr(), samples);
        assert_eq!(sim.output(0)?, initial);

        // A rejected reset must leave this trial intact.
        sim.settle(std::slice::from_ref(&initial))?;
        assert!(
            sim.reset(RegisterInit::Supplied(vec![IrValue::bool(true)]))
                .is_err()
        );
        assert_eq!(sim.snapshot()?.values(), &inputs);
        sim.commit()?;
        assert_eq!(sim.snapshot()?.values(), &[initial]);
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
        sim.reset(RegisterInit::AllZeros)?;
        assert_eq!(sim.registers.in_place.as_ptr(), working);
        assert_eq!(sim.working.as_ptr(), committed);
        assert!(sim.registers.in_place.words.iter().all(|&word| word == 0));
        Ok(())
    }
}
