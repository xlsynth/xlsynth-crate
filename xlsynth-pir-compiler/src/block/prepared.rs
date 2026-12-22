// SPDX-License-Identifier: Apache-2.0

use std::{mem, ptr};

use bitvec::order::Lsb0;
use bitvec::view::BitView;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockEvalError, BlockRegisterSource, BlockState, BlockValueKind, RegisterInit,
};

use super::native::{NativeTuple, PortBits, check_tuple, port_width};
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

/// Mutable state and reusable buffers for one simulation of a compiled block.
///
/// Supply every input to tick or settle, or use persistent native drives
/// with [`Self::tick_native`]. A tick samples the pre-edge state and advances
/// the registers. Settling samples
/// the current state without an edge. Either operation preserves registers
/// and previously sampled outputs on failure. Native views borrow the
/// continuation. Owned outputs remain valid across later operations.
pub struct BlockContinuation<'block> {
    block: &'block CompiledBlock,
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
    // The JIT keeps memoized arguments and results past the temporary region.
    // Zeroed validity bytes make the first access miss, even for all-zero
    // inputs.
    scratch: Vec<u64>,
    pointers: Vec<*const u8>,
    context: ExecutionContext<'block>,
    has_outputs: bool,
    settled: bool,
    idle_inputs: Option<IdleInputs>,
}

// Save the last idle drives in the caller's format. Comparing before
// conversion avoids both the JIT and marshaling on repeated idle ticks.
enum IdleInputs {
    Values(Vec<IrValue>),
    Native(Vec<u64>),
}

/// Committed state in the two storage classes of the root cycle.
struct Registers {
    current: NativeValueStorage,
    ram: NativeValueStorage,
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
        let compiler = &self.compiler;
        let inputs = &compiler.param_layouts()[..self.inputs().len()];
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
        Ok(BlockContinuation {
            block: self,
            inputs: inputs.iter().map(NativeValueStorage::zeroed).collect(),
            registers,
            next,
            sources: vec![BlockRegisterSource::Hold; self.storage.checked.len()],
            resets,
            samples: NativeValueStorage::zeroed(compiler.result_layout()),
            last_samples: NativeValueStorage::zeroed(compiler.result_layout()),
            fields,
            scratch: vec![0; compiler.scratch_byte_count().div_ceil(size_of::<u64>())],
            pointers: vec![ptr::null(); compiler.param_layouts().len()],
            context: ExecutionContext::new_in_execution_order(compiler.metadata(), options),
            has_outputs: false,
            settled: false,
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

impl<'block> BlockContinuation<'block> {
    /// Drive one bits input in place. Other drives hold until overwritten.
    /// Inputs start at zero. Taking a mutable view cancels a pending settle.
    pub fn input_bits_mut(&mut self, index: usize) -> Result<&mut PortBits, CompiledBlockError> {
        let width = port_width(self.input_layout(index)?)?;
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut self.drive(index).words);
        Ok(&mut bytes.view_bits_mut::<Lsb0>()[..width])
    }

    /// Inspect the current drive without invalidating it.
    pub fn input_bits(&self, index: usize) -> Result<&PortBits, CompiledBlockError> {
        let width = port_width(self.input_layout(index)?)?;
        let bytes: &[u8] = bytemuck::cast_slice(&self.inputs[index].words);
        Ok(&bytes.view_bits::<Lsb0>()[..width])
    }

    /// Drive a tuple without copying uninitialized Rust padding into the JIT.
    pub fn set_input_tuple<T: NativeTuple>(
        &mut self,
        index: usize,
        value: &T,
    ) -> Result<(), CompiledBlockError> {
        let fields = check_tuple::<T>(self.input_layout(index)?)?;
        let dst = self.drive(index).as_mut_ptr();
        let src = ptr::from_ref(value).cast::<u8>();
        for field in fields {
            let offset = field.offset;
            // SAFETY: check_tuple matched the native offsets and field widths.
            // Only the initialized carrier bytes are copied. The destination
            // belongs to this continuation and cannot alias the caller's value.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.add(offset),
                    dst.add(offset),
                    field.layout.byte_count(),
                );
            }
        }
        Ok(())
    }

    /// Borrow the last successful sample until the next mutable operation.
    pub fn output_bits(&self, index: usize) -> Result<&PortBits, CompiledBlockError> {
        let field = self.output_field(index)?;
        let width = port_width(&field.layout)?;
        let bytes: &[u8] = bytemuck::cast_slice(&self.last_samples.words);
        Ok(&bytes[field.offset..].view_bits::<Lsb0>()[..width])
    }

    /// Borrow a tuple directly from the native result buffer. No field copies.
    pub fn output_tuple<T: NativeTuple>(&self, index: usize) -> Result<&T, CompiledBlockError> {
        let field = self.output_field(index)?;
        check_tuple::<T>(&field.layout)?;
        // SAFETY: the sample is aligned and initialized for the verified
        // native tuple. Its borrow prevents recycling the buffer.
        Ok(unsafe { &*self.last_samples.as_ptr().add(field.offset).cast::<T>() })
    }

    /// Clock the current native drives with the same edge and event semantics
    /// as tick(). An ordinary tick or settle also overwrites the input drives.
    pub fn tick_native(&mut self) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.settled = false;
        if let Some(IdleInputs::Native(saved)) = &self.idle_inputs
            && self.input_words().eq(saved)
        {
            return Ok(BlockCycleEvents::default());
        }
        let cached = self.idle_inputs.take();
        self.evaluate_native()?;
        let (events, unchanged) = self.apply_edge(true)?;
        if unchanged {
            let mut saved = match cached {
                Some(IdleInputs::Native(words)) => words,
                _ => Vec::new(),
            };
            saved.clear();
            saved.extend(self.input_words());
            self.idle_inputs = Some(IdleInputs::Native(saved));
        }
        self.publish_outputs();
        Ok(events)
    }

    fn input_words(&self) -> impl Iterator<Item = &u64> {
        self.inputs.iter().flat_map(|input| &input.words)
    }

    fn drive(&mut self, index: usize) -> &mut NativeValueStorage {
        self.settled = false;
        // Native ticks compare the actual drives. A value-based cache
        // hit would skip writing them back after an in-place edit.
        if matches!(self.idle_inputs, Some(IdleInputs::Values(_))) {
            self.idle_inputs = None;
        }
        &mut self.inputs[index]
    }

    /// The register and RAM arguments after the last port are private.
    fn input_layout(&self, index: usize) -> Result<&'block NativeValueLayout, CompiledBlockError> {
        if index >= self.inputs.len() {
            return Err(CompilerError::InvalidArgument(format!(
                "invalid block input index {index}"
            ))
            .into());
        }
        Ok(&self.block.compiler.param_layouts()[index])
    }

    /// Makes combinational outputs available for the supplied inputs and
    /// current registers without advancing the clock. Inputs follow declaration
    /// order. Register writes, assertions, traces and covers are only
    /// observed at clock edges.
    pub fn settle(&mut self, inputs: &[IrValue]) -> Result<(), CompiledBlockError> {
        self.idle_inputs = None;
        self.evaluate(inputs, 0..self.inputs.len())?;
        self.publish_outputs();
        self.settled = true;
        Ok(())
    }

    /// Advance one edge using the most recent settle, without evaluating again.
    /// The caller must settle again if any input has changed. Each settle can
    /// be consumed once, including on an edge error. Outputs remain pre-edge.
    /// Events follow the same ordering rules as [`Self::tick`].
    pub fn commit(&mut self) -> Result<BlockCycleEvents, CompiledBlockError> {
        if !self.settled {
            return Err(CompilerError::InvalidArgument(
                "commit requires a fresh successful settle".into(),
            )
            .into());
        }
        self.apply_edge(true).map(|(events, _)| events)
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
            self.settled = false;
            return Err(CompilerError::InvalidArgument(
                "input binding belongs to another compiled block".into(),
            )
            .into());
        }
        self.tick_in_order(inputs, binding.indices.iter().copied(), true)
    }

    /// Evaluates the input drives and committed registers into private samples.
    fn evaluate(
        &mut self,
        inputs: &[IrValue],
        order: impl Iterator<Item = usize>,
    ) -> Result<(), CompiledBlockError> {
        self.settled = false;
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
                    self.inputs[index].as_mut_ptr(),
                    &compiler.param_layouts()[index],
                    value,
                )?;
            }
        }
        self.evaluate_native()
    }

    /// Both input APIs feed the same JIT entry and register buffers.
    fn evaluate_native(&mut self) -> Result<(), CompiledBlockError> {
        let compiler = &self.block.compiler;
        for (arg, storage) in self.pointers.iter_mut().zip(&self.inputs) {
            *arg = storage.as_ptr();
        }
        // A successful tick swaps current and next. Restore can replace
        // both input allocations, so always refresh their base addresses.
        let mut state_args = self.pointers[self.inputs.len()..].iter_mut();
        if self.block.storage.has_ram {
            *state_args.next().expect("RAM parameter") = self.registers.ram.as_ptr();
        }
        let next = state_args.next().map(|current| {
            *current = self.registers.current.as_ptr();
            self.next.as_mut_ptr()
        });
        self.context.clear();
        // SAFETY: argument storage matches the input/register layouts, sample
        // storage matches output and control layouts, and next has the same
        // size and alignment as current. All four allocations and the u64
        // scratch slab are disjoint and live for the entire call.
        unsafe {
            compiler.run_native_entry(
                &self.pointers,
                self.samples.as_mut_ptr(),
                self.scratch.as_mut_ptr().cast(),
                self.scratch.len() * size_of::<u64>(),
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
        if let Some(IdleInputs::Values(saved)) = &self.idle_inputs
            && order.clone().map(|i| &saved[i]).eq(inputs)
        {
            return Ok(BlockCycleEvents::default());
        }
        // Even a failed edge can change the drives visible to tick_native.
        // Only reuse the cache once the new samples have been accepted.
        let cached = self.idle_inputs.take();
        self.evaluate(inputs, order.clone())?;
        let (events, unchanged) = self.apply_edge(check_assertions)?;
        if unchanged {
            let mut saved = match cached {
                Some(IdleInputs::Values(values)) => values,
                _ => vec![IrValue::Token; inputs.len()],
            };
            for (value, i) in inputs.iter().zip(order) {
                saved[i].clone_from(value);
            }
            self.idle_inputs = Some(IdleInputs::Values(saved));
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
        // A settle publishes its samples before the edge. A tick keeps them
        // private until the edge succeeds, preserving outputs on failure.
        let published = mem::take(&mut self.settled);
        let mut result = self.context.result();
        if !check_assertions {
            result.assertion_failures.clear();
        }
        let events = self.block.decode_events(result)?;
        let storage = &self.block.storage;
        let samples = Samples {
            storage: if published {
                &self.last_samples
            } else {
                &self.samples
            },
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
        let mut unchanged = !published
            && self.block.compiler.metadata().event_sites.is_empty()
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

    /// Restrict access to published ports, not the private samples after them.
    fn output_field(&self, index: usize) -> Result<&NativeTupleFieldLayout, CompiledBlockError> {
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
        Ok(&self.fields[index])
    }

    /// Reads an owned, typed output from the last successful tick or settle.
    pub fn output(&self, index: usize) -> Result<IrValue, CompiledBlockError> {
        let field = self.output_field(index)?;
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
        self.settled = false;
        self.block.plan.validate_state(state)?;
        self.registers = Registers::from_block_state(state, self.block)?;
        self.idle_inputs = None;
        self.has_outputs = false;
        Ok(())
    }
}
