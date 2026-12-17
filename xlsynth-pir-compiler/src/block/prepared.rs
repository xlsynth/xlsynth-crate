// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::{mem, ptr};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockEvalError, BlockRegisterSource, BlockState, BlockValueKind, RegisterInit,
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

/// Identifies a single output on one compiled block, shared by its instances.
pub struct BlockOutputPort<'block> {
    block: &'block CompiledBlock,
    index: usize,
}

/// The immutable cycle result shared by write selection and commit.
pub(super) struct Samples<'a> {
    storage: &'a NativeValueStorage,
    fields: &'a [NativeTupleFieldLayout],
}

impl Samples<'_> {
    /// Read a control bit or array index. Native scalar alignment keeps the
    /// entire field in a single storage word.
    pub(super) fn scalar(&self, index: usize) -> u64 {
        let field = &self.fields[index];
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

    /// Check a register before overwriting its old value.
    fn unchanged(&self, index: usize, dest: &NativeValueStorage) -> bool {
        let field = &self.fields[index];
        // A whole-array assignment may copy a large memory. Assume it
        // changed. Indexed writes report holds directly in Write::commit.
        if matches!(field.layout.as_ref(), NativeValueLayout::Array { .. }) {
            return false;
        }
        let bytes = field.layout.byte_count();
        // SAFETY: the sample and register have the same layout and both
        // buffers start zeroed. Unequal padding can only prevent reuse.
        unsafe {
            std::slice::from_raw_parts(self.storage.as_ptr().add(field.offset), bytes)
                == std::slice::from_raw_parts(dest.as_ptr(), bytes)
        }
    }

    /// Copy a whole register (element zero) or one addressed array element.
    pub(super) fn copy_to(&self, index: usize, dest: &mut NativeValueStorage, element: usize) {
        let field = &self.fields[index];
        let bytes = field.layout.byte_count();
        debug_assert!(field.offset + bytes <= mem::size_of_val(self.storage.words.as_slice()));
        debug_assert!(element * bytes + bytes <= mem::size_of_val(dest.words.as_slice()));
        // SAFETY: the field is part of the result tuple. Its layout matches
        // one destination element, the index was bounds checked, and the two
        // allocations are disjoint.
        unsafe {
            ptr::copy_nonoverlapping(
                self.storage.as_ptr().add(field.offset),
                dest.as_mut_ptr().add(element * bytes),
                bytes,
            );
        }
    }
}

/// Native storage for independently clocking one instance of a compiled block.
///
/// Supply every input, including reset, when ticking or settling. A tick
/// samples the pre-edge state and advances the registers. Settling samples
/// the current state without an edge. Either operation preserves registers
/// and previously sampled outputs on failure. Output accessors produce owned
/// values that remain valid across later operations.
pub struct PreparedBlockInstance<'block> {
    block: &'block CompiledBlock,
    inputs: Vec<NativeValueStorage>,
    registers: Vec<NativeValueStorage>,
    // Unconditional writes borrow the compiled plan. Only blocks with
    // dynamic controls need per-instance storage for their selected sources.
    sources: Cow<'block, [BlockRegisterSource<'block>]>,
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
    // Present only when the published outputs apply to another identical tick.
    idle_inputs: Option<Vec<IrValue>>,
}

impl CompiledBlock {
    /// Creates a reusable native instance collecting all traces and coverage.
    pub fn prepare_instance(
        &self,
        init: RegisterInit,
    ) -> Result<PreparedBlockInstance<'_>, CompiledBlockError> {
        self.prepare_instance_with_options(init, ExecutionOptions::collect_all())
    }

    /// Creates a reusable native instance with explicit observation options.
    pub fn prepare_instance_with_options(
        &self,
        init: RegisterInit,
        options: ExecutionOptions,
    ) -> Result<PreparedBlockInstance<'_>, CompiledBlockError> {
        let state = self.plan.initial_state(init)?;
        self.instance_from_state(&state, options)
    }

    /// Convert a validated state to native storage without cloning its values.
    pub(super) fn instance_from_state(
        &self,
        state: &BlockState,
        options: ExecutionOptions,
    ) -> Result<PreparedBlockInstance<'_>, CompiledBlockError> {
        let compiler = &self.compiler;
        let (inputs, regs) = compiler.param_layouts().split_at(self.plan.inputs().len());
        let resets = regs
            .iter()
            .zip(self.plan.reset_values())
            .map(|(layout, value)| {
                value
                    .map(|v| NativeValueStorage::from_ir_value(layout, v))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        let NativeValueLayout::Tuple { fields, .. } = compiler.result_layout() else {
            return Err(
                CompilerError::InvalidFunction("block cycle must return a tuple".into()).into(),
            );
        };
        Ok(PreparedBlockInstance {
            block: self,
            inputs: inputs.iter().map(NativeValueStorage::zeroed).collect(),
            registers: self.native_registers(state)?,
            sources: match &self.fixed_writes {
                Some(fixed) => Cow::Borrowed(fixed),
                None => Cow::Owned(vec![BlockRegisterSource::Hold; regs.len()]),
            },
            resets,
            samples: NativeValueStorage::zeroed(compiler.result_layout()),
            last_samples: NativeValueStorage::zeroed(compiler.result_layout()),
            fields,
            scratch: vec![0; compiler.scratch_byte_count().div_ceil(size_of::<u64>())],
            pointers: Vec::with_capacity(compiler.param_layouts().len()),
            context: ExecutionContext::new_in_execution_order(compiler.metadata(), options),
            has_outputs: false,
            idle_inputs: None,
        })
    }

    /// Convert every register before publishing a new state.
    fn native_registers(
        &self,
        state: &BlockState,
    ) -> Result<Vec<NativeValueStorage>, CompilerError> {
        self.compiler.param_layouts()[self.inputs().len()..]
            .iter()
            .zip(state.values())
            .map(|(layout, value)| NativeValueStorage::from_ir_value(layout, value))
            .collect()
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

    /// Binds a named output once for use with any instance of this compiled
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

impl PreparedBlockInstance<'_> {
    /// Makes combinational outputs available for the supplied inputs and
    /// current registers without advancing the clock. Inputs follow declaration
    /// order. Register writes, assertions, traces and covers are only
    /// observed at clock edges.
    pub fn settle(&mut self, inputs: &[IrValue]) -> Result<(), CompiledBlockError> {
        self.idle_inputs = None;
        self.evaluate(inputs, 0..self.inputs.len())?;
        self.publish_outputs();
        Ok(())
    }

    /// Advances one edge with inputs in the block's declared order.
    pub fn tick(&mut self, inputs: &[IrValue]) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.inputs.len(), true)
    }

    /// Advances one edge in declaration order, masking assertion failures
    /// throughout the block and its callees. Callers that mask assertions
    /// during reset must check the reset signal themselves. Write conflicts,
    /// traces and covers behave as in [`Self::tick`].
    pub fn tick_without_assertions(
        &mut self,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.tick_in_order(inputs, 0..self.inputs.len(), false)
    }

    /// Advances one edge with inputs in the order established by the binding.
    pub fn tick_bound(
        &mut self,
        binding: &BlockInputBinding<'_>,
        inputs: &[IrValue],
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        if !ptr::eq(self.block, binding.block) {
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
        self.pointers.clear();
        self.pointers.extend(
            self.inputs
                .iter()
                .chain(&self.registers)
                .map(NativeValueStorage::as_ptr),
        );
        self.context.clear();
        // SAFETY: argument storage matches the input/register layouts, sample
        // storage matches the result layout, and the u64 scratch slab is
        // aligned for all supported native types. Their allocations are
        // disjoint and live for the entire call.
        unsafe {
            compiler.run_native_with_scratch_and_context(
                &self.pointers,
                self.samples.as_mut_ptr(),
                self.scratch.as_mut_ptr().cast(),
                self.scratch.len() * size_of::<u64>(),
                &mut self.context,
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
        // A caller can switch bindings between ticks. Compare by port,
        // including the number and types of the supplied values.
        if let Some(saved) = &self.idle_inputs
            && order.clone().map(|i| &saved[i]).eq(inputs)
        {
            return Ok(BlockCycleEvents::default());
        }
        self.evaluate(inputs, order.clone())?;
        let mut result = self.context.result();
        if !check_assertions {
            result.assertion_failures.clear();
        }
        let events = self.block.decode_events(result)?;
        let samples = Samples {
            storage: &self.samples,
            fields: self.fields,
        };
        if let Cow::Owned(sources) = &mut self.sources {
            self.block.plan.resolve_writes(
                |index| samples.scalar(index) != 0,
                |reg, source| sources[reg] = source,
            )?;
        }

        // All old-state reads and conflict checks are complete. A disabled
        // write leaves even a large array in place.
        // Repeating an edge must still fire events, including in callees.
        let mut unchanged = self.block.compiler.metadata().event_sites.is_empty();
        for (reg, &source) in self.sources.iter().enumerate() {
            let dest = &mut self.registers[reg];
            match source {
                BlockRegisterSource::Hold => continue,
                BlockRegisterSource::Reset(_) => {
                    unchanged = false;
                    let reset = self.resets[reg].as_ref().expect("prepared reset value");
                    dest.words.copy_from_slice(&reset.words);
                }
                BlockRegisterSource::Sample(index) => {
                    if let Some(write) = self.block.rows.get(index).and_then(Option::as_deref) {
                        // Always commit, even after an earlier register
                        // changed.
                        unchanged &= write.commit(dest, &samples);
                    } else {
                        unchanged = unchanged && samples.unchanged(index, dest);
                        samples.copy_to(index, dest, 0);
                    }
                }
            }
        }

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
        // remains intact until outputs are published or the instance is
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
        let layouts = &self.block.compiler.param_layouts()[self.inputs.len()..];
        let values = self
            .registers
            .iter()
            .zip(layouts)
            .map(|(storage, layout)| storage.to_ir_value(layout))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(self
            .block
            .plan
            .initial_state(RegisterInit::Supplied(values))?)
    }

    /// Restores registers from this compiled block and clears sampled outputs.
    pub fn restore(&mut self, state: &BlockState) -> Result<(), CompiledBlockError> {
        self.block.plan.validate_state(state)?;
        self.registers = self.block.native_registers(state)?;
        self.idle_inputs = None;
        self.has_outputs = false;
        Ok(())
    }
}
