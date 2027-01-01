// SPDX-License-Identifier: Apache-2.0

//! Check generated port layouts once. Each tick borrows the current input
//! fields and advances the same continuation used by the IrValue API.

use std::{marker::PhantomData, mem::size_of_val, ops::Range, ptr};

use super::{
    BlockContinuation, BlockCycleEvents, BlockState, CompiledBlock, CompiledBlockError, Evaluation,
    ExecutionOptions, RegisterInit,
};
use crate::{CompilerError, NativeValueLayout, bits_bit_count};

/// One simulation with generated, named input and output records.
pub struct NativeBlock<'block, I, O> {
    /// Drives persist until changed, including the physical reset input.
    pub inputs: I,
    state: BlockContinuation<'block>,
    padding: Vec<Range<usize>>,
    // Save a drive only when the preceding edge can be reused.
    idle: Option<I>,
    outputs: PhantomData<O>,
}

impl<'block, I: NativeRecord, O: NativeRecord> NativeBlock<'block, I, O> {
    /// Check the data port names, order and recursive layouts before ticking.
    pub fn new(
        block: &'block CompiledBlock,
        init: RegisterInit,
    ) -> Result<Self, CompiledBlockError> {
        let mut padding = Vec::new();
        check_names::<I>(block.inputs(), "input")?;
        for (field, layout) in I::FIELDS.iter().zip(block.compiler.param_layouts()) {
            if field
                .offset
                .checked_add(layout.byte_count())
                .is_none_or(|end| end > size_of::<I>())
                || align_of::<I>() < layout.alignment()
                || !field.offset.is_multiple_of(layout.alignment())
            {
                return Err(mismatch(field).into());
            }
            check_layout(&field.ty, layout, field.offset, &mut |gap| {
                padding.push(gap)
            })
            .map_err(|_| mismatch(field))?;
        }

        let initial = block.plan.initial_state(init)?;
        let state = block.native_continuation(&initial, ExecutionOptions::collect_all())?;

        // The sample tuple contains exactly the public output fields.
        check_names::<O>(block.outputs(), "output")?;
        if size_of::<O>() > size_of_val(&state.last_samples.words[..])
            || align_of::<O>() > align_of::<u64>()
            || O::FIELDS.len() > state.fields.len()
        {
            return Err(
                CompilerError::InvalidArgument("incompatible output storage".into()).into(),
            );
        }
        for (field, sample) in O::FIELDS.iter().zip(state.fields) {
            if field.offset != sample.offset {
                return Err(mismatch(field).into());
            }
            check_layout(&field.ty, &sample.layout, 0, &mut |_| {}).map_err(|_| mismatch(field))?;
        }
        Ok(Self {
            inputs: I::default(),
            state,
            padding,
            idle: None,
            outputs: PhantomData,
        })
    }

    /// Sample outputs and commit one edge. Identical inputs can reuse the
    /// preceding sample only when no register, memory or event changed.
    pub fn tick(&mut self) -> Result<BlockCycleEvents, CompiledBlockError> {
        self.state.check_valid()?;
        if self.idle.as_ref() == Some(&self.inputs) {
            return Ok(BlockCycleEvents::default());
        }
        // The JIT can copy a whole tuple into a register. Idle detection
        // compares register words, so initialize the gaps Rust may leave
        // between fields and at the end of each array element.
        let base = ptr::from_mut(&mut self.inputs).cast::<u8>();
        for gap in &self.padding {
            // SAFETY: binding checked these ranges are padding inside I.
            unsafe { base.add(gap.start).write_bytes(0, gap.len()) };
        }
        // Refresh the borrows each tick: the caller can move the simulation.
        for (arg, field) in self.state.pointers.iter_mut().zip(I::FIELDS) {
            *arg = base.wrapping_add(field.offset);
        }
        // SAFETY: new checked each port's shape and alignment. The drives
        // are disjoint from state and remain in place throughout the call.
        unsafe { self.state.evaluate_native(Evaluation::Tick)? };
        let (events, unchanged) = self.state.finish_tick(true)?;
        self.idle = if unchanged { Some(self.inputs) } else { None };
        self.state.publish_outputs();
        Ok(events)
    }

    /// Save a copy of the committed registers for later restoration.
    pub fn snapshot(&self) -> Result<BlockState, CompiledBlockError> {
        self.state.snapshot()
    }

    /// Restore a snapshot after a failed tick and discard any cached output.
    pub fn restore(&mut self, state: &BlockState) -> Result<(), CompiledBlockError> {
        self.state.restore(state)?;
        self.idle = None;
        Ok(())
    }

    /// Borrow the pre-edge outputs from the last successful tick.
    pub fn outputs(&self) -> Result<&O, CompiledBlockError> {
        if !self.state.has_outputs {
            return Err(CompilerError::InvalidArgument("no sampled outputs".into()).into());
        }
        // SAFETY: new checked every output offset and nested field.
        // Native carriers align to at most u64. The sample stays live
        // and cannot be overwritten while this borrow exists.
        Ok(unsafe { &*self.state.last_samples.as_ptr().cast::<O>() })
    }
}

/// Layout supplied by a generated BX record.
///
/// # Safety
/// The record must be `repr(C)` and describe all fields in declaration
/// order with their true byte offsets, array lengths and logical widths.
/// Only padding may lie outside the declared fields. Nested records must
/// obey the same rules. Leaves must be the native AOT bit carriers. All
/// logical bit patterns must be valid and equality must compare all bits
/// of each field, ignoring padding.
pub unsafe trait NativeRecord: Copy + Default + Eq {
    const FIELDS: &'static [NativeField];
}

/// A generated field's source name, C byte offset and logical type.
pub struct NativeField {
    pub name: &'static str,
    pub offset: usize,
    pub ty: NativeType,
}

/// BX data types supported at a native block boundary.
pub enum NativeType {
    Bits(usize),
    Array(&'static NativeType, usize),
    Record(&'static [NativeField]),
}

fn check_names<T: NativeRecord>(
    ports: &[xlsynth_pir::block_eval::BlockEvalField],
    direction: &str,
) -> Result<(), CompilerError> {
    if T::FIELDS
        .iter()
        .map(|f| f.name)
        .ne(ports.iter().map(|p| p.name.as_str()))
    {
        return Err(CompilerError::InvalidArgument(format!(
            "{} does not match the block's {direction} ports: expected {:?}, got {:?}",
            std::any::type_name::<T>(),
            ports.iter().map(|p| &p.name).collect::<Vec<_>>(),
            T::FIELDS.iter().map(|f| f.name).collect::<Vec<_>>(),
        )));
    }
    Ok(())
}

fn mismatch(field: &NativeField) -> CompilerError {
    CompilerError::InvalidArgument(format!("native layout mismatch for port '{}'", field.name))
}

/// Verify the logical shape and report holes inside each native tuple.
/// IR retains field order and widths but not nested field names.
fn check_layout(
    ty: &NativeType,
    layout: &NativeValueLayout,
    base: usize,
    on_padding: &mut impl FnMut(Range<usize>),
) -> Result<(), ()> {
    match (ty, layout) {
        (NativeType::Bits(width), _) if bits_bit_count(layout).ok() == Some(*width) => {}
        (
            NativeType::Record(record),
            NativeValueLayout::Tuple {
                fields, byte_count, ..
            },
        ) if record.len() == fields.len() => {
            let mut end = 0;
            for (field, slot) in record.iter().zip(fields) {
                if field.offset != slot.offset {
                    return Err(());
                }
                if end < slot.offset {
                    on_padding(base + end..base + slot.offset);
                }
                check_layout(&field.ty, &slot.layout, base + slot.offset, on_padding)?;
                end = slot.offset + slot.layout.byte_count();
            }
            if end < *byte_count {
                on_padding(base + end..base + *byte_count);
            }
        }
        (
            NativeType::Array(item, len),
            NativeValueLayout::Array {
                element,
                element_count,
            },
        ) if len == element_count => {
            for index in 0..*len {
                check_layout(
                    item,
                    element,
                    base + index * element.byte_count(),
                    on_padding,
                )?;
            }
        }
        _ => return Err(()),
    }
    Ok(())
}
