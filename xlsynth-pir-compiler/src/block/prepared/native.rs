// SPDX-License-Identifier: Apache-2.0

//! A generated input record owns the drives. Bind its fields to the JIT
//! once, then advance the same continuation used by the IrValue API.

use std::{marker::PhantomData, mem::size_of_val, ops::Range, ptr};

use super::{BlockContinuation, BlockCycleEvents, CompiledBlock, CompiledBlockError, RegisterInit};
use crate::{CompilerError, NativeValueLayout, bits_bit_count};

/// One simulation with generated, named input and output records.
pub struct NativeBlock<'block, I, O> {
    /// Drives persist until changed, including the physical reset input.
    pub inputs: I,
    state: BlockContinuation<'block>,
    copies: Vec<InputCopy>,
    idle: Option<I>,
    outputs: PhantomData<O>,
}

impl<'block, I: NativeRecord, O: NativeRecord> NativeBlock<'block, I, O> {
    /// Check the data port names, order and recursive layouts before ticking.
    pub fn new(
        block: &'block CompiledBlock,
        init: RegisterInit,
    ) -> Result<Self, CompiledBlockError> {
        let state = block.new_continuation(init)?;
        let mut copies: Vec<InputCopy> = Vec::new();
        check_names::<I>(block.inputs(), "input")?;
        for (index, (field, layout)) in I::FIELDS
            .iter()
            .zip(block.compiler.param_layouts())
            .enumerate()
        {
            if field.offset + layout.byte_count() > size_of::<I>() {
                return Err(mismatch(field).into());
            }
            check_layout(&field.ty, layout, 0, &mut |range| {
                // Coalesce adjacent fields, but never copy Rust padding.
                if let Some(last) = copies.last_mut()
                    && last.port == index
                    && last.range.end == range.start
                {
                    last.range.end = range.end;
                } else {
                    copies.push(InputCopy {
                        port: index,
                        base: field.offset,
                        range,
                    });
                }
            })
            .map_err(|_| mismatch(field))?;
        }

        // Public outputs are the prefix of the sample tuple. Register
        // updates and event controls following them are not exposed.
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
            copies,
            idle: None,
            outputs: PhantomData,
        })
    }

    /// Sample outputs and commit one edge. Identical inputs can reuse the
    /// preceding sample only when no register, memory or event changed.
    pub fn tick_native(&mut self) -> Result<BlockCycleEvents, CompiledBlockError> {
        if self.idle.as_ref() == Some(&self.inputs) {
            return Ok(BlockCycleEvents::default());
        }
        let src = ptr::from_ref(&self.inputs).cast::<u8>();
        for copy in &self.copies {
            let dst = self.state.inputs[copy.port].as_mut_ptr();
            // SAFETY: binding checked the layouts. Each range covers only
            // initialized fields, never the padding in a Rust record.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.add(copy.base + copy.range.start),
                    dst.add(copy.range.start),
                    copy.range.len(),
                );
            }
        }
        for (arg, input) in self.state.pointers.iter_mut().zip(&self.state.inputs) {
            *arg = input.as_ptr();
        }
        self.state.evaluate_native()?;
        let (events, unchanged) = self.state.apply_edge(true)?;
        self.idle = if unchanged { Some(self.inputs) } else { None };
        self.state.publish_outputs();
        Ok(events)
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
/// Leaves must be the corresponding native AOT bit carriers. All logical
/// bit patterns must be valid and equality must compare all data bits.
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

struct InputCopy {
    port: usize,
    base: usize,
    range: Range<usize>,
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

/// Check nested widths, array lengths, and tuple offsets. Only leaves
/// contribute data bytes. IR tuples do not carry nested field names.
fn check_layout(
    ty: &NativeType,
    layout: &NativeValueLayout,
    base: usize,
    on_bits: &mut impl FnMut(Range<usize>),
) -> Result<(), ()> {
    match (ty, layout) {
        (NativeType::Bits(width), _) if bits_bit_count(layout).ok() == Some(*width) => {
            on_bits(base..base + layout.byte_count());
        }
        (NativeType::Record(record), NativeValueLayout::Tuple { fields, .. })
            if record.len() == fields.len() =>
        {
            for (field, slot) in record.iter().zip(fields) {
                if field.offset != slot.offset {
                    return Err(());
                }
                check_layout(&field.ty, &slot.layout, base + slot.offset, on_bits)?;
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
                check_layout(item, element, base + index * element.byte_count(), on_bits)?;
            }
        }
        _ => return Err(()),
    }
    Ok(())
}
