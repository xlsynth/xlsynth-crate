// SPDX-License-Identifier: Apache-2.0

//! Check generated port layouts once. Each tick borrows the current input
//! fields and advances the same continuation used by the IrValue API.

use std::{alloc::Layout, collections::HashMap, marker::PhantomData, ops::Range, ptr};

use super::{
    BlockCycleEvents, BlockTickContinuation, CompiledBlock, CompiledBlockError, ExecutionOptions,
    OutputLayout, RegisterInit,
};
use crate::{CompilerError, NativeValueLayout, bits_bit_count};

/// One simulation with generated, named input and output records.
pub struct NativeBlock<'block, I, O> {
    /// Drives persist until changed, including the physical reset input.
    pub inputs: I,
    state: BlockTickContinuation<'block>,
    padding: Vec<Range<usize>>,
    // Save a drive only when the preceding edge can be reused.
    idle: Option<I>,
    outputs: PhantomData<O>,
}

impl<'block, I: NativeRecord, O: NativeRecord> NativeBlock<'block, I, O> {
    /// Bind inputs in declaration order and outputs by name. Validate the
    /// complete native layouts before any generated code can access them.
    pub fn new(
        block: &'block CompiledBlock,
        init: RegisterInit,
    ) -> Result<Self, CompiledBlockError> {
        let mut padding = Vec::new();
        check_names::<I>(block.inputs(), "input")?;
        let compiler = block.tick_code()?;
        for (field, layout) in I::FIELDS.iter().zip(compiler.param_layouts()) {
            check_field::<I>(field, layout, &mut |gap| padding.push(gap))?;
        }
        let outputs = bind_outputs::<O>(block, compiler.result_layout())?;
        let initial = block.plan.initial_state(init)?;
        let state = block.allocate_state(
            &initial,
            ExecutionOptions::collect_all(),
            compiler,
            Some(outputs),
        )?;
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
    /// Create a new simulation after a failed in-place tick.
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
        let (events, unchanged) = unsafe { self.state.execute_edge(true)? };
        self.idle = if unchanged { Some(self.inputs) } else { None };
        self.state.publish_outputs();
        Ok(events)
    }

    /// Borrow the pre-edge outputs from the last successful tick.
    pub fn outputs(&self) -> Result<&O, CompiledBlockError> {
        self.state.check_valid()?;
        if !self.state.has_outputs {
            return Err(CompilerError::InvalidArgument("no sampled outputs".into()).into());
        }
        // SAFETY: the backing allocation has O's size and alignment. Binding
        // checked every field and the native record contract permits all
        // logical bit patterns. Publication cannot change during this borrow.
        Ok(unsafe { &*self.state.last_samples.base.cast::<O>() })
    }
}

/// Layout supplied by a generated BX record.
///
/// # Safety
/// The record must be `repr(C)` and describe all fields in declaration
/// order with their true byte offsets, array lengths and logical widths.
/// Only padding may lie outside the declared fields. The outer record may
/// have extra alignment. Nested records must use the native tuple size and
/// alignment, including the resulting stride in arrays. Field offsets alone
/// cannot establish the stride. Leaves must be the native AOT bit carriers. All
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

/// Map each public port to its independently checked offset in the generated
/// output record. Private conflict controls never occupy Rust record storage.
fn bind_outputs<O: NativeRecord>(
    block: &CompiledBlock,
    layout: &NativeValueLayout,
) -> Result<OutputLayout, CompilerError> {
    let NativeValueLayout::Tuple { fields, .. } = layout else {
        return Err(CompilerError::InvalidFunction(
            "invalid native output layout".into(),
        ));
    };
    let ports = block.outputs();
    let mut by_name: HashMap<_, _> = O::FIELDS.iter().map(|f| (f.name, f)).collect();
    if O::FIELDS.len() != ports.len() || by_name.len() != ports.len() || fields.len() < ports.len()
    {
        return Err(CompilerError::InvalidArgument(
            "incompatible output fields".into(),
        ));
    }
    let mut offsets = Vec::with_capacity(ports.len());
    for (port, sample) in ports.iter().zip(fields) {
        let field = by_name.remove(port.name.as_str()).ok_or_else(|| {
            CompilerError::InvalidArgument(format!("missing output field '{}'", port.name))
        })?;
        check_field::<O>(field, &sample.layout, &mut |_| {})?;
        offsets.push(field.offset);
    }
    Ok(OutputLayout {
        layout: Layout::new::<O>(),
        offsets,
    })
}

/// Validate the bounds, alignment and recursive layout of one named port.
fn check_field<T: NativeRecord>(
    field: &NativeField,
    layout: &NativeValueLayout,
    on_padding: &mut impl FnMut(Range<usize>),
) -> Result<(), CompilerError> {
    if field
        .offset
        .checked_add(layout.byte_count())
        .is_none_or(|end| end > size_of::<T>())
        || align_of::<T>() < layout.alignment()
        || !field.offset.is_multiple_of(layout.alignment())
    {
        return Err(mismatch(field));
    }
    check_layout(&field.ty, layout, field.offset, on_padding).map_err(|_| mismatch(field))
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
