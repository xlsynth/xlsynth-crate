// SPDX-License-Identifier: Apache-2.0

//! Native tuples have C padding. Packed lanes have none and put the first
//! field at the high end. Only touch actual fields when crossing that boundary.

use std::{mem, ptr, slice};

use bitvec::prelude::{BitSlice, Lsb0};
use bitvec::view::BitView;

use crate::{CompilerError, NativeTupleFieldLayout, NativeValueLayout, bits_bit_count};

/// The meaningful bits of a flat port, indexed from the least significant end.
pub type PortBits = BitSlice<u8, Lsb0>;

/// A flat record generated from the same native carriers as the AOT compiler.
///
/// # Safety
///
/// Implementors must be `#[repr(C)]` records containing only canonical native
/// bits carriers, in declaration order. Each pair in `FIELDS` must give the
/// byte offset and logical bit width of one such field. Every field must
/// accept every bit pattern of its logical width, be zero by default and
/// keep the unused high bits of its carrier zero. No field may have padding
/// inside the carrier. Padding *between* fields is allowed.
pub unsafe trait NativeTuple: Copy + Default {
    /// Byte offsets in native storage and widths in packed storage.
    const FIELDS: &'static [(usize, usize)];

    /// Decode one packed lane without materializing the rest of the bus.
    fn read_lane(bus: &PortBits, lane: usize) -> Result<Self, CompilerError> {
        let mut result = Self::default();
        let mut end = lane_end::<Self>(bus, lane)?;
        for &(offset, width) in Self::FIELDS {
            // SAFETY: the trait guarantees initialized, nonoverlapping field
            // storage and all logical bit patterns are valid. Skip C padding.
            let field = unsafe {
                slice::from_raw_parts_mut(
                    ptr::from_mut(&mut result).cast::<u8>().add(offset),
                    width.div_ceil(8),
                )
            };
            field.view_bits_mut::<Lsb0>()[..width].copy_from_bitslice(&bus[end - width..end]);
            end -= width;
        }
        Ok(result)
    }

    /// Replace one lane in place, preserving neighboring lanes even when
    /// their first or last byte is shared.
    fn write_lane(&self, bus: &mut PortBits, lane: usize) -> Result<(), CompilerError> {
        let mut end = lane_end::<Self>(bus, lane)?;
        for &(offset, width) in Self::FIELDS {
            // SAFETY: only read the initialized bytes of this field, never
            // the padding between fields.
            let field = unsafe {
                slice::from_raw_parts(
                    ptr::from_ref(self).cast::<u8>().add(offset),
                    width.div_ceil(8),
                )
            };
            bus[end - width..end].copy_from_bitslice(&field.view_bits::<Lsb0>()[..width]);
            end -= width;
        }
        Ok(())
    }
}

/// Find the most significant end of a lane before touching any bits.
fn lane_end<T: NativeTuple>(bus: &PortBits, lane: usize) -> Result<usize, CompilerError> {
    let width = T::FIELDS.iter().map(|&(_, width)| width).sum::<usize>();
    if cfg!(target_endian = "big") {
        return Err(CompilerError::UnsupportedType(
            "packed ports require little endian".into(),
        ));
    }
    if width == 0 || !bus.len().is_multiple_of(width) || lane >= bus.len() / width {
        return Err(CompilerError::InvalidArgument(format!(
            "invalid lane {lane} of width {width} on a {}-bit bus",
            bus.len()
        )));
    }
    Ok((lane + 1) * width)
}

/// A size check alone would accept, for example, a u3 field in place of u7.
pub(super) fn check_tuple<T: NativeTuple>(
    layout: &NativeValueLayout,
) -> Result<&[NativeTupleFieldLayout], CompilerError> {
    if let NativeValueLayout::Tuple {
        fields,
        byte_count,
        alignment,
    } = layout
        && mem::size_of::<T>() == *byte_count
        && mem::align_of::<T>() == *alignment
        && T::FIELDS.len() == fields.len()
        && T::FIELDS
            .iter()
            .zip(fields)
            .all(|(&(offset, width), field)| {
                field.offset == offset && bits_bit_count(&field.layout).ok() == Some(width)
            })
    {
        return Ok(fields);
    }
    Err(CompilerError::InvalidArgument(format!(
        "{} does not match port layout {layout:?}",
        std::any::type_name::<T>()
    )))
}

/// Bit slices exclude high padding, so ordinary writes preserve canonical
/// inputs.
pub(super) fn port_width(layout: &NativeValueLayout) -> Result<usize, CompilerError> {
    if cfg!(target_endian = "big") {
        return Err(CompilerError::UnsupportedType(
            "packed ports require little endian".into(),
        ));
    }
    bits_bit_count(layout)
        .map_err(|_| CompilerError::InvalidArgument("expected a bits port".into()))
}
