// SPDX-License-Identifier: Apache-2.0

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Reply {
    pub valid: ::xlsynth_pir_compiler_runtime::Bool,
    pub tag: ::xlsynth_pir_compiler_runtime::UnsignedBitsInU8<3>,
    pub delta: ::xlsynth_pir_compiler_runtime::SignedBitsInU8<5>,
    pub payload: ::xlsynth_pir_compiler_runtime::UnsignedWideBits<67, 2>,
}

// SAFETY: each field is the native AOT carrier for its declared width.
// The compiler supplies byte offsets, including any C padding.
unsafe impl ::xlsynth_pir_compiler::block::NativeTuple for Reply {
    const FIELDS: &'static [(usize, usize)] = &[
        (::core::mem::offset_of!(Self, valid), 1),
        (::core::mem::offset_of!(Self, tag), 3),
        (::core::mem::offset_of!(Self, delta), 5),
        (::core::mem::offset_of!(Self, payload), 67),
    ];
}
