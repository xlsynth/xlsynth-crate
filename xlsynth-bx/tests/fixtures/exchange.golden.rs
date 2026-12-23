// SPDX-License-Identifier: Apache-2.0

use ::xlsynth_pir_compiler::block::{NativeField, NativeRecord, NativeType};

pub type Simulation<'a> = ::xlsynth_pir_compiler::block::NativeBlock<'a, BlockInputs, BlockOutputs>;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub tag: ::xlsynth_pir_compiler_runtime::UnsignedBitsInU8<3>,
    pub delta: ::xlsynth_pir_compiler_runtime::SignedBitsInU8<5>,
    pub payload: ::xlsynth_pir_compiler_runtime::UnsignedWideBits<67, 2>,
    pub bits63: ::xlsynth_pir_compiler_runtime::SignedBitsInU64<63>,
    pub bits64: ::xlsynth_pir_compiler_runtime::UnsignedBitsInU64<64>,
    pub bits65: ::xlsynth_pir_compiler_runtime::UnsignedWideBits<65, 2>,
    pub bits127: ::xlsynth_pir_compiler_runtime::SignedWideBits<127, 2>,
    pub bits128: ::xlsynth_pir_compiler_runtime::UnsignedWideBits<128, 2>,
    pub bits129: ::xlsynth_pir_compiler_runtime::SignedWideBits<129, 3>,
    pub last: ::xlsynth_pir_compiler_runtime::Bool,
}
impl Request {
    /// Constructs a value whose DSLX/PIR data bits are all zero.
    pub fn all_zeros() -> Self {
        Self {
            tag: <::xlsynth_pir_compiler_runtime::UnsignedBitsInU8<3> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            delta: <::xlsynth_pir_compiler_runtime::SignedBitsInU8<5> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            payload: <::xlsynth_pir_compiler_runtime::UnsignedWideBits<67, 2> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bits63: <::xlsynth_pir_compiler_runtime::SignedBitsInU64<63> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bits64: <::xlsynth_pir_compiler_runtime::UnsignedBitsInU64<64> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bits65: <::xlsynth_pir_compiler_runtime::UnsignedWideBits<65, 2> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bits127: <::xlsynth_pir_compiler_runtime::SignedWideBits<127, 2> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bits128: <::xlsynth_pir_compiler_runtime::UnsignedWideBits<128, 2> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bits129: <::xlsynth_pir_compiler_runtime::SignedWideBits<129, 3> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            last: <::xlsynth_pir_compiler_runtime::Bool as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
        }
    }
}
impl ::xlsynth_pir_compiler_runtime::AllZeros for Request {
    fn all_zeros() -> Self {
        Request::all_zeros()
    }
}

impl ::core::default::Default for Request {
    fn default() -> Self { Self::all_zeros() }
}

// SAFETY: fields and layout come from the same checked types. Leaves
// use native AOT carriers and Rust supplies the actual C offsets.
unsafe impl NativeRecord for Request {
    const FIELDS: &'static [NativeField] = &[
        NativeField { name: "tag", offset: ::core::mem::offset_of!(Self, tag), ty: NativeType::Bits(3) },
        NativeField { name: "delta", offset: ::core::mem::offset_of!(Self, delta), ty: NativeType::Bits(5) },
        NativeField { name: "payload", offset: ::core::mem::offset_of!(Self, payload), ty: NativeType::Bits(67) },
        NativeField { name: "bits63", offset: ::core::mem::offset_of!(Self, bits63), ty: NativeType::Bits(63) },
        NativeField { name: "bits64", offset: ::core::mem::offset_of!(Self, bits64), ty: NativeType::Bits(64) },
        NativeField { name: "bits65", offset: ::core::mem::offset_of!(Self, bits65), ty: NativeType::Bits(65) },
        NativeField { name: "bits127", offset: ::core::mem::offset_of!(Self, bits127), ty: NativeType::Bits(127) },
        NativeField { name: "bits128", offset: ::core::mem::offset_of!(Self, bits128), ty: NativeType::Bits(128) },
        NativeField { name: "bits129", offset: ::core::mem::offset_of!(Self, bits129), ty: NativeType::Bits(129) },
        NativeField { name: "last", offset: ::core::mem::offset_of!(Self, last), ty: NativeType::Bits(1) },
    ];
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bus {
    pub valid: ::xlsynth_pir_compiler_runtime::UnsignedBitsInU8<2>,
    pub requests: [Request; 2],
}
impl Bus {
    /// Constructs a value whose DSLX/PIR data bits are all zero.
    pub fn all_zeros() -> Self {
        Self {
            valid: <::xlsynth_pir_compiler_runtime::UnsignedBitsInU8<2> as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            requests: <[Request; 2] as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
        }
    }
}
impl ::xlsynth_pir_compiler_runtime::AllZeros for Bus {
    fn all_zeros() -> Self {
        Bus::all_zeros()
    }
}

impl ::core::default::Default for Bus {
    fn default() -> Self { Self::all_zeros() }
}

// SAFETY: fields and layout come from the same checked types. Leaves
// use native AOT carriers and Rust supplies the actual C offsets.
unsafe impl NativeRecord for Bus {
    const FIELDS: &'static [NativeField] = &[
        NativeField { name: "valid", offset: ::core::mem::offset_of!(Self, valid), ty: NativeType::Bits(2) },
        NativeField { name: "requests", offset: ::core::mem::offset_of!(Self, requests), ty: NativeType::Array(&NativeType::Record(Request::FIELDS), 2) },
    ];
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockInputs {
    pub rst: ::xlsynth_pir_compiler_runtime::Bool,
    pub bus: Bus,
}
impl BlockInputs {
    /// Constructs a value whose DSLX/PIR data bits are all zero.
    pub fn all_zeros() -> Self {
        Self {
            rst: <::xlsynth_pir_compiler_runtime::Bool as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            bus: <Bus as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
        }
    }
}
impl ::xlsynth_pir_compiler_runtime::AllZeros for BlockInputs {
    fn all_zeros() -> Self {
        BlockInputs::all_zeros()
    }
}

impl ::core::default::Default for BlockInputs {
    fn default() -> Self { Self::all_zeros() }
}

// SAFETY: fields and layout come from the same checked types. Leaves
// use native AOT carriers and Rust supplies the actual C offsets.
unsafe impl NativeRecord for BlockInputs {
    const FIELDS: &'static [NativeField] = &[
        NativeField { name: "rst", offset: ::core::mem::offset_of!(Self, rst), ty: NativeType::Bits(1) },
        NativeField { name: "bus", offset: ::core::mem::offset_of!(Self, bus), ty: NativeType::Record(Bus::FIELDS) },
    ];
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockOutputs {
    pub selected: Request,
    pub previous: Bus,
}
impl BlockOutputs {
    /// Constructs a value whose DSLX/PIR data bits are all zero.
    pub fn all_zeros() -> Self {
        Self {
            selected: <Request as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
            previous: <Bus as ::xlsynth_pir_compiler_runtime::AllZeros>::all_zeros(),
        }
    }
}
impl ::xlsynth_pir_compiler_runtime::AllZeros for BlockOutputs {
    fn all_zeros() -> Self {
        BlockOutputs::all_zeros()
    }
}

impl ::core::default::Default for BlockOutputs {
    fn default() -> Self { Self::all_zeros() }
}

// SAFETY: fields and layout come from the same checked types. Leaves
// use native AOT carriers and Rust supplies the actual C offsets.
unsafe impl NativeRecord for BlockOutputs {
    const FIELDS: &'static [NativeField] = &[
        NativeField { name: "selected", offset: ::core::mem::offset_of!(Self, selected), ty: NativeType::Record(Request::FIELDS) },
        NativeField { name: "previous", offset: ::core::mem::offset_of!(Self, previous), ty: NativeType::Record(Bus::FIELDS) },
    ];
}
