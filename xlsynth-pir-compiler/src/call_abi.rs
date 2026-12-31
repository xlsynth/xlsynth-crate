// SPDX-License-Identifier: Apache-2.0

//! The logical and physical views of a compiled PIR call.
//!
//! A callee looks up a parameter, port or register by its PIR index. A
//! caller walks the native arguments and returns in signature order. The
//! builders construct both views together, before emitting any Cranelift IR.

mod lowering;
mod plan;
#[cfg(test)]
mod tests;
mod verify;

use crate::{NativeValueLayout, ScalarLayout};
pub(super) use lowering::EntryBuffers;
pub(super) use plan::CallAbiBuilder;

/// A compiled function or block. Neither descriptor borrows the source graph.
pub(super) enum CallAbi {
    Function(FunctionCallAbi),
    Block(BlockCallAbi),
}

/// Parameter locations in PIR declaration order and the single function result.
/// A tuple-valued function still has one result.
pub(super) struct FunctionCallAbi {
    pub native: NativeCallAbi,
    pub parameters: Vec<InputLocation>,
    pub result: OutputLocation,
}

/// Port locations in declaration order and state in elaborated snapshot order.
pub(super) struct BlockCallAbi {
    pub native: NativeCallAbi,
    pub input_ports: Vec<InputLocation>,
    pub output_ports: Vec<OutputLocation>,
    pub registers: Vec<RegisterStorage>,
    /// Private results used to validate writes and commit deferred RAM updates.
    pub write_samples: Vec<OutputLocation>,
}

/// Index into the full native argument list, including implicit arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ArgumentId(pub usize);

/// Source of a parameter, port or packed input bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputLocation {
    ByValue(ArgumentId),
    ByPointer(ArgumentId),
    PointerTableEntry { argument: ArgumentId, index: usize },
}

/// Destination of a function result, output port or private write sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputLocation {
    NativeReturnValue(usize),
    ByPointer(ArgumentId),
    BufferOffset { argument: ArgumentId, offset: usize },
}

/// Registers share an offset in two banks. Deferred RAM is read in native
/// code and updated by the runtime after the edge has been validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RegisterStorage {
    Separate {
        current: InputLocation,
        next: ArgumentId,
        offset: usize,
    },
    DeferredRam {
        current: InputLocation,
        offset: usize,
    },
}

/// Physical signature, with each argument and return in native order.
#[derive(Default)]
pub(super) struct NativeCallAbi {
    pub arguments: Vec<NativeArgument>,
    pub returns: Vec<NativeReturn>,
}

/// An argument's physical representation and its role at a call site.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum NativeArgument {
    Scalar {
        source: InputSource,
        layout: ScalarLayout,
    },
    InputBuffer(InputBuffer),
    InputTable(Vec<InputBuffer>),
    OutputBuffer {
        destination: OutputDestination,
        requirements: BufferRequirements,
    },
    PackedOutputBuffer {
        requirements: BufferRequirements,
        fields: Vec<OutputField>,
    },
    Scratch(BufferRequirements),
    Context,
    NextState(RegisterBufferLayout),
    /// First event site for this elaborated block instance.
    EventBase,
}

/// A scalar produced directly by the native call.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct NativeReturn {
    pub destination: OutputDestination,
    pub layout: ScalarLayout,
}

/// PIR value supplied by an ordinary data argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputSource {
    FunctionArgument(usize),
    InputPort(usize),
}

/// PIR value produced by a native return or by a store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputDestination {
    FunctionResult,
    OutputPort(usize),
    WriteSample(usize),
}

/// Minimum accessible size and required base alignment in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BufferRequirements {
    pub byte_count: usize,
    pub alignment: usize,
}

impl From<&NativeValueLayout> for BufferRequirements {
    fn from(layout: &NativeValueLayout) -> Self {
        Self {
            byte_count: layout.byte_count(),
            alignment: layout.alignment(),
        }
    }
}

/// One read-only buffer passed directly or through an input table.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum InputBuffer {
    Value {
        source: InputSource,
        requirements: BufferRequirements,
    },
    CurrentState(RegisterBufferLayout),
    DeferredRam(RegisterBufferLayout),
}

/// One port or private write sample in the packed block output buffer.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct OutputField {
    pub destination: OutputDestination,
    pub offset: usize,
}

/// Register membership and offsets within a packed state buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RegisterBufferLayout {
    pub requirements: BufferRequirements,
    pub fields: Vec<RegisterField>,
}

/// One register in elaborated snapshot order, at a byte offset in its bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RegisterField {
    pub register_index: usize,
    pub offset: usize,
}

impl CallAbi {
    pub fn native(&self) -> &NativeCallAbi {
        match self {
            Self::Function(f) => &f.native,
            Self::Block(b) => &b.native,
        }
    }

    /// Split the graph's input-port prefix from its register reads.
    pub fn source(&self, index: usize) -> (InputLocation, usize) {
        match self {
            Self::Function(f) => (f.parameters[index], 0),
            Self::Block(b) if index < b.input_ports.len() => (b.input_ports[index], 0),
            Self::Block(b) => match b.registers[index - b.input_ports.len()] {
                RegisterStorage::Separate {
                    current, offset, ..
                }
                | RegisterStorage::DeferredRam { current, offset } => (current, offset),
            },
        }
    }

    /// A state-only direct block has neither a return value nor a result
    /// buffer.
    pub fn uses_result_buffer(&self) -> bool {
        match self {
            Self::Function(f) => matches!(f.result, OutputLocation::ByPointer(_)),
            Self::Block(b) => b.native.arguments.iter().any(NativeArgument::is_output),
        }
    }
}

impl BlockCallAbi {
    /// The lowered results start with all data ports, followed by write
    /// samples.
    pub fn result(&self, index: usize) -> OutputLocation {
        self.output_ports
            .get(index)
            .copied()
            .unwrap_or_else(|| self.write_samples[index - self.output_ports.len()])
    }
}

impl NativeArgument {
    fn is_output(&self) -> bool {
        matches!(
            self,
            Self::OutputBuffer { .. } | Self::PackedOutputBuffer { .. }
        )
    }
}

impl NativeCallAbi {
    pub fn uses_pointer_table(&self) -> bool {
        matches!(self.arguments.first(), Some(NativeArgument::InputTable(_)))
    }

    pub fn takes_next_state(&self) -> bool {
        self.arguments
            .iter()
            .any(|arg| matches!(arg, NativeArgument::NextState(_)))
    }

    pub fn takes_event_base(&self) -> bool {
        matches!(self.arguments.last(), Some(NativeArgument::EventBase))
    }
}
