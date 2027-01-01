// SPDX-License-Identifier: Apache-2.0

//! The logical and physical views of a compiled PIR call.
//!
//! A callee looks up a parameter, port or register by its PIR index. A
//! caller walks the native arguments and returns in signature order. The
//! builders construct both views together, before emitting any Cranelift IR.

mod in_place_call;
mod lowering;
mod plan;
#[cfg(test)]
mod tests;
mod verify;

use crate::{NativeValueLayout, ScalarLayout};
pub(super) use in_place_call::InPlaceCall;
pub(super) use lowering::EntryBuffers;
pub(super) use plan::CallAbiBuilder;

/// A compiled function or block. Neither descriptor borrows the source graph.
pub(super) enum CallAbi {
    Function(FunctionCallAbi),
    Block(BlockCallAbi),
}

/// Storage layouts for marshalling one call's parameter list and result.
/// A block's parameters include any state banks and its result packs ports.
pub(super) struct CallLayouts {
    pub params: Vec<NativeValueLayout>,
    pub result: NativeValueLayout,
}

/// Parameter locations in PIR declaration order and the single function result.
/// A tuple-valued function still has one result.
pub(super) struct FunctionCallAbi {
    pub native: NativeCallAbi,
    pub layouts: CallLayouts,
    pub parameters: Vec<InputLocation>,
    pub result: OutputLocation,
}

/// Port locations in declaration order and state in elaborated snapshot order.
pub(super) struct BlockCallAbi {
    pub native: NativeCallAbi,
    pub layouts: CallLayouts,
    pub input_ports: Vec<InputLocation>,
    pub output_ports: Vec<OutputLocation>,
    pub registers: Vec<RegisterStorage>,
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

/// Destination of a function result or output port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputLocation {
    NativeReturnValue(usize),
    ByPointer(ArgumentId),
    BufferOffset { argument: ArgumentId, offset: usize },
}

/// A register occupies either the same offset in separate current and next
/// banks or a single writable location used for terminal stores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RegisterStorage {
    Separate {
        current: InputLocation,
        next: ArgumentId,
        offset: usize,
    },
    InPlace {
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
    /// A direct call consumes this uniquely writable, initialized argument
    /// and returns its result in the same storage.
    InPlaceBuffer {
        source: InputSource,
        destination: OutputDestination,
        requirements: BufferRequirements,
    },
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

/// One buffer (writable only for in-place state) passed directly or through an
/// input table.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum InputBuffer {
    Value {
        source: InputSource,
        requirements: BufferRequirements,
    },
    CurrentState(RegisterBufferLayout),
    InPlace(RegisterBufferLayout),
}

/// One port in the packed block output buffer.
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
    pub fn layouts(&self) -> &CallLayouts {
        match self {
            Self::Function(f) => &f.layouts,
            Self::Block(b) => &b.layouts,
        }
    }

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
                | RegisterStorage::InPlace { current, offset } => (current, offset),
            },
        }
    }

    /// Which input must be provided in the result buffer, if any.
    pub fn in_place_input(&self) -> Option<usize> {
        let result = match self {
            Self::Function(f) => f.result,
            Self::Block(b) => *b.output_ports.first()?,
        };
        let OutputLocation::ByPointer(id) = result else {
            return None;
        };
        match self.native().arguments[id.0] {
            NativeArgument::InPlaceBuffer { source, .. } => Some(source.operand()),
            _ => None,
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

impl NativeArgument {
    fn is_output(&self) -> bool {
        matches!(
            self,
            Self::OutputBuffer { .. }
                | Self::PackedOutputBuffer { .. }
                | Self::InPlaceBuffer { .. }
        )
    }
}

impl NativeCallAbi {
    /// All external entries receive scratch, even when the slab is empty.
    pub fn entry_scratch(&self) -> BufferRequirements {
        self.arguments
            .iter()
            .find_map(|arg| match arg {
                NativeArgument::Scratch(requirements) => Some(*requirements),
                _ => None,
            })
            .expect("entry always receives scratch")
    }

    pub fn uses_pointer_table(&self) -> bool {
        matches!(self.arguments.first(), Some(NativeArgument::InputTable(_)))
    }

    pub fn next_state(&self) -> Option<&RegisterBufferLayout> {
        self.arguments.iter().find_map(|arg| match arg {
            NativeArgument::NextState(bank) => Some(bank),
            _ => None,
        })
    }

    pub fn takes_event_base(&self) -> bool {
        matches!(self.arguments.last(), Some(NativeArgument::EventBase))
    }
}
