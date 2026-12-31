// SPDX-License-Identifier: Apache-2.0

//! Select the calling convention once. Each allocation below records its
//! native role and returns the corresponding logical location.

use std::collections::HashMap;
use xlsynth_pir::ir::NodeRef;

use super::{
    ArgumentId, BlockCallAbi, BufferRequirements, CallAbi, CallLayouts, FunctionCallAbi,
    InPlaceCall, InputBuffer, InputLocation, InputSource, NativeArgument, NativeCallAbi,
    NativeReturn, OutputDestination, OutputField, OutputLocation, RegisterBufferLayout,
    RegisterField, RegisterStorage,
};
use crate::{FusedGraph, NativeValueLayout, PlannedFunction, block::LoweredBlock};

/// Hidden arguments forwarded through direct calls. A table call always
/// needs both, even if the callee does not access either pointer.
#[derive(Clone, Copy)]
struct Convention {
    table: bool,
    scratch: Option<BufferRequirements>,
    context: bool,
    in_place_input: Option<usize>,
}

impl Convention {
    fn table(scratch: BufferRequirements) -> Self {
        Self {
            table: true,
            scratch: Some(scratch),
            context: true,
            in_place_input: None,
        }
    }

    /// A direct caller forwards any buffers needed by its transitive callees.
    fn internal(
        graph: &FusedGraph<'_>,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
        scratch: BufferRequirements,
        needs_scratch: bool,
        has_events: bool,
    ) -> Self {
        let mut needs = Self {
            table: false,
            scratch: needs_scratch.then_some(scratch),
            context: has_events,
            in_place_input: None,
        };
        for &node_ref in order {
            let Some(target) = graph.op(node_ref).callee_name() else {
                continue;
            };
            for arg in &callees[target].abi.native().arguments {
                match arg {
                    NativeArgument::Scratch(_) => needs.scratch = Some(scratch),
                    NativeArgument::Context => needs.context = true,
                    _ => {} // Data, state and event bases belong to this call site.
                }
            }
            if needs.scratch.is_some() && needs.context {
                break;
            }
        }
        needs
    }
}

/// The layouts available when choosing a signature. The finished ABI owns
/// its locations and never needs the original graph to interpret them.
pub(crate) struct CallAbiBuilder<'a> {
    pub graph: &'a FusedGraph<'a>,
    pub layouts: CallLayouts,
    /// All callees share the same base. Their offsets refer to the prefix
    /// allocated in callee-first order, including earlier siblings.
    pub scratch: BufferRequirements,
}

impl CallAbiBuilder<'_> {
    /// Exported entries take a pointer table, one result pointer, scratch
    /// and context. Stateful blocks also receive the next-state pointer.
    pub fn build_entry(self) -> CallAbi {
        let convention = Convention::table(self.scratch);
        self.build(convention)
    }

    /// Only direct internal calls can consume a writable argument.
    pub fn uses_table(graph: &FusedGraph<'_>, param_count: usize, table_target: bool) -> bool {
        table_target || param_count > 64 || graph.is_ffi_function()
    }

    /// A shared map or loop body keeps its table ABI for ordinary invokes
    /// as well. Bound native stack arguments for designs with many ports.
    pub fn build_internal(
        self,
        order: &[NodeRef],
        callees: &HashMap<String, PlannedFunction<'_>>,
        table: bool,
        update: Option<&InPlaceCall>,
        needs_scratch: bool,
        has_events: bool,
    ) -> CallAbi {
        let mut convention = if table {
            Convention::table(self.scratch)
        } else {
            Convention::internal(
                self.graph,
                order,
                callees,
                self.scratch,
                needs_scratch,
                has_events,
            )
        };
        let block = self.graph.block();
        convention.in_place_input = update.map(|u| u.input);
        let mut abi = self.build(convention);
        if let (Some(block), CallAbi::Block(callee)) = (block, &mut abi)
            && block.events.needs_event_base()
        {
            callee.native.push(NativeArgument::EventBase);
        }
        abi
    }

    /// Bind logical values to the selected native calling convention.
    fn build(self, convention: Convention) -> CallAbi {
        match self.graph.block() {
            None => CallAbi::Function(build_function_abi(self.layouts, convention)),
            Some(block) => CallAbi::Block(build_block_abi(block, self.layouts, convention)),
        }
    }
}

impl CallAbi {
    /// Memoization appends persistent bytes to the entry's scratch allocation
    /// after target-specific batch kernels have been selected.
    pub fn set_entry_scratch_size(&mut self, byte_count: usize) {
        let native = match self {
            Self::Function(f) => &mut f.native,
            Self::Block(b) => &mut b.native,
        };
        let Some(NativeArgument::Scratch(requirements)) = native
            .arguments
            .iter_mut()
            .find(|a| matches!(a, NativeArgument::Scratch(_)))
        else {
            unreachable!("entry always receives scratch")
        };
        requirements.byte_count = byte_count;
    }
}

impl NativeCallAbi {
    fn push(&mut self, argument: NativeArgument) -> ArgumentId {
        let id = ArgumentId(self.arguments.len());
        self.arguments.push(argument);
        id
    }

    /// Begin with the input table even when there are no inputs.
    fn new(convention: Convention) -> Self {
        let mut native = Self::default();
        if convention.table {
            native.push(NativeArgument::InputTable(Vec::new()));
        }
        native
    }

    /// Allocate one direct pointer or an entry in the input table.
    fn add_buffer(&mut self, input: InputBuffer) -> InputLocation {
        if let Some(NativeArgument::InputTable(entries)) = self.arguments.first_mut() {
            let index = entries.len();
            entries.push(input);
            InputLocation::PointerTableEntry {
                argument: ArgumentId(0),
                index,
            }
        } else {
            InputLocation::ByPointer(self.push(NativeArgument::InputBuffer(input)))
        }
    }

    /// Direct calls carry scalar ports and parameters in native integers.
    fn add_input(&mut self, source: InputSource, layout: &NativeValueLayout) -> InputLocation {
        if !self.uses_pointer_table()
            && let Some(layout) = layout.as_scalar()
        {
            InputLocation::ByValue(self.push(NativeArgument::Scalar { source, layout }))
        } else {
            self.add_buffer(InputBuffer::Value {
                source,
                requirements: layout.into(),
            })
        }
    }

    /// Make the direct array argument the single writable result buffer
    /// in both views of the ABI. No second pointer is passed for this result.
    fn share_result(
        &mut self,
        argument: InputLocation,
        destination: OutputDestination,
    ) -> OutputLocation {
        let InputLocation::ByPointer(id) = argument else {
            unreachable!("direct array argument")
        };
        let NativeArgument::InputBuffer(InputBuffer::Value {
            source,
            requirements,
        }) = self.arguments[id.0]
        else {
            unreachable!("input parameter or port")
        };
        self.arguments[id.0] = NativeArgument::InPlaceBuffer {
            source,
            destination,
            requirements,
        };
        OutputLocation::ByPointer(id)
    }

    fn add_resources(&mut self, convention: Convention) {
        if let Some(scratch) = convention.scratch {
            self.push(NativeArgument::Scratch(scratch));
        }
        if convention.context {
            self.push(NativeArgument::Context);
        }
    }
}

/// An internal function may return a single scalar. All other function
/// results, including whole tuples, use one caller-supplied buffer.
fn build_function_abi(layouts: CallLayouts, convention: Convention) -> FunctionCallAbi {
    let mut native = NativeCallAbi::new(convention);
    let result = &layouts.result;
    let parameters: Vec<_> = layouts
        .params
        .iter()
        .enumerate()
        .map(|(index, layout)| native.add_input(InputSource::FunctionArgument(index), layout))
        .collect();
    let destination = OutputDestination::FunctionResult;
    let result = if let Some(index) = convention.in_place_input {
        native.share_result(parameters[index], destination)
    } else if !convention.table
        && let Some(layout) = result.as_scalar().filter(|s| s.bit_count != 0)
    {
        native.returns.push(NativeReturn {
            destination,
            layout,
        });
        OutputLocation::NativeReturnValue(0)
    } else {
        OutputLocation::ByPointer(native.push(NativeArgument::OutputBuffer {
            destination,
            requirements: result.into(),
        }))
    };
    native.add_resources(convention);
    FunctionCallAbi {
        layouts,
        native,
        parameters,
        result,
    }
}

/// Describe each packed input bank, including every retained child's fields.
fn register_bank(
    block: &LoweredBlock,
    layout: &NativeValueLayout,
    in_place: bool,
) -> RegisterBufferLayout {
    let fields = block
        .registers
        .iter()
        .enumerate()
        .filter(|(_, r)| r.in_place == in_place)
        .map(|(register_index, r)| RegisterField {
            register_index,
            offset: r.offset,
        })
        .collect();
    RegisterBufferLayout {
        requirements: layout.into(),
        fields,
    }
}

/// Build both directions from the same register offsets and result fields.
fn build_block_abi(
    block: &LoweredBlock,
    layouts: CallLayouts,
    convention: Convention,
) -> BlockCallAbi {
    let mut native = NativeCallAbi::new(convention);
    let (ports, banks) = layouts.params.split_at(block.input_count);
    let input_ports: Vec<_> = ports
        .iter()
        .enumerate()
        .map(|(index, layout)| native.add_input(InputSource::InputPort(index), layout))
        .collect();
    // In-place state precedes ordinary state. An all-in-place block still
    // passes empty current and next banks, preserving the stateful entry
    // signature.
    let in_place = if let [layout, _] = banks {
        Some(native.add_buffer(InputBuffer::InPlace(register_bank(block, layout, true))))
    } else {
        None
    };
    let state = banks.last().map(|layout| {
        let bank = register_bank(block, layout, false);
        let current = native.add_buffer(InputBuffer::CurrentState(bank.clone()));
        (current, bank)
    });
    let output_ports = if let Some(index) = convention.in_place_input {
        vec![native.share_result(input_ports[index], OutputDestination::OutputPort(0))]
    } else {
        native.add_block_results(&layouts.result)
    };
    native.add_resources(convention);
    let mut registers = Vec::with_capacity(block.registers.len());
    if let Some((current, bank)) = state {
        let next = native.push(NativeArgument::NextState(bank));
        for register in &block.registers {
            let offset = register.offset;
            registers.push(if register.in_place {
                RegisterStorage::InPlace {
                    current: in_place.expect("in-place state bank"),
                    offset,
                }
            } else {
                RegisterStorage::Separate {
                    current,
                    next,
                    offset,
                }
            });
        }
    }
    BlockCallAbi {
        layouts,
        native,
        input_ports,
        output_ports,
        registers,
    }
}

impl NativeCallAbi {
    /// Only block results are consumed exclusively through projections. A
    /// direct call can return up to two nonempty scalar fields by value.
    fn add_block_results(&mut self, result: &NativeValueLayout) -> Vec<OutputLocation> {
        let NativeValueLayout::Tuple { fields, .. } = result else {
            unreachable!("block results have a tuple layout")
        };
        if !self.uses_pointer_table()
            && fields.len() <= 2
            && fields
                .iter()
                .all(|f| f.layout.as_scalar().is_some_and(|s| s.bit_count != 0))
        {
            return fields
                .iter()
                .enumerate()
                .map(|(i, field)| {
                    self.returns.push(NativeReturn {
                        destination: OutputDestination::OutputPort(i),
                        layout: field.layout.as_scalar().expect("scalar field"),
                    });
                    OutputLocation::NativeReturnValue(i)
                })
                .collect();
        }
        let argument = self.push(NativeArgument::PackedOutputBuffer {
            requirements: result.into(),
            fields: fields
                .iter()
                .enumerate()
                .map(|(i, f)| OutputField {
                    destination: OutputDestination::OutputPort(i),
                    offset: f.offset,
                })
                .collect(),
        });
        fields
            .iter()
            .map(|f| OutputLocation::BufferOffset {
                argument,
                offset: f.offset,
            })
            .collect()
    }
}
