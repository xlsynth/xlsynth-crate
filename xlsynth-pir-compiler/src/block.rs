// SPDX-License-Identifier: Apache-2.0

//! Compile a synchronous PIR block once and clock independent simulations.
//!
//! [`CompiledBlock::step`] samples the ordered data inputs and old registers.
//! It returns pre-edge outputs and a new register state. Initialization is
//! explicit, and reset pins are ordinary required inputs. A failed step leaves
//! the original state usable. Traces and covers are collected by default.
//!
//! [`BlockContinuation`] reuses native storage across edges. Both paths
//! support assertion, trace and cover events. Per-node observers are
//! available through the PIR interpreter.
//!
//! # Event ordering
//!
//! Within an edge, token and data dependencies determine the required
//! event order. Subject to collection and masking options, execution
//! preserves which events fire and how many times each fires. Independent
//! events can appear in a different order from the flat interpreter. For
//! example, if two independent assertions fail on one edge, both failures
//! are reported, but either can appear first.

mod block_inlining;
pub(crate) mod events;
mod prepared;
mod registers;
pub use prepared::{BlockContinuation, NativeBlock, NativeField, NativeRecord, NativeType};

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use thiserror::Error;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleResult, BlockEvalError, BlockEvalField, BlockState, RegisterInit,
};
use xlsynth_pir::block_inline::{
    definition_paths, inline_for_evaluation, instance_bindings, qualified,
};
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{self, Block, NodeRef, Package, Type};
use xlsynth_pir::ir_utils::direct_function_references;

use crate::optimize::optimize_block_graphs_for_jit;
use crate::{Body, CompilerError, ExecutionOptions, NativeValueLayout, PirFunctionCompiler};

/// An error preparing, compiling or executing a native block.
#[derive(Debug, Error)]
pub enum CompiledBlockError {
    #[error("continuation invalid after a failed tick, start a new continuation")]
    FailedTick,
    #[error(transparent)]
    Evaluation(#[from] BlockEvalError),
    #[error(transparent)]
    Compiler(#[from] CompilerError),
}

/// A retained instance consumes input values and produces one set of ports.
/// Its register banks are subregions of the caller's banks, never PIR values.
pub(super) struct BlockCall {
    pub instance: usize,
    pub callee: String,
    pub inputs: Vec<NodeRef>,
    pub ty: Type,
    pub registers: Range<usize>,
    pub current_offset: usize,
    pub in_place_offset: usize,
}

/// Native bindings and scheduling decisions for an optimized PIR block.
pub(super) struct LoweredBlock {
    /// Only the entry owns the set of shared definitions.
    pub children: HashMap<String, LoweredBlock>,
    pub input_count: usize,
    pub parameters: HashMap<NodeRef, usize>,
    pub sinks: Vec<(NodeRef, Store)>,
    pub calls: Vec<BlockCall>,
    pub projections: HashMap<NodeRef, (usize, usize)>,
    /// Each register decision is tied to this exact operation order.
    pub schedule: Option<crate::fused_graph::BlockSchedule>,
    pub param_layouts: Vec<NativeValueLayout>,
    pub registers: Vec<PackedRegister>,
    pub graph: Block,
    pub events: events::EventLayout,
    pub result_layout: NativeValueLayout,
}

/// Offset in the ordinary or in-place register bank, before ABI assignment.
pub(super) struct PackedRegister {
    pub offset: usize,
    pub in_place: bool,
}

/// Logical result or register index. The ABI determines its physical location.
#[derive(Clone, Copy)]
pub(super) enum Store {
    Result(usize),
    Register(usize),
}

/// Information that survives node renumbering during PIR optimization.
struct BlockBindings {
    register_indices: Vec<usize>,
    instances: Vec<Range<usize>>,
    events: events::EventLayout,
}

impl LoweredBlock {
    /// Bind ports and retained instances after the final PIR optimization.
    fn new(
        graph: Block,
        bindings: BlockBindings,
        children: &HashMap<String, Self>,
        states: &HashMap<String, registers::State>,
    ) -> Result<(Self, registers::State), CompilerError> {
        let parameters: HashMap<_, _> = graph
            .input_ports()
            .enumerate()
            .map(|(i, r)| (r, i))
            .collect();
        let param_layouts = graph
            .input_ports()
            .map(|n| NativeValueLayout::from_type(graph.port_type(n)))
            .collect::<Result<_, _>>()?;

        let result_layout = NativeValueLayout::from_type(&Type::Tuple(
            graph
                .output_ports()
                .map(|n| Box::new(graph.port_type(n).clone()))
                .collect(),
        ))?;
        let sinks = graph
            .output_ports()
            .enumerate()
            .map(|(i, n)| (n, Store::Result(i)))
            .collect();
        let wiring = instance_bindings(&graph, |name| children.get(name).map(|b| &b.graph))
            .map_err(CompilerError::InvalidFunction)?;
        let mut projections = HashMap::new();
        let calls = wiring
            .into_iter()
            .zip(bindings.instances)
            .enumerate()
            .map(|(instance, (ports, registers))| {
                let callee = graph.instantiations[instance].block.clone();
                let ty = Type::Tuple(
                    ports
                        .outputs
                        .iter()
                        .map(|&n| Box::new(graph.get_node_ty(n).clone()))
                        .collect(),
                );
                for (index, output) in ports.outputs.into_iter().enumerate() {
                    projections.insert(output, (instance, index));
                }
                BlockCall {
                    instance,
                    callee,
                    ty,
                    inputs: ports.inputs,
                    registers,
                    current_offset: 0,
                    in_place_offset: 0,
                }
            })
            .collect();
        let mut block = Self {
            children: HashMap::new(),
            input_count: parameters.len(),
            parameters,
            sinks,
            calls,
            projections,
            schedule: None,
            param_layouts,
            registers: Vec::new(),
            graph,
            events: bindings.events,
            result_layout,
        };
        let state =
            registers::plan_register_storage(&mut block, &bindings.register_indices, states)?;
        Ok((block, state))
    }
}

/// Retain the ordinary PIR functions needed by the block hierarchy.
fn callees(package: &Package, blocks: &[Block]) -> Result<Package, CompilerError> {
    let names = blocks
        .iter()
        .flat_map(|g| direct_function_references(&g.graph))
        .collect::<Vec<_>>();
    let functions = reachable_functions_in_dependency_order(package, &names)
        .map_err(CompilerError::InvalidFunction)?;
    Ok(Package {
        name: package.name.clone(),
        file_table: package.file_table.clone(),
        members: functions
            .into_iter()
            .map(|f| ir::PackageMember::Function(f.clone()))
            .collect(),
        top: None,
    })
}

/// Lowered block hierarchy and its runtime register layout.
struct LoweredBlockProgram {
    top: LoweredBlock,
    storage: registers::Storage,
}

/// Verified PIR definitions in dependency order, ready for JIT compilation.
pub struct BlockCompilation {
    package: Package,
    blocks: Vec<Block>,
    bindings: Vec<BlockBindings>,
    registers: Vec<BlockEvalField>,
}

impl BlockCompilation {
    /// Resolve hierarchy wiring while preserving independent block sinks.
    pub fn prepare(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        Self::prepare_with_policy(package, top, block_inlining::plan_block_inlining)
    }

    fn prepare_with_policy(
        package: &Package,
        top: &str,
        retain: impl FnOnce(&Package) -> HashSet<&str>,
    ) -> Result<Self, CompiledBlockError> {
        let mut definitions = inline_for_evaluation(package, top, |hierarchy| {
            for member in &hierarchy.members {
                let ir::PackageMember::Block(b) = member else {
                    continue;
                };
                let accesses = b.register_accesses();
                for reg in &b.registers {
                    if accesses.unique_write(&reg.name).is_err() {
                        let paths = definition_paths(hierarchy);
                        let name = qualified(&paths[b.name.as_str()], &reg.name);
                        return Err(format!(
                            "multiple register writes to '{name}' are unsupported by the JIT"
                        ));
                    }
                }
            }
            Ok(retain(hierarchy))
        })
        .map_err(CompilerError::UnsupportedNode)?;
        let events = events::plan(&definitions)?;
        let registers = std::mem::take(&mut definitions.last_mut().expect("top block").registers);
        // Discard node origins here. Event sites use stable text IDs through
        // subsequent rewrites and compaction.
        let (blocks, bindings): (Vec<_>, Vec<_>) = definitions
            .into_iter()
            .zip(events)
            .map(|(def, events)| {
                (
                    def.block,
                    BlockBindings {
                        register_indices: def.register_indices,
                        instances: def.instances.into_iter().map(|i| i.registers).collect(),
                        events,
                    },
                )
            })
            .unzip();
        let package = callees(package, &blocks)?;
        Ok(Self {
            blocks,
            package,
            bindings,
            registers,
        })
    }

    /// Generate executable code and retain only the public logical fields,
    /// native layouts and runtime event metadata.
    pub fn compile(mut self) -> Result<CompiledBlock, CompiledBlockError> {
        let LoweredBlockProgram { top, storage } = self.lower_blocks()?;
        let compiler = PirFunctionCompiler::compile_body(Some(&self.package), Body::Block(&top))?;
        let field = |n| BlockEvalField::port(&top.graph, n);
        Ok(CompiledBlock {
            inputs: top.graph.input_ports().map(field).collect(),
            outputs: top.graph.output_ports().map(field).collect(),
            registers: self.registers,
            storage,
            compiler,
        })
    }

    /// Bind child layouts before scheduling the caller that owns their state.
    fn lower_blocks(&mut self) -> Result<LoweredBlockProgram, CompilerError> {
        let (top, retained) = self.blocks.split_last_mut().expect("top block");
        optimize_block_graphs_for_jit(&mut self.package, top, retained)?;
        // PIR functions and blocks have distinct namespaces. Native code
        // uses a single symbol table for both, including generated helpers.
        let functions: HashSet<_> = self
            .package
            .members
            .iter()
            .map(|m| m.graph().name.as_str())
            .collect();
        for block in &mut self.blocks {
            for name in std::iter::once(&mut block.graph.name)
                .chain(block.instantiations.iter_mut().map(|i| &mut i.block))
            {
                if functions.contains(name.as_str()) {
                    name.insert_str(0, "block:");
                }
            }
        }
        let mut children = HashMap::new();
        let mut states = HashMap::new();
        let mut definitions = self.blocks.drain(..).zip(self.bindings.drain(..));
        let (graph, bindings) = definitions.next_back().expect("top block");
        for (child, bindings) in definitions {
            let (lowered, state) = LoweredBlock::new(child, bindings, &children, &states)?;
            let name = lowered.graph.name.clone();
            children.insert(name.clone(), lowered);
            states.insert(name, state);
        }
        let (mut top, state) = LoweredBlock::new(graph, bindings, &children, &states)?;
        top.children = children;
        Ok(LoweredBlockProgram {
            top,
            storage: state.into_storage(),
        })
    }
}

/// Native code and interface shared by independent simulations of one block.
pub struct CompiledBlock {
    inputs: Vec<BlockEvalField>,
    outputs: Vec<BlockEvalField>,
    registers: Vec<BlockEvalField>,
    compiler: PirFunctionCompiler,
    storage: registers::Storage,
}

impl CompiledBlock {
    /// Prepares and compiles the selected block, including its modeled
    /// instances.
    pub fn compile(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        BlockCompilation::prepare(package, top)?.compile()
    }

    /// Number of map elements assigned to bit-sliced kernels at compile time.
    /// The differential fuzzer checks this to catch a silent scalar fallback.
    #[doc(hidden)]
    pub fn batched_elements(&self) -> Option<usize> {
        crate::batch::SUPPORTED.then_some(self.compiler.batched_sites)
    }

    /// Number of call sites guarded by a previous-input comparison. The
    /// differential fuzzer checks that it actually exercises memoization.
    #[doc(hidden)]
    pub fn memoized_sites(&self) -> Option<usize> {
        crate::batch::SUPPORTED.then_some(self.compiler.memoized_sites)
    }

    /// Data inputs in port order, including wired reset pins. The clock is
    /// implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        &self.inputs
    }

    /// Sampled outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        &self.outputs
    }

    /// Registers in declaration order, followed by child instances in preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        &self.registers
    }

    /// Sets the register values before the first clock, independently of reset.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, CompiledBlockError> {
        Ok(BlockState::new(&self.registers, init)?)
    }

    /// Executes one edge, collecting all traces and covers. Events respect
    /// token and data dependencies. The relative order of independent
    /// events, including assertion failures, is unspecified.
    pub fn step(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
    ) -> Result<BlockCycleResult, CompiledBlockError> {
        self.step_with_options(state, inputs, ExecutionOptions::collect_all())
    }

    /// Executes one edge with configurable observations and the event
    /// ordering of [`Self::step`].
    pub fn step_with_options(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
        options: ExecutionOptions,
    ) -> Result<BlockCycleResult, CompiledBlockError> {
        state.validate(&self.registers)?;
        let mut continuation = self.continuation_from_state(state, options)?;
        let events = continuation.tick(inputs)?;
        Ok(BlockCycleResult {
            outputs: (0..self.outputs().len())
                .map(|i| continuation.output(i))
                .collect::<Result<_, _>>()?,
            next_state: continuation.snapshot()?,
            trace_messages: events.trace_messages,
            cover_counts: events.cover_counts,
        })
    }
}

#[cfg(test)]
mod optimization_tests;

#[cfg(test)]
mod packed_tests;

#[cfg(test)]
mod hybrid_tests;

#[cfg(test)]
mod selective_tests;
