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
mod prepared;
mod registers;
mod row_updates;
pub(super) mod terminal_writes;
pub use prepared::{
    BlockContinuation, BlockInputBinding, BlockOutputPort, NativeBlock, NativeField, NativeRecord,
    NativeType,
};

use std::collections::{HashMap, HashSet};
use thiserror::Error;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockCycleResult, BlockEvalError, BlockEvalField, BlockEvalGraph,
    BlockEvalPlan, BlockEventLayout, BlockMetadata, BlockState, RegisterInit,
};
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{self, NodeRef, Package};
use xlsynth_pir::ir_eval;
use xlsynth_pir::ir_utils::direct_function_references;

use crate::call_abi::{BlockCallAbi, CallAbi};
use crate::optimize::optimize_block_graphs_for_jit;
use crate::{
    AssumptionFailureKind, Body, CompiledCode, CompiledEntry, CompilerError, EventKind,
    ExecutionContext, ExecutionOptions, NativeValueLayout, NodeSchedule,
};

/// An error preparing or evaluating a block, or compiling or calling native
/// code.
#[derive(Debug, Error)]
pub enum CompiledBlockError {
    #[error("block state invalid after failed tick, restore a snapshot before continuing")]
    NeedsRestore,
    #[error(transparent)]
    Evaluation(#[from] BlockEvalError),
    #[error(transparent)]
    Compiler(#[from] CompilerError),
}

/// One block graph with native input locations and output and next-state
/// stores.
pub(super) struct LoweredBlock {
    /// Only the entry owns the set of shared definitions.
    pub(super) children: HashMap<String, LoweredBlock>,
    pub(super) input_count: usize,
    pub(super) terminal: terminal_writes::Writes,
    pub(super) param_layouts: Vec<NativeValueLayout>,
    pub(super) registers: Vec<PackedRegister>,
    pub(super) next: Vec<NodeRef>,
    pub(super) write_checks: Vec<WriteCheck>,
    pub(super) graph: BlockEvalGraph,
    pub(super) events: BlockEventLayout,
    pub(super) result_layout: NativeValueLayout,
    pub(super) stores: HashMap<NodeRef, Vec<Store>>,
}

/// Local conflict operands in event order. Each enable carries the writer's
/// original text ID so generated code can report the conflicting pair.
pub(super) struct WriteCheck {
    pub(super) enables: Vec<(NodeRef, usize)>,
    pub(super) reset: Option<(NodeRef, bool)>,
}

impl WriteCheck {
    /// Keep the check live even if its associated data or register is constant.
    pub(super) fn operands(&self) -> impl Iterator<Item = NodeRef> + '_ {
        self.enables
            .iter()
            .map(|&(node, _)| node)
            .chain(self.reset.map(|(node, _)| node))
    }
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

/// Retain the ordinary PIR functions needed by this graph in dependency order.
fn callees(
    package: &Package,
    graph: &BlockEvalGraph,
    retained: &[BlockEvalGraph],
) -> Result<Package, CompilerError> {
    let blocks: HashSet<_> = retained.iter().map(|g| g.name.as_str()).collect();
    let names = std::iter::once(graph)
        .chain(retained)
        .flat_map(|g| direct_function_references(&g.graph))
        .filter(|name| !blocks.contains(name))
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

/// A validated cycle plan and its reachable functions, ready for JIT
/// compilation.
pub struct BlockCompilation {
    plan: BlockEvalPlan<BlockEvalGraph>,
    package: Package,
    retained: Vec<BlockEvalGraph>,
}

impl BlockCompilation {
    /// Resolve hierarchy wiring while preserving independent block sinks.
    pub fn prepare(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        let (plan, retained) =
            BlockEvalPlan::prepare_program(package, top, block_inlining::plan_block_inlining)?;
        let package = callees(package, plan.graph(), &retained)?;
        Ok(Self {
            plan,
            package,
            retained,
        })
    }

    /// Generates executable code for the previously prepared block and its
    /// callees.
    pub fn compile(mut self) -> Result<CompiledBlock, CompiledBlockError> {
        let LoweredBlockProgram { top, storage } = self.lower_blocks()?;
        let CompiledEntry { code, abi } = CompiledCode::compile_body(
            Some(&self.package),
            Body::Block(&top),
            NodeSchedule::Interpreter,
        )?;
        let CallAbi::Block(abi) = abi else {
            unreachable!("compiled a block entry")
        };
        // A successful idle tick can't have a write conflict on identical
        // inputs and state. Other sites may need to report events every tick.
        let can_cache_idle_ticks = code
            .metadata
            .event_sites
            .iter()
            .all(|site| matches!(site.kind, EventKind::WriteConflict { .. }));
        Ok(CompiledBlock {
            can_cache_idle_ticks,
            code,
            abi,
            metadata: self.plan.into_metadata(),
            storage,
        })
    }

    /// Bind child layouts before scheduling the caller that owns their state.
    fn lower_blocks(&mut self) -> Result<LoweredBlockProgram, CompilerError> {
        let mut graph = self.plan.graph().clone();
        let writes = terminal_writes::project(&mut graph, self.plan.register_updates());
        // Project stores in their owning definition before optimization can
        // obscure indexed writes. Optimization preserves graph and root order.
        let child_writes = self
            .retained
            .iter_mut()
            .map(|child| {
                let updates = self
                    .plan
                    .callee_register_updates(&child.name)
                    .expect("retained definition");
                (updates, terminal_writes::project(child, updates))
            })
            .collect::<Vec<_>>();
        optimize_block_graphs_for_jit(&mut self.package, &mut graph, &mut self.retained)?;
        let mut ids = (1..=usize::MAX).filter({
            let used: HashSet<_> = std::iter::once(&graph)
                .chain(&self.retained)
                .flat_map(|g| &g.nodes)
                .map(|n| n.text_id)
                .chain(
                    self.package
                        .members
                        .iter()
                        .flat_map(|m| m.graph().nodes.iter().map(|n| n.text_id)),
                )
                .collect();
            move |id| !used.contains(id)
        });
        let mut id = || ids.next().expect("IR node ID overflow");
        let mut children = HashMap::new();
        let mut states = HashMap::new();
        for (child, (updates, projection)) in self.retained.drain(..).zip(child_writes) {
            let name = child.name.clone();
            let (lowered, state) = registers::plan_register_storage(
                child,
                self.plan.event_layout(&name),
                updates,
                projection,
                &mut id,
                &states,
            )?;
            children.insert(name.clone(), lowered);
            if !updates.is_empty() {
                states.insert(name, state);
            }
        }
        let events = self.plan.event_layout(&graph.name);
        let (mut top, state) = registers::plan_register_storage(
            graph,
            events,
            self.plan.register_updates(),
            writes,
            &mut id,
            &states,
        )?;
        top.children = children;
        Ok(LoweredBlockProgram {
            top,
            storage: state.into_storage(),
        })
    }
}

/// Native code and interface shared by independent simulations of one block.
pub struct CompiledBlock {
    can_cache_idle_ticks: bool,
    code: CompiledCode,
    abi: BlockCallAbi,
    metadata: BlockMetadata,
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
        crate::batch::SUPPORTED.then_some(self.code.batched_sites)
    }

    /// Number of call sites guarded by a previous-input comparison. The
    /// differential fuzzer checks that it actually exercises memoization.
    #[doc(hidden)]
    pub fn memoized_sites(&self) -> Option<usize> {
        crate::batch::SUPPORTED.then_some(self.code.memoized_sites)
    }

    /// Data inputs in port order, including wired reset pins. The clock is
    /// implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        self.metadata.inputs()
    }

    /// Sampled outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        self.metadata.outputs()
    }

    /// Registers in declaration order, followed by child instances in preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        self.metadata.registers()
    }

    /// Sets the register values before the first clock, independently of reset.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, CompiledBlockError> {
        Ok(self.metadata.initial_state(init)?)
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
    /// ordering of [`Self::step`]. Assertion failures are always checked
    /// before register writes are resolved.
    pub fn step_with_options(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
        options: ExecutionOptions,
    ) -> Result<BlockCycleResult, CompiledBlockError> {
        self.metadata.validate_state(state)?;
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

    /// Translates native diagnostics into the shared PIR block result.
    fn decode_events(
        &self,
        context: &ExecutionContext<'_>,
        check_assertions: bool,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
        let mut events = context.result();
        if !check_assertions {
            events.assertion_failures.clear();
        }
        let assertions = events
            .assertion_failures
            .into_iter()
            .map(|a| ir_eval::AssertionFailure {
                message: a.message,
                label: a.label,
            })
            .collect();
        let assumptions = events
            .assumption_failures
            .into_iter()
            .map(|a| ir_eval::AssumptionFailure {
                node_text_id: a.node_text_id,
                kind: match a.kind {
                    AssumptionFailureKind::ArrayIndexOutOfBounds => {
                        ir_eval::AssumptionFailureKind::ArrayIndexOutOfBounds
                    }
                    AssumptionFailureKind::ArrayUpdateOutOfBounds => {
                        ir_eval::AssumptionFailureKind::ArrayUpdateOutOfBounds
                    }
                },
            })
            .collect();
        let traces = events
            .trace_messages
            .into_iter()
            .map(|t| ir_eval::TraceMessage {
                message: t.message,
                verbosity: t.verbosity,
            })
            .collect();
        let covers = events
            .cover_counts
            .into_iter()
            .map(|c| ir_eval::CoverCount {
                node_text_id: c.node_text_id,
                label: c.label,
                count: c.count,
            })
            .collect();
        // Assertion and assumption failures precede conflicting writes, even
        // if the generated code observed the conflict first.
        let result = self
            .metadata
            .check_events(assertions, assumptions, traces, covers)?;
        if let Some(conflict) = context.write_conflict() {
            return Err(BlockEvalError::ConflictingWrites {
                register: self.registers()[conflict.register].name.clone(),
                first: conflict.first,
                second: conflict.second,
            }
            .into());
        }
        Ok(result)
    }
}

#[cfg(test)]
mod optimization_tests;

#[cfg(test)]
mod packed_tests;

#[cfg(test)]
mod hybrid_tests;

#[cfg(test)]
mod row_update_tests;

#[cfg(test)]
mod selective_tests;
