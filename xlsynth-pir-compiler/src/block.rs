// SPDX-License-Identifier: Apache-2.0

//! Compile a synchronous PIR block once and clock independent simulations.
//!
//! [`CompiledBlock::step`] samples the ordered data inputs and old registers.
//! It returns pre-edge outputs and a new register state. Initialization is
//! explicit, and reset pins are ordinary required inputs. A failed step leaves
//! the original state usable. Traces and covers are collected by default.
//!
//! [`BlockTickContinuation`] and [`BlockEventContinuation`] reuse native
//! storage across edges. Both support assertion, trace and cover events.
//! Per-node observers are available through the PIR interpreter.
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
mod phases;
mod prepared;
mod registers;
pub use prepared::{
    BlockEventContinuation, BlockInputBinding, BlockOutputPort, BlockTickContinuation, NativeBlock,
    NativeField, NativeRecord, NativeType,
};

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use thiserror::Error;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockCycleResult, BlockEvalError, BlockEvalField, BlockEvalGraph,
    BlockEvalPlan, BlockEventLayout, BlockState, RegisterInit,
};
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{self, NodeRef, Package};
use xlsynth_pir::ir_eval;
use xlsynth_pir::ir_utils::direct_function_references;

use crate::call_abi::OutputDestination;
use crate::optimize::optimize_block_graphs_for_jit;
use crate::{
    AssumptionFailureKind, Body, CompilerError, EventKind, ExecutionOptions, ExecutionResult,
    NativeValueLayout, NodeSchedule, PirFunctionCompiler,
};

/// An error preparing or evaluating a block, or compiling or calling native
/// code.
#[derive(Debug, Error)]
pub enum CompiledBlockError {
    #[error(transparent)]
    Evaluation(#[from] BlockEvalError),
    #[error(transparent)]
    Compiler(#[from] CompilerError),
    /// An unsuccessful tick may already have modified registers in place.
    #[error("failed in-place tick: restore a snapshot or create a new simulation")]
    NeedsRestore,
}

/// One block graph with native input locations and output and next-state
/// stores.
pub(super) struct LoweredBlock {
    /// Only the entry owns the set of shared definitions.
    pub(super) children: HashMap<String, LoweredBlock>,
    /// Tick and commit write state. Settle can still read both regions.
    pub(super) writes_state: bool,
    pub(super) param_layouts: Vec<NativeValueLayout>,
    /// Tick, settle, and commit share one immutable layout.
    pub(super) storage: Arc<registers::Storage>,
    pub(super) next: Vec<NodeRef>,
    pub(super) graph: BlockEvalGraph,
    pub(super) events: BlockEventLayout,
    /// One slot per graph result, in the graph's compact order.
    pub(super) result_slots: Vec<ResultSlot>,
    pub(super) result_layout: NativeValueLayout,
    pub(super) stores: HashMap<NodeRef, Vec<Store>>,
}

/// Each register read has exactly one base and a compile-time byte offset.
#[derive(Clone, Copy)]
pub(super) enum RegisterSource {
    Current(usize),
    InPlace(usize),
}

impl RegisterSource {
    /// Select the same buffer and offset in code generation and snapshots.
    pub(super) fn resolve<T>(self, current: T, in_place: T) -> (T, usize) {
        match self {
            Self::Current(offset) => (current, offset),
            Self::InPlace(offset) => (in_place, offset),
        }
    }
}

/// Each retained instance owns a region in the state buffers it needs.
#[derive(Clone, Copy, Default)]
pub(super) struct StateOffsets {
    pub(super) current: Option<usize>,
    pub(super) in_place: Option<usize>,
}

/// A graph result retains its logical destination when split into phases.
/// Entry phases share a layout, while each child packs its own live fields.
#[derive(Clone, Copy)]
pub(super) struct ResultSlot {
    pub(super) destination: OutputDestination,
    pub(super) field_index: usize,
}

/// A logical destination for a value computed by a block.
#[derive(Clone, Copy)]
pub(super) enum Store {
    /// Index into the current graph's compact results and result slots.
    Result(usize),
    /// Register index in snapshot order, including retained descendants.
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

    /// Compile the combined tick. Event code is generated on first request.
    pub fn compile(self) -> Result<CompiledBlock, CompiledBlockError> {
        let block = self.optimize()?;
        block.tick_code()?;
        Ok(block)
    }

    /// Compile the two event entry points without requiring a combined tick.
    pub fn compile_for_events(self) -> Result<CompiledBlock, CompiledBlockError> {
        let block = self.optimize()?;
        block.event_code()?;
        Ok(block)
    }

    /// Optimize once, keeping the full graph for any later schedule request.
    fn optimize(mut self) -> Result<CompiledBlock, CompiledBlockError> {
        let top = self.lower_blocks()?;
        Ok(CompiledBlock {
            plan: self.plan,
            package: self.package,
            top,
            tick: OnceLock::new(),
            events: OnceLock::new(),
        })
    }

    /// Bind child layouts before scheduling the caller that owns their state.
    fn lower_blocks(&mut self) -> Result<LoweredBlock, CompilerError> {
        let mut graph = self.plan.graph().clone();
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
        let mut summaries = crate::in_place::Summaries::new();
        for member in &self.package.members {
            if let ir::PackageMember::Function(f) = member
                && let Some(root) = f.ret_node_ref
                && matches!(f.ret_ty, ir::Type::Array(_))
                && let Some(index) =
                    crate::in_place::Analysis::new(&f.graph, &f.params, [root], &summaries)
                        .result_input(root)
            {
                summaries.insert(f.name.clone(), index);
            }
        }
        for child in self.retained.drain(..) {
            let name = child.name.clone();
            let updates = self
                .plan
                .callee_register_updates(&name)
                .expect("retained definition");
            let (lowered, state) = registers::plan_register_storage(
                child,
                self.plan.event_layout(&name),
                updates,
                &mut id,
                &states,
                &mut summaries,
            )?;
            children.insert(name.clone(), lowered);
            if !updates.is_empty() {
                states.insert(name, state);
            }
        }
        let events = self.plan.event_layout(&graph.name);
        let (mut top, _) = registers::plan_register_storage(
            graph,
            events,
            self.plan.register_updates(),
            &mut id,
            &states,
            &mut summaries,
        )?;
        top.children = children;
        Ok(top)
    }
}

/// Native code and interface shared by independent simulations of one block.
pub struct CompiledBlock {
    plan: BlockEvalPlan<BlockEvalGraph>,
    package: Package,
    top: LoweredBlock,
    tick: OnceLock<Result<PirFunctionCompiler, CompilerError>>,
    events: OnceLock<Result<phases::EventCode, CompilerError>>,
}

impl CompiledBlock {
    /// Prepares and compiles the selected block, including its modeled
    /// instances.
    pub fn compile(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        BlockCompilation::prepare(package, top)?.compile()
    }

    /// Prepare both event entry points. A later tick-only continuation
    /// can request the combined schedule from the same optimized program.
    pub fn compile_for_events(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        BlockCompilation::prepare(package, top)?.compile_for_events()
    }

    /// Return the single compiled body shared by all tick-only continuations.
    fn tick_code(&self) -> Result<&PirFunctionCompiler, CompilerError> {
        self.tick
            .get_or_init(|| {
                PirFunctionCompiler::compile_body(
                    Some(&self.package),
                    Body::Block(&self.top),
                    NodeSchedule::Interpreter,
                )
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Compile and cache both phases before accepting the first drive.
    fn event_code(&self) -> Result<&phases::EventCode, CompilerError> {
        self.events
            .get_or_init(|| phases::compile(self))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Number of map elements assigned to bit-sliced kernels at compile time.
    /// The differential fuzzer checks this to catch a silent scalar fallback.
    #[doc(hidden)]
    pub fn batched_elements(&self) -> Option<usize> {
        crate::batch::SUPPORTED.then_some(self.tick_code().ok()?.batched_sites)
    }

    /// Number of call sites guarded by a previous-input comparison. The
    /// differential fuzzer checks that it actually exercises memoization.
    #[doc(hidden)]
    pub fn memoized_sites(&self) -> Option<usize> {
        crate::batch::SUPPORTED.then_some(self.tick_code().ok()?.memoized_sites)
    }

    /// Data inputs in port order, including wired reset pins. The clock is
    /// implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        self.plan.inputs()
    }

    /// Sampled outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        self.plan.outputs()
    }

    /// The commit metadata includes reachable callees and the conflict
    /// checks cover every elaborated register, including retained instances.
    fn has_edge_checks(&self, commit: &PirFunctionCompiler) -> bool {
        !self.top.storage.checked.is_empty()
            || commit
                .metadata()
                .event_sites
                .iter()
                .any(|site| matches!(site.kind, EventKind::Assert | EventKind::Assumption(_)))
    }

    /// Byte size of the packed in-place register buffer. Event simulations with
    /// fallible edges also reserve a recovery buffer for these registers.
    pub fn in_place_register_bytes(&self) -> usize {
        self.top
            .storage
            .in_place_layout
            .as_ref()
            .map_or(0, NativeValueLayout::byte_count)
    }

    /// Registers in declaration order, followed by child instances in preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        self.plan.registers()
    }

    /// Sets the register values before the first clock, independently of reset.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, CompiledBlockError> {
        Ok(self.plan.initial_state(init)?)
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
        self.plan.validate_state(state)?;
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
        events: ExecutionResult,
    ) -> Result<BlockCycleEvents, CompiledBlockError> {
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
        Ok(self
            .plan
            .check_events(assertions, assumptions, traces, covers)?)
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
