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

mod prepared;
mod registers;
mod rows;
pub use prepared::{BlockContinuation, BlockInputBinding, BlockOutputPort};

use std::collections::{HashMap, HashSet};
use thiserror::Error;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockCycleResult, BlockEvalError, BlockEvalField, BlockEvalGraph,
    BlockEvalPlan, BlockState, RegisterInit, simplify_graph_wiring, simplify_wiring,
};
use xlsynth_pir::ir::{self, NodeRef, Package};
use xlsynth_pir::ir_eval;
use xlsynth_pir::ir_inline::reachable_functions_in_dependency_order;
use xlsynth_pir::ir_utils::direct_function_references;

use crate::{
    AssumptionFailureKind, Body, CompilerError, ExecutionOptions, ExecutionResult,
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
}

/// Native input locations and independent output and next-state stores.
pub(super) struct Cycle {
    pub(super) stateful: bool,
    pub(super) param_layouts: Vec<NativeValueLayout>,
    /// Argument index and byte offset for each port and register read.
    pub(super) sources: Vec<(usize, usize)>,
    pub(super) next: Vec<NodeRef>,
    pub(super) graph: BlockEvalGraph,
    pub(super) result_layout: NativeValueLayout,
    pub(super) stores: HashMap<NodeRef, Vec<Store>>,
}

/// Byte offset into one of the block's private output allocations.
#[derive(Clone, Copy)]
pub(super) enum Store {
    Result(usize),
    Register(usize),
}

/// Retain the ordinary PIR functions needed by this graph in dependency order.
fn callees(package: &Package, graph: &ir::NodeGraph) -> Result<Package, CompilerError> {
    let names = direct_function_references(graph)
        .into_iter()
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
}

impl BlockCompilation {
    /// Resolve hierarchy wiring while preserving independent block sinks.
    pub fn prepare(package: &Package, top: &str) -> Result<Self, CompiledBlockError> {
        let plan = BlockEvalPlan::<BlockEvalGraph>::prepare_graph(package, top)?;
        let package = callees(package, &plan.graph().graph)?;
        Ok(Self { plan, package })
    }

    /// Generates executable code for the previously prepared block and its
    /// callees.
    pub fn compile(mut self) -> Result<CompiledBlock, CompiledBlockError> {
        let mut graph = self.plan.graph().clone();
        let rows = rows::project(&self.plan, &mut graph);
        self.package.for_each_fn_mut(simplify_wiring);
        simplify_graph_wiring(&mut graph.graph, &mut graph.results);
        if crate::batch::SUPPORTED
            && let Some(mapping) = xlsynth_pir::ir_form_maps::form_maps_in_graph(
                &mut self.package,
                &mut graph.graph,
                std::iter::empty(),
                crate::batch::LANES,
                crate::batch::eligible,
            )
            .map_err(CompilerError::InvalidFunction)?
        {
            for r in graph.params.iter_mut().chain(&mut graph.results) {
                *r = mapping[r.index];
            }
        }
        let mut ids = (1..=usize::MAX).filter({
            let used: HashSet<_> = graph.nodes.iter().map(|n| n.text_id).collect();
            move |id| !used.contains(id)
        });
        let mut id = || {
            ids.next()
                .ok_or_else(|| CompilerError::InvalidFunction("exhausted PIR node IDs".into()))
        };
        let (cycle, storage) =
            registers::plan_register_storage(graph, self.plan.register_updates(), &rows, &mut id)?;
        let compiler = PirFunctionCompiler::compile_body(
            Some(&self.package),
            Body::Block(&cycle),
            NodeSchedule::Interpreter,
        )?;
        Ok(CompiledBlock {
            storage,
            plan: self.plan,
            rows,
            compiler,
        })
    }
}

/// Native code and interface shared by independent simulations of one block.
pub struct CompiledBlock {
    plan: BlockEvalPlan<BlockEvalGraph>,
    compiler: PirFunctionCompiler,
    rows: Vec<Option<Box<rows::Write>>>,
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
        self.plan.inputs()
    }

    /// Sampled outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        self.plan.outputs()
    }

    /// Registers in declaration order, followed by child instances in preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        self.plan.registers()
    }

    /// Sets the register values before the first clock, independently of reset.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, CompiledBlockError> {
        Ok(self.plan.initial_state(init)?)
    }

    /// Executes one edge, collecting all traces and covers.
    pub fn step(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
    ) -> Result<BlockCycleResult, CompiledBlockError> {
        self.step_with_options(state, inputs, ExecutionOptions::collect_all())
    }

    /// Executes one edge with configurable observations. Assertion
    /// failures are always checked before register writes are resolved.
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
