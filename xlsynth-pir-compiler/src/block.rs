// SPDX-License-Identifier: Apache-2.0

//! Compile a synchronous PIR block once and clock independent simulations.
//!
//! [`CompiledBlock::step`] samples the ordered data inputs and old registers.
//! It returns pre-edge outputs and a new register state. Initialization is
//! explicit, and reset pins are ordinary required inputs. A failed step leaves
//! the original state usable. Traces and covers are collected by default.
//!
//! [`PreparedBlockInstance`] reuses native storage across edges. Both paths
//! support assertion, trace and cover events. Per-node observers are
//! available through the PIR interpreter.

mod prepared;
mod rows;
pub use prepared::{BlockInputBinding, BlockOutputPort, PreparedBlockInstance};

use std::collections::HashMap;
use thiserror::Error;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{
    BlockCycleEvents, BlockCycleResult, BlockEvalError, BlockEvalField, BlockEvalGraph,
    BlockEvalPlan, BlockRegisterSource, BlockState, RegisterInit, simplify_graph_wiring,
    simplify_wiring,
};
use xlsynth_pir::ir::{self, NodeRef, Package, Type};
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

/// Native output locations keyed by their producing nodes. A single value
/// can feed multiple ports and register writes, including overlapping uses.
pub(super) struct Cycle {
    pub(super) graph: BlockEvalGraph,
    pub(super) result_layout: NativeValueLayout,
    pub(super) stores: HashMap<NodeRef, Vec<usize>>,
}

impl Cycle {
    /// Assign disjoint result slots in interface order. No tuple is created
    /// in the graph and none of the producers must be kept alive until exit.
    fn new(graph: BlockEvalGraph) -> Result<Self, CompilerError> {
        let types = graph
            .results
            .iter()
            .map(|&r| Box::new(graph.get_node_ty(r).clone()))
            .collect();
        let result_layout = NativeValueLayout::from_type(&Type::Tuple(types))?;
        let NativeValueLayout::Tuple { fields, .. } = &result_layout else {
            unreachable!("constructed tuple layout")
        };
        let mut stores = HashMap::<_, Vec<_>>::new();
        for (&source, field) in graph.results.iter().zip(fields) {
            stores.entry(source).or_default().push(field.offset);
        }
        Ok(Self {
            graph,
            result_layout,
            stores,
        })
    }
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
        let cycle = Cycle::new(graph)?;
        let compiler = PirFunctionCompiler::compile_body(
            Some(&self.package),
            Body::Block(&cycle),
            NodeSchedule::Interpreter,
        )?;
        Ok(CompiledBlock {
            fixed_writes: self.plan.fixed_write_sources(),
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
    fixed_writes: Option<Vec<BlockRegisterSource<'static>>>,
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
        let mut instance = self.instance_from_state(state, options)?;
        let events = instance.tick(inputs)?;
        Ok(BlockCycleResult {
            outputs: (0..self.outputs().len())
                .map(|i| instance.output(i))
                .collect::<Result<_, _>>()?,
            next_state: instance.snapshot()?,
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
