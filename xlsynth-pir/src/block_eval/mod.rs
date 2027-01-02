// SPDX-License-Identifier: Apache-2.0

//! Cycle-by-cycle interpretation of combinational and synchronous PIR blocks.
//!
//! Prepare a block once and select its initial register values explicitly.
//! Each step samples the data inputs and old register values, produces the
//! pre-edge outputs, and returns the register state for the following cycle.
//! Array reads clamp out-of-range indices and out-of-range updates leave
//! the array unchanged, including operations marked `assumed_in_bounds`.
//!
//! ```
//! use xlsynth_pir::{IrValue, block_eval::{BlockEvaluator, RegisterInit}, ir_parser::Parser};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let ir = r#"package example
//! top block delay(clk: clock, x: bits[8], y: bits[8]) {
//!   reg q(bits[8])
//!   x: bits[8] = input_port(name=x, id=1)
//!   old: bits[8] = register_read(register=q, id=2)
//!   w: () = register_write(x, register=q, id=3)
//!   y: () = output_port(old, name=y, id=4)
//! }"#;
//! let package = Parser::new(ir).parse_package().expect("valid example IR");
//! let eval = BlockEvaluator::prepare(&package, "delay")?;
//! let state = eval.initial_state(RegisterInit::AllZeros)?;
//! let sample = IrValue::make_ubits(8, 17)?;
//! let cycle = eval.step(&state, std::slice::from_ref(&sample))?;
//! assert_eq!(cycle.outputs, [IrValue::make_ubits(8, 0)?]);
//! assert_eq!(cycle.next_state.values(), &[sample]);
//! # Ok(())
//! # }
//! ```

mod observe;
mod state;
#[doc(hidden)]
pub mod test_fixtures;

use std::collections::HashMap;
use std::fmt;

use self::observe::BlockObserver;
pub use self::state::{BlockEvalField, BlockState, BlockValueKind, RegisterInit, validate_values};
use crate::IrValue;
use crate::block_inline::{NodeOrigin, inline_all_for_evaluation};
use crate::ir::{Block, NodePayload, NodeRef, Package, Type};
use crate::ir_eval::{
    AssertionFailure, AssumptionFailureKind, EvalObserver, GraphEvaluation, TraceMessage,
    eval_block_graph,
};

/// A block instance and original IR text ID, or a static site in a called
/// function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockEvalSite {
    /// Empty for top-level block nodes and package function nodes.
    pub instance: String,
    pub node_text_id: usize,
}

impl From<&NodeOrigin> for BlockEvalSite {
    fn from(origin: &NodeOrigin) -> Self {
        Self {
            instance: origin.instance_path.to_string(),
            node_text_id: origin.text_id,
        }
    }
}

impl BlockEvalSite {
    /// Qualify a block assertion, supplying its original ID for an unnamed
    /// site.
    pub fn assertion_label(&self, label: &str) -> String {
        let mut result = String::new();
        if !self.instance.is_empty() {
            result.push_str(&self.instance);
            result.push('.');
        }
        if label.is_empty() {
            result.push_str(&format!("node {}", self.node_text_id));
        } else {
            result.push_str(label);
        }
        result
    }
}

/// Cover hits accumulated at one site during a single cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockCoverCount {
    pub site: BlockEvalSite,
    pub label: String,
    pub count: u64,
}

/// One failed bounds assumption encountered during the cycle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockAssumptionFailure {
    pub site: BlockEvalSite,
    pub kind: AssumptionFailureKind,
}

/// Outputs before the edge, updated register values, and events from one step.
#[derive(Debug, Clone)]
pub struct BlockCycleResult {
    pub outputs: Vec<IrValue>,
    pub next_state: BlockState,
    pub trace_messages: Vec<TraceMessage>,
    pub cover_counts: Vec<BlockCoverCount>,
}

/// Runtime contract failures and other diagnostics from the same evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockRuntimeFailure {
    pub assertion_failures: Vec<AssertionFailure>,
    pub assumption_failures: Vec<BlockAssumptionFailure>,
    pub trace_messages: Vec<TraceMessage>,
    pub cover_counts: Vec<BlockCoverCount>,
}

/// Observations collected during one successful clock evaluation.
#[derive(Debug, Clone, Default)]
pub struct BlockCycleEvents {
    pub trace_messages: Vec<TraceMessage>,
    pub cover_counts: Vec<BlockCoverCount>,
}

impl BlockRuntimeFailure {
    /// Report all runtime failures together, or return the cycle's
    /// observations.
    pub fn into_events(self) -> Result<BlockCycleEvents, BlockEvalError> {
        if self.assertion_failures.is_empty() && self.assumption_failures.is_empty() {
            Ok(BlockCycleEvents {
                trace_messages: self.trace_messages,
                cover_counts: self.cover_counts,
            })
        } else {
            Err(BlockEvalError::Runtime(Box::new(self)))
        }
    }
}

/// Preparation, interface or evaluation failure. A failed step leaves its input
/// state intact.
#[derive(Debug, PartialEq, Eq)]
pub enum BlockEvalError {
    Preparation(String),
    UnknownInstance(String),
    ValueCount {
        kind: BlockValueKind,
        expected: usize,
        actual: usize,
    },
    ValueType {
        kind: BlockValueKind,
        name: String,
        expected: Type,
        actual: Type,
    },
    ConflictingWrites {
        register: String,
        first: usize,
        second: usize,
    },
    Runtime(Box<BlockRuntimeFailure>),
}

impl fmt::Display for BlockEvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Preparation(message) => f.write_str(message),
            Self::UnknownInstance(path) => write!(f, "unknown block instance '{path}'"),
            Self::ValueCount {
                kind,
                expected,
                actual,
            } => write!(f, "expected {expected} {kind} values, got {actual}"),
            Self::ValueType {
                kind,
                name,
                expected,
                actual,
            } => write!(f, "{kind} '{name}': expected {expected}, got {actual}"),
            Self::ConflictingWrites {
                register,
                first,
                second,
            } => write!(
                f,
                "register '{register}' has multiple enabled writes (IR node IDs {first} and {second})"
            ),
            Self::Runtime(failure) => {
                write!(f, "block runtime failure")?;
                for assertion in &failure.assertion_failures {
                    write!(
                        f,
                        "\n  assertion '{}': {}",
                        assertion.label, assertion.message
                    )?;
                }
                for assumption in &failure.assumption_failures {
                    write!(f, "\n  {:?} at ", assumption.kind)?;
                    if !assumption.site.instance.is_empty() {
                        write!(f, "{} ", assumption.site.instance)?;
                    }
                    write!(f, "node {}", assumption.site.node_text_id)?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for BlockEvalError {}

/// Pre-edge outputs and pending updates from [`BlockEvaluator::settle`].
/// Outputs are readable even if the edge would fail. Dropping this result
/// discards the pending updates.
#[derive(Debug)]
pub struct BlockSettleResult {
    outputs: Vec<IrValue>,
    next_state: Result<BlockState, BlockEvalError>,
    diagnostics: BlockRuntimeFailure,
}

impl BlockSettleResult {
    /// Read the pre-edge values, in output declaration order.
    pub fn outputs(&self) -> &[IrValue] {
        &self.outputs
    }

    /// Check edge events and return the simultaneous register updates.
    /// Callers that mask hardware assertions during reset must determine
    /// when reset is active. Write conflicts are always checked.
    pub fn commit(mut self, check_assertions: bool) -> Result<BlockCycleResult, BlockEvalError> {
        if !check_assertions {
            self.diagnostics.assertion_failures.clear();
        }
        let events = self.diagnostics.into_events()?;
        Ok(BlockCycleResult {
            outputs: self.outputs,
            next_state: self.next_state?,
            trace_messages: events.trace_messages,
            cover_counts: events.cover_counts,
        })
    }
}

/// Node references into a prepared block for one register, with writes in
/// their original source order even after scheduling.
struct RegisterNodes {
    read: NodeRef,
    writes: Vec<NodeRef>,
}

/// An interpreter for one flattened block and its package functions.
pub struct BlockEvaluator<'p> {
    package: &'p Package,
    block: Block,
    origins: Vec<Option<NodeOrigin>>,
    inputs: Vec<BlockEvalField>,
    outputs: Vec<BlockEvalField>,
    registers: Vec<BlockEvalField>,
    accesses: Vec<RegisterNodes>,
    covers: HashMap<usize, BlockEvalSite>,
}

impl<'p> BlockEvaluator<'p> {
    /// Validate and inline all instances reachable from the selected top.
    pub fn prepare(package: &'p Package, top: &str) -> Result<Self, BlockEvalError> {
        let flat = inline_all_for_evaluation(package, top).map_err(BlockEvalError::Preparation)?;
        let registers = flat.registers;
        let mut block = flat.block;
        let origins = flat.node_origins;
        let fields = |port| BlockEvalField::port(&block, port);
        let inputs = block.input_ports().map(fields).collect();
        let outputs = block.output_ports().map(fields).collect();

        let mut covers = HashMap::new();
        for (node, origin) in block.nodes.iter_mut().zip(&origins) {
            let Some(origin) = origin else {
                continue;
            };
            match &mut node.payload {
                NodePayload::Assert { label, .. } => {
                    *label = BlockEvalSite::from(origin).assertion_label(label);
                }
                NodePayload::Cover { .. } => {
                    covers.insert(node.text_id, BlockEvalSite::from(origin));
                }
                _ => {
                    // Other operations use their origins only for observers
                    // and write conflicts.
                }
            }
        }

        let index = block.register_accesses();
        let mut accesses = Vec::with_capacity(block.registers.len());
        for reg in &block.registers {
            let read = index.read(&reg.name).map_err(BlockEvalError::Preparation)?;
            let mut writes = index
                .writes(&reg.name)
                .map_err(BlockEvalError::Preparation)?
                .to_vec();
            writes.sort_unstable_by_key(|write| {
                origins[write.index]
                    .as_ref()
                    .expect("source register write")
                    .node
                    .index
            });
            accesses.push(RegisterNodes { read, writes });
        }
        Ok(Self {
            package,
            block,
            origins,
            inputs,
            outputs,
            registers,
            accesses,
            covers,
        })
    }

    /// The flattened operations executed each cycle, including package calls.
    pub fn block(&self) -> &Block {
        &self.block
    }

    /// Data inputs in port order, including reset pins. The clock is implicit.
    pub fn inputs(&self) -> &[BlockEvalField] {
        &self.inputs
    }

    /// Outputs in port order.
    pub fn outputs(&self) -> &[BlockEvalField] {
        &self.outputs
    }

    /// Register layout in declaration order, followed by child instances in
    /// preorder.
    pub fn registers(&self) -> &[BlockEvalField] {
        &self.registers
    }

    /// Initialize registers independently of their synchronous reset values.
    pub fn initial_state(&self, init: RegisterInit) -> Result<BlockState, BlockEvalError> {
        BlockState::new(self.registers(), init)
    }

    /// Settle one cycle and return the result of committing its register
    /// writes.
    pub fn step(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
    ) -> Result<BlockCycleResult, BlockEvalError> {
        self.settle(state, inputs)?.commit(true)
    }

    /// Step while observing nodes of the top block using their original node
    /// refs and IDs.
    pub fn step_with_observer(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
        observer: &mut dyn EvalObserver,
    ) -> Result<BlockCycleResult, BlockEvalError> {
        self.step_with_instance_observer(state, inputs, "", observer)
    }

    /// Observe one reachable instance by its qualified path. An empty path
    /// selects the top.
    pub fn step_with_instance_observer(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
        instance: &str,
        observer: &mut dyn EvalObserver,
    ) -> Result<BlockCycleResult, BlockEvalError> {
        self.settle_impl(state, inputs, Some((instance, observer)))?
            .commit(true)
    }

    /// Compute outputs, pending register writes and events without changing
    /// `state`. Call [`BlockSettleResult::commit`] to obtain the next state.
    pub fn settle(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
    ) -> Result<BlockSettleResult, BlockEvalError> {
        self.settle_impl(state, inputs, None)
    }

    /// Bind all old values before executing any operation, then read the
    /// operands of the output and write sinks from the same evaluation.
    fn settle_impl(
        &self,
        state: &BlockState,
        inputs: &[IrValue],
        observer: Option<(&str, &mut dyn EvalObserver)>,
    ) -> Result<BlockSettleResult, BlockEvalError> {
        state.validate(self.registers())?;
        validate_values(BlockValueKind::Input, self.inputs(), inputs)?;
        let ports = self.block.input_ports().zip(inputs);
        let reads = self.accesses.iter().map(|reg| reg.read).zip(state.values());
        let mut observer = observer
            .map(|(path, inner)| BlockObserver::new(self, path, inner))
            .transpose()?;
        let graph = eval_block_graph(
            self.package,
            &self.block,
            ports.chain(reads),
            observer.as_mut().map(|o| o as &mut dyn EvalObserver),
        );
        let outputs = self
            .block
            .output_ports()
            .map(|port| graph.value(self.block.output_value(port)).clone())
            .collect();
        let next_state = self.next_state(&graph);
        let cover_counts = graph
            .cover_counts
            .into_iter()
            .map(|cover| BlockCoverCount {
                site: self
                    .covers
                    .get(&cover.node_text_id)
                    .cloned()
                    .unwrap_or_else(|| {
                        // Ordinary functions have package-wide sites, shared by
                        // all calls.
                        BlockEvalSite {
                            instance: String::new(),
                            node_text_id: cover.node_text_id,
                        }
                    }),
                label: cover.label,
                count: cover.count,
            })
            .collect();
        Ok(BlockSettleResult {
            outputs,
            next_state,
            diagnostics: BlockRuntimeFailure {
                assertion_failures: graph.assertion_failures,
                // The interpreter clamps out-of-bounds reads and ignores
                // out-of-bounds updates even with assumed_in_bounds.
                assumption_failures: Vec::new(),
                trace_messages: graph.trace_messages,
                cover_counts,
            },
        })
    }

    /// Resolve register writes in source order. Reset suppresses both load
    /// enables and write conflicts. A conflict discards all staged values.
    fn next_state(&self, graph: &GraphEvaluation) -> Result<BlockState, BlockEvalError> {
        let bit = |node| graph.value(node).to_bool().expect("verified bits[1]");
        let write_id = |write: NodeRef| {
            self.origins[write.index]
                .as_ref()
                .expect("source register write")
                .text_id
        };
        let active_low = self.block.reset.as_ref().is_some_and(|r| r.active_low);
        let mut values = Vec::with_capacity(self.registers.len());
        for (i, access) in self.accesses.iter().enumerate() {
            let mut selected = None;
            let mut next = graph.value(access.read);
            for &write in &access.writes {
                let NodePayload::RegisterWrite {
                    arg,
                    load_enable,
                    reset,
                    ..
                } = self.block.get_node(write).payload
                else {
                    unreachable!("indexed register write")
                };
                // The verifier requires a shared reset operand on all
                // writes to the register. Its actual driver can be logic.
                if reset.is_some_and(|node| bit(node) != active_low) {
                    next = self.block.registers[i]
                        .reset_value
                        .as_ref()
                        .expect("verified reset value");
                    break;
                }
                if load_enable.is_none_or(bit) {
                    if let Some(first) = selected {
                        return Err(BlockEvalError::ConflictingWrites {
                            register: self.registers[i].name.clone(),
                            first: write_id(first),
                            second: write_id(write),
                        });
                    }
                    selected = Some(write);
                    next = graph.value(arg);
                }
            }
            values.push(next.clone());
        }
        Ok(BlockState { values })
    }
}
