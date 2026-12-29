// SPDX-License-Identifier: Apache-2.0

//! Experimental timing checks on lowered, unoptimized XLS Block IR.
//!
//! A register's stage describes its normal update path. Holding or resetting
//! the register does not guarantee fresh data or a particular transaction.

use std::collections::BTreeMap;
use xlsynth_pir::ir::{Binop, Block, NodePayload, NodeRef, RegisterAccesses, Unop};
use xlsynth_pir::ir_utils::{Scc, Users, compute_users, get_sccs};

use crate::ast::OutputCycles;

/// The input and output cycles promised in the BX block's signature.
pub(crate) struct Contract<'a> {
    pub input_cycles: &'a BTreeMap<String, u64>,
    pub output_cycles: &'a OutputCycles,
}

/// Whether the experimental checker could verify this block's contract.
#[derive(Debug, Eq, PartialEq)]
pub(crate) enum CheckResult {
    /// We could check every operation, and every output matches its promise.
    Checked,
    /// We do not know enough to check the entire block yet.
    Unsupported,
}

/// IR nodes that the timing checker analyzes together.
enum TimingGroup {
    /// An ordinary node with no feedback.
    Node(NodeRef),
    /// Nodes participating in a feedback loop, including a self-loop.
    Feedback(Vec<NodeRef>),
}

impl From<Scc> for TimingGroup {
    fn from(group: Scc) -> Self {
        if group.cyclic {
            Self::Feedback(group.nodes)
        } else {
            // An acyclic strongly connected component has exactly one node.
            Self::Node(group.nodes[0])
        }
    }
}

/// A value's cycle, a constant, or historical register state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Timing {
    Cycle(u64),
    Constant,
    /// An old register value used inside its feedback group.
    Historical,
}

impl Timing {
    /// Combine values used together: cycles must agree, and constants fit any
    /// cycle.
    fn join(a: Option<Self>, b: Option<Self>) -> Result<Option<Self>, (u64, u64)> {
        let (Some(a), Some(b)) = (a, b) else {
            // Without both timings, we cannot infer the result.
            return Ok(None);
        };

        match (a, b) {
            // Historical state requires a feedback-specific rule. Do not
            // treat it as a constant or let it acquire an ordinary cycle.
            (Self::Historical, _) | (_, Self::Historical) => Ok(None),
            // x@0 and y@1 cannot be used by the same operation.
            (Self::Cycle(a), Self::Cycle(b)) if a != b => Err((a, b)),
            // x@2 + 1 is @2; combining two constants stays constant.
            (Self::Constant, other) | (other, Self::Constant) => Ok(Some(other)),
            // Both cycles are known and equal.
            (Self::Cycle(cycle), Self::Cycle(_)) => Ok(Some(Self::Cycle(cycle))),
        }
    }

    /// Inside a feedback group, old state can combine with new data. A timed
    /// operand anchors the update; state and constants alone cannot do so.
    pub(super) fn join_feedback(
        a: Option<Self>,
        b: Option<Self>,
    ) -> Result<Option<Self>, (u64, u64)> {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };

        match (a, b) {
            // q := q + x, with x@0: the old q is allowed, and x anchors
            // the update calculation at @0. The operand order can be reversed.
            (Self::Historical, Self::Cycle(cycle)) | (Self::Cycle(cycle), Self::Historical) => {
                Ok(Some(Self::Cycle(cycle)))
            }
            // q + 1 or q + q: there is still only old state, so we have
            // no new timed input from which to infer an update stage.
            (Self::Historical, Self::Constant | Self::Historical)
            | (Self::Constant, Self::Historical) => Ok(Some(Self::Historical)),
            // x@0 + y@0 is @0; x@0 + y@2 is an error, as in ordinary logic.
            _ => Self::join(Some(a), Some(b)),
        }
    }
}

/// If q captures a value at @N, reading q gives @N+1.
pub(super) fn register_cycle(register: &str, input_cycle: u64) -> Result<u64, String> {
    input_cycle
        .checked_add(1)
        .ok_or_else(|| format!("cycle offset overflow at register '{register}'"))
}

/// Check whether a block's operations and outputs have the promised timing.
/// The block must already have passed PIR's structural verification.
pub(crate) fn check_block(block: &Block, contract: &Contract<'_>) -> Result<CheckResult, String> {
    let OutputCycles::Uniform(expected) = contract.output_cycles else {
        // For now we only support signatures like `-> u32 @2`.
        // Each output having its own cycle, or a cycle chosen by a function,
        // will need separate rules.
        return Ok(CheckResult::Unsupported);
    };

    // Give every IR node a slot. Start with None (we do not know its cycle),
    // then fill in the input cycles from annotations like `x: u32 @2`.
    let mut timings = vec![None; block.nodes.len()];

    for input in block.input_ports() {
        timings[input.index] = contract
            .input_cycles
            .get(block.port_name(input))
            .copied()
            .map(Timing::Cycle);
    }

    // Build the read/write lookup once for all registers in this block.
    let registers = block.register_accesses();
    let active_low_reset_port = block
        .reset
        .as_ref()
        .filter(|reset| reset.active_low)
        .map(|reset| reset.port);
    let mut result = CheckResult::Checked;

    // A register read has no operands in Block IR. For timing, it also needs
    // its write to have been visited: q := x + y must check the addition
    // before assigning q its cycle. This adds an edge only to our traversal.
    let write_dependency = |node_ref| match &block.get_node(node_ref).payload {
        NodePayload::RegisterRead { register } => registers.unique_write(register).ok(),
        _ => None,
    };
    let groups = get_sccs(&block.graph, write_dependency).map_err(|error| error.to_string())?;
    // The graph is unchanged throughout checking. Build its consumer map only
    // if feedback needs it, and reuse it for any later feedback groups.
    let mut users = None;

    for group in groups {
        let node_ref = match TimingGroup::from(group) {
            TimingGroup::Node(node) => node,
            TimingGroup::Feedback(nodes) => {
                let users = users.get_or_insert_with(|| compute_users(&block.graph));
                match check_feedback(block, &nodes, &registers, users, &mut timings)? {
                    CheckResult::Checked => continue,
                    CheckResult::Unsupported => return Ok(CheckResult::Unsupported),
                }
            }
        };
        let node = block.get_node(node_ref);

        timings[node_ref.index] = match &node.payload {
            // `u32:1` is available in every cycle.
            NodePayload::Literal(_) => Some(Timing::Constant),
            NodePayload::Unop(Unop::Not, arg) if Some(*arg) == active_low_reset_port => {
                // BX normalizes an active-low reset with !rst_n. This is
                // still a reset control, not a value with a pipeline cycle.
                // Leave its timing unknown if ordinary logic uses it.
                continue;
            }
            // Addition, comparison, and other two-input operations all need
            // their changing inputs to belong to the same cycle.
            NodePayload::Binop(_, lhs, rhs) => Timing::join(timings[lhs.index], timings[rhs.index])
                .map_err(|(a, b)| {
                    format!(
                        "timing mismatch at {}.{}: operands are at stages {a} and {b}",
                        node.payload.get_operator(),
                        node.text_id
                    )
                })?,
            // Nested `if` guards become an AND of their conditions. AND, OR,
            // and XOR can have any number of operands; all must align.
            NodePayload::Nary(_, operands) => operands
                .iter()
                .try_fold(Some(Timing::Constant), |cycle, operand| {
                    Timing::join(cycle, timings[operand.index])
                })
                .map_err(|(a, b)| {
                    format!(
                        "timing mismatch at {}.{}: operands are at stages {a} and {b}",
                        node.payload.get_operator(),
                        node.text_id
                    )
                })?,
            NodePayload::RegisterRead { register } => {
                let Ok(write) = registers.unique_write(register) else {
                    // We need exactly one write. Multiple enabled writes are
                    // valid hardware, but we cannot check them yet.
                    result = CheckResult::Unsupported;
                    continue;
                };
                capture_cycle(block, register, write, &timings)?.map(Timing::Cycle)
            }
            NodePayload::RegisterWrite { .. } => {
                // A verified block has one read for every register. That read
                // checks this write's data and adds the register's cycle.
                continue;
            }
            NodePayload::Nil | NodePayload::InputPort { .. } | NodePayload::OutputPort { .. } => {
                // Nil is an empty graph slot (index 0, or a deleted node),
                // not hardware. Inputs were handled above; outputs are
                // checked below against the values connected to them.
                continue;
            }
            _ => {
                // We have not written a rule for this operation yet. Even if
                // nobody uses its result, we cannot say the whole block passed.
                result = CheckResult::Unsupported;
                continue;
            }
        };

        if timings[node_ref.index].is_none() {
            // An unchecked operation means we cannot report Checked, even if
            // the final output happens to have a known cycle.
            result = CheckResult::Unsupported;
        }
    }

    // For `output_port(add(x, y))`, check the addition's cycle. The output
    // port itself just connects that value to the outside of the block.
    let mut outputs = block.output_ports().peekable();
    if outputs.peek().is_none() {
        return Ok(CheckResult::Unsupported);
    }

    for output in outputs {
        let value = block.output_value(output);

        match timings[value.index] {
            // The signature promised @2, for example, but this value is @1.
            Some(Timing::Cycle(actual)) if actual != *expected => {
                return Err(format!(
                    "output '{}' is at stage {actual}, expected stage {expected}",
                    block.port_name(output)
                ));
            }
            Some(Timing::Cycle(_) | Timing::Constant) => {
                // This output matches its promise, or is a constant that can
                // be used in any cycle.
            }
            // Keep checking other outputs: one may have a definite error.
            Some(Timing::Historical) | None => result = CheckResult::Unsupported,
        }
    }

    Ok(result)
}

/// Check a register's reset and enable, then advance its data by one cycle.
fn capture_cycle(
    block: &Block,
    register: &str,
    write: NodeRef,
    timings: &[Option<Timing>],
) -> Result<Option<u64>, String> {
    let NodePayload::RegisterWrite {
        arg,
        load_enable,
        reset,
        ..
    } = &block.get_node(write).payload
    else {
        unreachable!("register lookup returned a non-write node");
    };

    // No reset is fine, and the block's designated reset port does not need
    // to align with the data. A different signal, such as rst | error, may
    // have timing requirements we do not know how to check yet.
    if let Some(signal) = reset
        && block.reset.as_ref().map(|reset| reset.port) != Some(*signal)
    {
        return Ok(None);
    }

    let data = timings[arg.index];
    let capture = match load_enable {
        // `if en { q := x; }`: en and x meet before the edge.
        Some(enable) => Timing::join(data, timings[enable.index]).map_err(|(data, enable)| {
            format!("write to '{register}' has enable at stage {enable} and data at stage {data}")
        })?,
        None => data,
    };

    match capture {
        // If q captures x@2, q is @3.
        Some(Timing::Cycle(cycle)) => register_cycle(register, cycle).map(Some),
        // Constant or historical state alone cannot anchor an update stage.
        Some(Timing::Constant | Timing::Historical) | None => Ok(None),
    }
}

/// Check a feedback group, treating its register read as historical state.
fn check_feedback(
    block: &Block,
    nodes: &[NodeRef],
    registers: &RegisterAccesses<'_>,
    users: &Users,
    timings: &mut [Option<Timing>],
) -> Result<CheckResult, String> {
    // For q := q + x, this group contains read(q), add, and write(q).
    // Find the read: it supplies q's old state to the addition, rather
    // than a new value from this update.
    let mut reads = nodes
        .iter()
        .filter_map(|&node| match &block.get_node(node).payload {
            NodePayload::RegisterRead { register } => Some((node, register)),
            _ => None,
        });
    let Some((read, register)) = reads.next() else {
        return Ok(CheckResult::Unsupported);
    };
    // A second register read means the loop involves multiple registers,
    // which needs a more general feedback rule.
    if reads.next().is_some() {
        return Ok(CheckResult::Unsupported);
    }

    // For q := q + x, look up write(q). Its data argument points to add(q,x).
    let Ok(write) = registers.unique_write(register) else {
        return Ok(CheckResult::Unsupported);
    };
    let NodePayload::RegisterWrite { arg: update, .. } = &block.get_node(write).payload else {
        unreachable!("register lookup returned a non-write node");
    };

    // Only certify a group when these are all of its nodes. More complicated
    // expressions or feedback through a guard need their own traversal.
    if nodes.len() != 3 || !nodes.contains(&write) || !nodes.contains(update) {
        return Ok(CheckResult::Unsupported);
    }

    // q := q + x is supported, but exposing the addition itself (for example,
    // returning `next` after q := next) would let a feedback-only timing
    // judgment escape the group. Only write(q) may consume that addition.
    let Some(consumers) = users.get(update) else {
        return Ok(CheckResult::Unsupported);
    };
    if consumers.iter().any(|&consumer| consumer != write) {
        return Ok(CheckResult::Unsupported);
    }

    // While checking this group, q is historical state. After inferring the
    // update stage, replace it with q's ordinary cycle for outside users.
    timings[read.index] = Some(Timing::Historical);

    // Start with a directly captured addition: for q := q + x with x@0,
    // Historical + Cycle(0) gives the addition Cycle(0).
    let node = block.get_node(*update);
    let NodePayload::Binop(Binop::Add, lhs, rhs) = &node.payload else {
        return Ok(CheckResult::Unsupported);
    };
    let timing =
        Timing::join_feedback(timings[lhs.index], timings[rhs.index]).map_err(|(a, b)| {
            format!(
                "timing mismatch at {}.{}: operands are at stages {a} and {b}",
                node.payload.get_operator(),
                node.text_id
            )
        })?;
    timings[update.index] = timing;

    // For q := q + x with x@0, the addition is @0 and q's update is @1.
    // Replace Historical before checking any nodes outside this group.
    let Some(cycle) = capture_cycle(block, register, write, timings)? else {
        return Ok(CheckResult::Unsupported);
    };
    timings[read.index] = Some(Timing::Cycle(cycle));
    Ok(CheckResult::Checked)
}
