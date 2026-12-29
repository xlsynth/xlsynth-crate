// SPDX-License-Identifier: Apache-2.0

//! Fixed-stage timing checks on lowered, unoptimized XLS Block IR.
//!
//! A register's stage describes its normal update path. Holding or resetting
//! the register does not guarantee fresh data or a particular transaction.

use xlsynth_pir::ir::{Block, NodePayload, Unop};
use xlsynth_pir::ir_utils::{get_sccs, operands};

use crate::ast::OutputCycles;
use crate::typed::CheckedBlock;

/// Either a value belongs to a particular cycle, or it is a constant.
#[derive(Clone, Copy)]
enum Timing {
    Cycle(u64),
    Constant,
}

impl Timing {
    /// Combine values used together: cycles must agree, and constants fit any
    /// cycle.
    fn join(a: Option<Self>, b: Option<Self>) -> Result<Option<Self>, (u64, u64)> {
        match (a, b) {
            // x@0 and y@1 cannot be used by the same operation.
            (Some(Self::Cycle(a)), Some(Self::Cycle(b))) if a != b => Err((a, b)),
            // x@2 + 1 is @2; combining two constants stays constant.
            (Some(Self::Constant), other) | (other, Some(Self::Constant)) => Ok(other),
            // Both cycles are known and equal.
            (Some(a), Some(_)) => Ok(Some(a)),
            // At least one value has unknown timing.
            _ => Ok(None),
        }
    }
}

/// If q captures a value at @N, reading q gives @N+1.
fn register_cycle(register: &str, input_cycle: u64) -> Result<u64, String> {
    input_cycle
        .checked_add(1)
        .ok_or_else(|| format!("cycle offset overflow at '{register}'"))
}

/// Check a verified, annotated block before optimization.
pub(crate) fn check_block(block: &Block, contract: &CheckedBlock) -> Result<(), String> {
    // Give every IR node a slot. Start with None (we do not know its cycle),
    // then fill in the input cycles from annotations like `x: u32 @2`.
    let mut timings = vec![None; block.nodes.len()];

    for input in block.input_ports() {
        if block
            .reset
            .as_ref()
            .is_some_and(|reset| reset.port == input)
        {
            continue;
        }
        let cycle = contract
            .input_cycles
            .get(block.port_name(input))
            .copied()
            .unwrap_or(0);
        timings[input.index] = Some(Timing::Cycle(cycle));
    }

    // Build the read/write lookup once for all registers in this block.
    let registers = block.register_accesses();
    let active_low_reset_port = block
        .reset
        .as_ref()
        .filter(|reset| reset.active_low)
        .map(|reset| reset.port);

    // A register read has no operands in Block IR. For timing, it also needs
    // its write to have been visited: q := x + y must check the addition
    // before assigning q its cycle. This adds an edge only to our traversal.
    let write_dependency = |node_ref| match &block.get_node(node_ref).payload {
        NodePayload::RegisterRead { register } => registers.unique_write(register).ok(),
        _ => None,
    };
    let groups = get_sccs(&block.graph, write_dependency).map_err(|error| error.to_string())?;

    for group in groups {
        if group.cyclic {
            return Err("register feedback is unsupported in timed blocks".into());
        }
        let node_ref = group.nodes[0];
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
            // All changing operands of a combinational operation must align.
            op @ (NodePayload::Binop(..)
            | NodePayload::Nary(..)
            | NodePayload::Unop(..)
            | NodePayload::BitSlice { .. }
            | NodePayload::ZeroExt { .. }
            | NodePayload::SignExt { .. }
            | NodePayload::PrioritySel { .. }
            | NodePayload::Sel { .. }) => operands(op)
                .iter()
                .try_fold(Some(Timing::Constant), |cycle, operand| {
                    Timing::join(cycle, timings[operand.index])
                })
                .map_err(|(a, b)| {
                    format!("{} combines cycle {a} with cycle {b}", op.get_operator())
                })?,
            NodePayload::RegisterRead { register } => {
                let write = registers.unique_write(register)?;
                let NodePayload::RegisterWrite {
                    arg,
                    load_enable,
                    reset,
                    ..
                } = &block.get_node(write).payload
                else {
                    unreachable!("register lookup returned a non-write node");
                };

                // No reset is fine, and the block's designated reset port
                // does not need to align with the data. A different signal,
                // such as rst | error, may have timing requirements we do
                // not know how to check yet.
                if let Some(signal) = reset
                    && block.reset.as_ref().map(|reset| reset.port) != Some(*signal)
                {
                    return Err(format!("unsupported reset on register '{register}'"));
                }

                let data = timings[arg.index];
                let capture = match load_enable {
                    // `if en { q := x; }`: en and x meet before the edge.
                    Some(enable) => Timing::join(data, timings[enable.index]).map_err(
                        |(data, enable)| {
                            format!(
                                "write to '{register}' has guard at cycle {enable} and data at cycle {data}"
                            )
                        },
                    )?,
                    None => data,
                };

                match capture {
                    // If q captures x@2, q is @3.
                    Some(Timing::Cycle(cycle)) => {
                        Some(Timing::Cycle(register_cycle(register, cycle)?))
                    }
                    // A constant alone gives us no starting cycle to count
                    // from, and an unknown input stays unknown.
                    Some(Timing::Constant) | None => None,
                }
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
            op => {
                return Err(format!(
                    "unsupported timing operation '{}'",
                    op.get_operator()
                ));
            }
        };
        if timings[node_ref.index].is_none() {
            return Err(format!(
                "cannot infer cycle for {}",
                node.payload.get_operator()
            ));
        }
    }

    let expected = contract.output_cycles.as_ref().expect("annotated block");
    for (index, output) in block.output_ports().enumerate() {
        // Only the first output of an invariant is its predicate.
        if contract.is_invariant && index != 0 {
            break;
        }
        let (cycle, label) = match expected {
            OutputCycles::Uniform(cycle) => (*cycle, String::new()),
            OutputCycles::ByPort(ports) => {
                let name = if contract.is_invariant {
                    "out"
                } else {
                    block.port_name(output)
                };
                let stage = ports
                    .get(name)
                    .ok_or_else(|| format!("missing stage for output '{name}'"))?;
                (*stage, format!("output '{name}': "))
            }
            OutputCycles::CaseCall { .. } => {
                return Err("case-dependent output stages are unsupported".into());
            }
        };
        let value = block.output_value(output);
        match timings[value.index] {
            Some(Timing::Cycle(actual)) if actual != cycle => {
                return Err(format!("{label}expected cycle {cycle}, got cycle {actual}"));
            }
            Some(Timing::Cycle(_) | Timing::Constant) => {}
            None => {
                return Err(format!(
                    "{label}cannot infer output cycle for this expression"
                ));
            }
        }
    }
    Ok(())
}
