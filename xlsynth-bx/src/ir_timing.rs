// SPDX-License-Identifier: Apache-2.0

//! Fixed-stage timing checks on lowered, unoptimized XLS Block IR.
//!
//! A register's stage describes its normal update path. Holding or resetting
//! the register does not guarantee fresh data or a particular transaction.

use xlsynth_pir::ir::{Block, NodePayload as Op, NodeRef, Unop};
use xlsynth_pir::ir_utils::{get_sccs, operands};

use crate::ast::{OutputCycles, Type};
use crate::typed::CheckedBlock;

/// A constant fits any stage, but does not establish a register's input cycle.
#[derive(Clone, Copy)]
enum Timing {
    Cycle(u64),
    Constant,
}

impl Timing {
    /// Values consumed by the same operation must arrive together.
    fn join(self, other: Self, op: &str) -> Result<Self, String> {
        match (self, other) {
            (Self::Cycle(a), Self::Cycle(b)) if a != b => {
                Err(format!("{op} combines cycle {a} with cycle {b}"))
            }
            (Self::Constant, other) => Ok(other),
            _ => Ok(self),
        }
    }

    /// Data and enable must meet at the same edge. Two constants give
    /// us no input stage to count from, so the capture stage is unknown.
    fn capture(self, register: &str, enable: Self) -> Result<Option<Self>, String> {
        let cycle = match (self, enable) {
            (Self::Cycle(data), Self::Cycle(guard)) if data != guard => {
                return Err(format!(
                    "write to '{register}' has guard at cycle {guard} and data at cycle {data}"
                ));
            }
            (Self::Cycle(cycle), _) | (_, Self::Cycle(cycle)) => cycle,
            (Self::Constant, Self::Constant) => return Ok(None),
        };
        let next = cycle
            .checked_add(1)
            .ok_or_else(|| format!("cycle offset overflow at '{register}'"))?;
        Ok(Some(Self::Cycle(next)))
    }
}

impl OutputCycles {
    /// Look up the fixed stage promised for one physical output.
    fn stage_for_port(&self, port: &str) -> Option<u64> {
        match self {
            Self::Uniform(stage) => Some(*stage),
            Self::ByPort(stages) => stages.get(port).copied(),
        }
    }
}

/// Check a verified, annotated block before optimization.
pub(crate) fn check_block(block: &Block, contract: &CheckedBlock) -> Result<(), String> {
    let mut values = vec![None; block.nodes.len()];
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
        values[input.index] = Some(Timing::Cycle(cycle));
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
        Op::RegisterRead { register } => registers.unique_write(register).ok(),
        _ => None,
    };
    let groups = get_sccs(&block.graph, write_dependency).map_err(|error| error.to_string())?;

    for group in groups {
        if group.cyclic {
            return Err("feedback is unsupported in timed blocks".into());
        }
        let id = group.nodes[0];
        let op = &block.get_node(id).payload;
        let stage = |arg: &NodeRef| values[arg.index].ok_or("cannot infer operand cycle");
        values[id.index] = match op {
            Op::Nil | Op::InputPort { .. } | Op::OutputPort { .. } | Op::RegisterWrite { .. } => {
                continue;
            }
            Op::Literal(_) => Some(Timing::Constant),
            Op::RegisterRead { register } => {
                let write = registers.unique_write(register)?;
                let Op::RegisterWrite {
                    arg,
                    load_enable,
                    reset,
                    ..
                } = &block.get_node(write).payload
                else {
                    unreachable!("register lookup returned a non-write node");
                };
                if let Some(signal) = reset
                    && block.reset.as_ref().map(|reset| reset.port) != Some(*signal)
                {
                    return Err(format!("unsupported reset on register '{register}'"));
                }
                let guard = load_enable
                    .as_ref()
                    .map(stage)
                    .transpose()?
                    .unwrap_or(Timing::Constant);
                let captured = stage(arg)?.capture(register, guard)?;
                if captured.is_none() {
                    return Err(format!(
                        "cannot infer capture cycle for register '{register}'"
                    ));
                }
                captured
            }
            Op::Unop(Unop::Not, arg) if Some(*arg) == active_low_reset_port => {
                // BX normalizes an active-low reset with !rst_n. This is
                // still a reset control, not a value with a pipeline cycle.
                // Leave its timing unknown if ordinary logic uses it.
                continue;
            }
            Op::Binop(..)
            | Op::Nary(..)
            | Op::Unop(..)
            | Op::BitSlice { .. }
            | Op::ZeroExt { .. }
            | Op::SignExt { .. }
            | Op::PrioritySel { .. }
            | Op::Sel { .. } => {
                let result = operands(op).iter().try_fold(Timing::Constant, |acc, arg| {
                    acc.join(stage(arg)?, op.get_operator())
                })?;
                Some(result)
            }
            _ => {
                return Err(format!(
                    "unsupported timing operation '{}'",
                    op.get_operator()
                ));
            }
        };
    }

    let expected = contract.output_cycles.as_ref().expect("annotated block");
    for (index, output) in block.output_ports().enumerate() {
        // Only the first output of an invariant is its predicate.
        if contract.is_invariant && index != 0 {
            break;
        }

        let name = if contract.is_invariant {
            "out"
        } else {
            block.port_name(output)
        };
        let cycle = expected
            .stage_for_port(name)
            .ok_or_else(|| format!("missing stage for output '{name}'"))?;
        let label = if matches!(contract.result, Type::Named(_) | Type::Tuple(_))
            || matches!(expected, OutputCycles::ByPort(_))
        {
            format!("output '{name}': ")
        } else {
            String::new()
        };
        let value = block.output_value(output);
        let stage = values[value.index]
            .ok_or_else(|| format!("{label}cannot infer output cycle for this expression"))?;
        if let Timing::Cycle(actual) = stage
            && actual != cycle
        {
            return Err(format!("{label}expected cycle {cycle}, got cycle {actual}"));
        }
    }
    Ok(())
}
