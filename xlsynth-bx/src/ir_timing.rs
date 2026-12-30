// SPDX-License-Identifier: Apache-2.0

//! Fixed-stage timing checks on lowered, unoptimized XLS Block IR.
//!
//! A register's stage describes its normal update path. Holding or resetting
//! the register does not guarantee fresh data or a particular transaction.

use std::collections::BTreeMap;
use std::rc::Rc;
use xlsynth_pir::ir::{Block, NodePayload as Op, NodeRef, RegisterAccesses, Unop};
use xlsynth_pir::ir_utils::{Scc, get_sccs, operands};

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

/// Tuple fields can travel through different pipeline stages. Join them
/// only when an operation consumes the whole value.
#[derive(Clone)]
enum Value {
    Wire(Timing),
    Fields(Rc<[Value]>),
    Untimed,
}

impl Value {
    /// An operation consuming a tuple uses all of its fields together.
    fn stage(&self) -> Result<Timing, String> {
        match self {
            Self::Wire(stage) => Ok(*stage),
            Self::Fields(fields) => fields.iter().try_fold(Timing::Constant, |stage, field| {
                stage.join(field.stage()?, "tuple")
            }),
            Self::Untimed => Err("cannot infer output cycle for this expression".into()),
        }
    }

    /// The same write enable guards every field in a register.
    fn capture(&self, register: &str, enable: Timing) -> Result<Self, String> {
        match self {
            Self::Fields(fields) => {
                let captured = fields
                    .iter()
                    .map(|field| field.capture(register, enable))
                    .collect::<Result<Vec<_>, _>>()?;
                // Keep readable fields like q.data when q.tag has no stage.
                // Reject the register itself only if no field has a stage.
                if captured.iter().all(|field| matches!(field, Self::Untimed)) {
                    Ok(Self::Untimed)
                } else {
                    Ok(Self::Fields(captured.into()))
                }
            }
            Self::Wire(data) => Ok(data
                .capture(register, enable)?
                .map_or(Self::Untimed, Self::Wire)),
            Self::Untimed => Ok(Self::Untimed),
        }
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

/// Each call to the same block can start at a different stage in the parent.
/// All data ports of one call must agree on the same offset.
struct CallTiming<'a> {
    name: &'a str,
    signature: &'a CheckedBlock,
    offset: Option<i128>,
}

impl CallTiming<'_> {
    /// A child input at @1 wired to a parent value at @4 sets the offset to +3.
    fn check_input(&mut self, port: &str, driver: &Value) -> Result<(), String> {
        if self.signature.reset.as_deref() == Some(port) {
            return Ok(());
        }
        let Timing::Cycle(parent_stage) = driver.stage()? else {
            // A constant fits any stage and cannot set the offset.
            return Ok(());
        };
        let child_stage = self.signature.input_cycles.get(port).copied().unwrap_or(0);
        let Some(offset) = self.offset else {
            self.offset = Some(i128::from(parent_stage) - i128::from(child_stage));
            return Ok(());
        };
        let expected = i128::from(child_stage) + offset;
        if expected != i128::from(parent_stage) {
            return Err(format!(
                "instance '{}' input '{port}': expected parent cycle {expected}, got {parent_stage}",
                self.name
            ));
        }
        Ok(())
    }

    /// With the same +3 offset, an output declared at @2 arrives at @5.
    fn output_timing(&self, port: &str) -> Result<Value, String> {
        let Some(offset) = self.offset else {
            // The call has no non-constant input to establish its stage.
            return Ok(Value::Untimed);
        };
        let name = self.name;
        let child_stage = self
            .signature
            .output_cycles
            .as_ref()
            .and_then(|outputs| outputs.stage_for_port(port))
            .ok_or_else(|| format!("instance '{name}.{port}' has no fixed output stage"))?;
        let parent_stage = i128::from(child_stage) + offset;
        let stage = u64::try_from(parent_stage).map_err(|_| {
            format!("instance '{name}.{port}': translated cycle {parent_stage} is out of range")
        })?;
        Ok(Value::Wire(Timing::Cycle(stage)))
    }
}

/// Check a verified, annotated block before optimization.
pub(crate) fn check_block(
    block: &Block,
    contract: &CheckedBlock,
    stage_contracts: &BTreeMap<&str, &CheckedBlock>,
) -> Result<(), String> {
    let mut calls = BTreeMap::new();
    for call in &block.instantiations {
        let name = call.name.as_str();
        let &signature = stage_contracts
            .get(call.block.as_str())
            .ok_or_else(|| format!("instance '{name}' has no timing contract"))?;
        calls.insert(
            name,
            CallTiming {
                name,
                signature,
                offset: None,
            },
        );
    }

    let mut values = vec![Value::Untimed; block.nodes.len()];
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
        values[input.index] = Value::Wire(Timing::Cycle(cycle));
    }

    // Build the read/write lookup once for all registers in this block.
    let registers = block.register_accesses();
    let active_low_reset_port = block
        .reset
        .as_ref()
        .filter(|reset| reset.active_low)
        .map(|reset| reset.port);

    for group in timing_order(block, &registers)? {
        if group.cyclic {
            return Err("feedback is unsupported in timed blocks".into());
        }
        let id = group.nodes[0];
        let op = &block.get_node(id).payload;
        let value = |arg: &NodeRef| &values[arg.index];
        let stage = |arg: &NodeRef| value(arg).stage();
        values[id.index] = match op {
            Op::Nil | Op::InputPort { .. } | Op::OutputPort { .. } | Op::RegisterWrite { .. } => {
                continue;
            }
            Op::InstantiationInput {
                instantiation,
                port_name,
                arg,
            } => {
                let call = calls
                    .get_mut(instantiation.as_str())
                    .expect("verified child call");
                call.check_input(port_name, value(arg))?;
                continue;
            }
            Op::InstantiationOutput {
                instantiation,
                port_name,
            } => calls[instantiation.as_str()].output_timing(port_name)?,
            Op::Literal(_) => Value::Wire(Timing::Constant),
            Op::Tuple(fields) => {
                Value::Fields(fields.iter().map(|arg| value(arg).clone()).collect())
            }
            Op::TupleIndex { tuple, index } => match value(tuple) {
                Value::Fields(fields) => fields[*index].clone(),
                // Aggregate input ports have a single stage for all fields.
                other => other.clone(),
            },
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
                let captured = value(arg).capture(register, guard)?;
                if matches!(captured, Value::Untimed) {
                    return Err(format!(
                        "cannot infer capture cycle for register '{register}'"
                    ));
                }
                captured
            }
            Op::Unop(Unop::Identity, arg) => value(arg).clone(),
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
                Value::Wire(result)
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
            .stage()
            .map_err(|error| format!("{label}{error}"))?;
        if let Timing::Cycle(actual) = stage
            && actual != cycle
        {
            return Err(format!("{label}expected cycle {cycle}, got cycle {actual}"));
        }
    }
    Ok(())
}

/// Visit register writes before reads and each call's inputs before its
/// outputs. These dependencies order the checker, not the hardware.
fn timing_order(block: &Block, registers: &RegisterAccesses<'_>) -> Result<Vec<Scc>, String> {
    // Block IR has a node per port but no call node. Chain the input checks
    // so each output depends on just the last one, even for wide interfaces.
    let mut last_input = BTreeMap::new();
    let mut previous_input = BTreeMap::new();
    if !block.instantiations.is_empty() {
        for (index, node) in block.nodes.iter().enumerate() {
            let Op::InstantiationInput { instantiation, .. } = &node.payload else {
                continue;
            };
            if let Some(previous) = last_input.insert(instantiation.as_str(), NodeRef { index }) {
                previous_input.insert(index, previous);
            }
        }
    }

    get_sccs(&block.graph, |node| match &block.get_node(node).payload {
        // For q := x + y we need the sum's stage before reading q.
        Op::RegisterRead { register } => registers.unique_write(register).ok(),
        Op::InstantiationInput { .. } => previous_input.get(&node.index).copied(),
        Op::InstantiationOutput { instantiation, .. } => {
            last_input.get(instantiation.as_str()).copied()
        }
        _ => None,
    })
    .map_err(|error| error.to_string())
}
