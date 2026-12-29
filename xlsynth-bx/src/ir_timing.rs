// SPDX-License-Identifier: Apache-2.0

//! Fixed-stage timing checks on lowered, unoptimized XLS Block IR.
//!
//! A register's stage describes its normal update path. Holding or resetting
//! the register does not guarantee fresh data or a particular transaction.

use std::collections::BTreeMap;
use std::rc::Rc;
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

    /// Data and enable must meet at the same edge.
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
            Self::Fields(fields) => fields
                .iter()
                .map(|field| field.capture(register, enable))
                .collect::<Result<Vec<_>, _>>()
                .map(|fields| Self::Fields(fields.into())),
            Self::Wire(data) => Ok(data
                .capture(register, enable)?
                .map_or(Self::Untimed, Self::Wire)),
            Self::Untimed => Ok(Self::Untimed),
        }
    }
}

/// An instance's input drivers and the contract of the instantiated block.
struct Instance<'a> {
    child: Option<&'a CheckedBlock>,
    inputs: BTreeMap<&'a str, NodeRef>,
}

/// Group the separate IR input and output nodes by physical instance name.
fn instances<'a>(
    block: &'a Block,
    children: &BTreeMap<&str, &'a CheckedBlock>,
) -> BTreeMap<&'a str, Instance<'a>> {
    let mut instances = BTreeMap::new();
    for inst in &block.instantiations {
        instances.insert(
            inst.name.as_str(),
            Instance {
                child: children.get(inst.block.as_str()).copied(),
                inputs: BTreeMap::new(),
            },
        );
    }
    for node in &block.nodes {
        if let Op::InstantiationInput {
            instantiation,
            port_name,
            arg,
        } = &node.payload
        {
            instances
                .get_mut(instantiation.as_str())
                .expect("verified instance")
                .inputs
                .insert(port_name, *arg);
        }
    }
    instances
}

/// One signed offset translates the child's entire contract. For example,
/// connecting a child input at @3 to a parent input at @0 sets offset -3.
fn child_output(
    name: &str,
    instance: &Instance<'_>,
    port: &str,
    values: &[Value],
) -> Result<Value, String> {
    let Some(child) = instance.child else {
        return Err(format!("instance '{name}' has no timing contract"));
    };
    let mut offset = None;
    for param in &child.params {
        let driver = instance.inputs[param.name.as_str()];
        if let Timing::Cycle(parent) = values[driver.index].stage()? {
            let local = i128::from(child.input_cycles.get(&param.name).copied().unwrap_or(0));
            let delta = *offset.get_or_insert(i128::from(parent) - local);
            if local + delta != i128::from(parent) {
                return Err(format!(
                    "instance '{name}' input '{}': expected parent cycle {}, got {parent}",
                    param.name,
                    local + delta
                ));
            }
        }
    }
    let local = child
        .output_cycles
        .as_ref()
        .and_then(|cycles| cycles.stage_for_port(port))
        .ok_or_else(|| format!("instance '{name}.{port}' has no fixed output stage"))?;
    let Some(offset) = offset else {
        return Ok(Value::Untimed);
    };
    let translated = i128::from(local) + offset;
    let stage = u64::try_from(translated).map_err(|_| {
        format!("instance '{name}.{port}': translated cycle {translated} is out of range")
    })?;
    Ok(Value::Wire(Timing::Cycle(stage)))
}

impl OutputCycles {
    /// Look up the fixed stage promised for one physical output.
    fn stage_for_port(&self, port: &str) -> Option<u64> {
        match self {
            Self::Uniform(stage) => Some(*stage),
            Self::ByPort(stages) => stages.get(port).copied(),
            Self::CaseCall { .. } => None,
        }
    }
}

/// Check a verified, annotated block before optimization.
pub(crate) fn check_block(
    block: &Block,
    contract: &CheckedBlock,
    children: &BTreeMap<&str, &CheckedBlock>,
) -> Result<(), String> {
    let instances = instances(block, children);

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

    // A register read has no operands in Block IR. For timing, it also needs
    // its write to have been visited: q := x + y must check the addition
    // before assigning q its cycle. This adds an edge only to our traversal.
    // Likewise, an instance's output needs its input drivers first.
    let groups = get_sccs(&block.graph, |node| match &block.get_node(node).payload {
        Op::RegisterRead { register } => registers
            .unique_write(register)
            .into_iter()
            .collect::<Vec<_>>(),
        Op::InstantiationOutput { instantiation, .. } => instances[instantiation.as_str()]
            .inputs
            .values()
            .copied()
            .collect(),
        _ => Vec::new(),
    })
    .map_err(|error| error.to_string())?;

    for group in groups {
        if group.cyclic {
            return Err("feedback is unsupported in timed blocks".into());
        }
        let id = group.nodes[0];
        let op = &block.get_node(id).payload;
        let value = |arg: &NodeRef| &values[arg.index];
        let stage = |arg: &NodeRef| value(arg).stage();
        values[id.index] = match op {
            Op::Nil
            | Op::InputPort { .. }
            | Op::OutputPort { .. }
            | Op::RegisterWrite { .. }
            | Op::InstantiationInput { .. } => continue,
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
                value(arg).capture(register, guard)?
            }
            Op::InstantiationOutput {
                instantiation,
                port_name,
            } => child_output(
                instantiation,
                &instances[instantiation.as_str()],
                port_name,
                &values,
            )?,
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
