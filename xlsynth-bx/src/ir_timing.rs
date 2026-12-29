// SPDX-License-Identifier: Apache-2.0

//! Check opt-in pipeline stage contracts on verified, unoptimized Block IR.
//!
//! A stage describes the normal data path, not freshness or transaction
//! identity. A disabled register still contributes one stage. It does not
//! necessarily contain the value at its input, which matters for case checks.

use std::collections::BTreeMap;
use std::rc::Rc;
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Binop, Block, NaryOp, NodePayload as Op, NodeRef, Unop};
use xlsynth_pir::ir_utils::{get_sccs, operands};

use crate::ast::{OutputCycles, Type};
use crate::typed::{CheckedBlock, StageCase};

/// Check one block after its children have passed. The signature supplies
/// the contract; all data dependencies come from the lowered graph.
pub(crate) fn check_block(
    block: &Block,
    signature: &CheckedBlock,
    children: &BTreeMap<&str, &CheckedBlock>,
) -> Result<(), String> {
    let check = || {
        let instances = instances(block, children);
        let order = timing_order(block, &instances)?;
        let run = |case| check_stages(block, signature, &instances, &order, case);
        if signature.stage_cases.is_empty() {
            return run(None);
        }
        for case in &signature.stage_cases {
            run(Some(case)).map_err(|error| format!("case ({}): {error}", case.label))?;
        }
        Ok(())
    };
    check().map_err(|error| {
        if signature.is_invariant {
            format!("invariant '{}': {error}", signature.source_name)
        } else if signature.name != signature.source_name {
            format!(
                "block '{}' ({}): {error}",
                signature.source_name, signature.name
            )
        } else {
            format!("block '{}': {error}", signature.name)
        }
    })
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

/// Add timing-only edges from reads to writes and from child outputs to
/// their inputs. Ordinary IR operands do not cross either boundary.
fn timing_order(
    block: &Block,
    instances: &BTreeMap<&str, Instance<'_>>,
) -> Result<Vec<NodeRef>, String> {
    let registers = block.register_accesses();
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
    let mut order = Vec::with_capacity(groups.len());
    for group in groups {
        if group.cyclic {
            for node in group.nodes {
                let through = match &block.get_node(node).payload {
                    Op::RegisterRead { register } => format!("'{register}'"),
                    Op::InstantiationOutput { instantiation, .. } => {
                        format!("instance '{instantiation}'")
                    }
                    _ => continue,
                };
                return Err(format!("timing feedback through {through} is unsupported"));
            }
            return Err("cyclic timing dependency".into());
        }
        order.push(group.nodes[0]);
    }
    Ok(order)
}

/// A constant fits any stage, but does not establish a register's input
/// cycle or the offset of a child instance.
#[derive(Clone, Copy)]
enum Stage {
    Cycle(u64),
    Constant,
}

impl Stage {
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
}

/// Tuple fields can travel through different pipeline stages. Keep them
/// separate until an operation consumes a whole tuple. The optional bits
/// are facts at that stage for this control case only.
#[derive(Clone)]
enum Value {
    Wire(Stage, Option<IrValue>),
    Fields(Rc<[Value]>),
    Untimed,
}

impl Value {
    /// An operation consuming a tuple uses all of its fields together.
    fn stage(&self) -> Result<Stage, String> {
        match self {
            Self::Wire(stage, _) => Ok(*stage),
            Self::Fields(fields) => fields.iter().try_fold(Stage::Constant, |stage, field| {
                stage.join(field.stage()?, "tuple")
            }),
            Self::Untimed => Err("cannot infer output cycle for this expression".into()),
        }
    }

    fn known(&self) -> Option<&IrValue> {
        match self {
            Self::Wire(_, bits) => bits.as_ref(),
            _ => None,
        }
    }

    /// Capture every field under the same enable. Reset and hold can
    /// override the data, so neither may propagate exact case values.
    fn capture(&self, register: &str, enable: Stage, guaranteed: bool) -> Result<Self, String> {
        match self {
            Self::Fields(fields) => fields
                .iter()
                .map(|field| field.capture(register, enable, guaranteed))
                .collect::<Result<Vec<_>, _>>()
                .map(|fields| Self::Fields(fields.into())),
            Self::Wire(data, bits) => {
                let cycle = match (*data, enable) {
                    (Stage::Cycle(data), Stage::Cycle(guard)) if data != guard => {
                        return Err(format!(
                            "write to '{register}' has guard at cycle {guard} and data at cycle {data}"
                        ));
                    }
                    (Stage::Cycle(cycle), _) | (_, Stage::Cycle(cycle)) => cycle,
                    (Stage::Constant, Stage::Constant) => return Ok(Self::Untimed),
                };
                let cycle = cycle
                    .checked_add(1)
                    .ok_or_else(|| format!("cycle offset overflow at '{register}'"))?;
                Ok(Self::Wire(
                    Stage::Cycle(cycle),
                    if guaranteed { bits.clone() } else { None },
                ))
            }
            Self::Untimed => Ok(Self::Untimed),
        }
    }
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
        if let Stage::Cycle(parent) = values[driver.index].stage()? {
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
    Ok(Value::Wire(Stage::Cycle(stage), None))
}

impl OutputCycles {
    /// A case-dependent output has no single stage to export to a parent.
    fn stage_for_port(&self, port: &str) -> Option<u64> {
        match self {
            Self::Uniform(stage) => Some(*stage),
            Self::ByPort(stages) => stages.get(port).copied(),
            Self::CaseCall { .. } => None,
        }
    }
}

/// Propagate stages once in dependency order, before optimization can erase
/// a misaligned operation. Only blocks with output annotations reach here.
fn check_stages(
    block: &Block,
    signature: &CheckedBlock,
    instances: &BTreeMap<&str, Instance<'_>>,
    order: &[NodeRef],
    case: Option<&StageCase>,
) -> Result<(), String> {
    let registers = block.register_accesses();
    let mut values = vec![Value::Untimed; block.nodes.len()];
    for &id in order {
        let op = &block.get_node(id).payload;
        let value = |arg: &NodeRef| &values[arg.index];
        values[id.index] = match op {
            Op::Nil
            | Op::OutputPort { .. }
            | Op::RegisterWrite { .. }
            | Op::InstantiationInput { .. } => continue,
            Op::InputPort { name, .. } => {
                if block.reset.as_ref().is_some_and(|reset| reset.port == id) {
                    continue;
                }
                let cycle = signature.input_cycles.get(name).copied().unwrap_or(0);
                let known = case.and_then(|case| case.inputs.get(name)).cloned();
                Value::Wire(Stage::Cycle(cycle), known)
            }
            Op::Literal(bits) => Value::Wire(Stage::Constant, case.map(|_| bits.clone())),
            Op::Tuple(fields) => {
                Value::Fields(fields.iter().map(|arg| value(arg).clone()).collect())
            }
            Op::TupleIndex { tuple, index } => match value(tuple) {
                Value::Fields(fields) => fields[*index].clone(),
                // Aggregate input ports have a single stage for all fields.
                other => Value::Wire(other.stage()?, None),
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
                let enable = load_enable.as_ref().map(value);
                let guaranteed = reset.is_none()
                    && enable.is_none_or(|en| en.known() == Some(&IrValue::bool(true)));
                let guard = enable.map_or(Ok(Stage::Constant), Value::stage)?;
                value(arg).capture(register, guard, guaranteed)?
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
            Op::Unop(Unop::Not, arg)
                if block
                    .reset
                    .as_ref()
                    .is_some_and(|r| r.active_low && r.port == *arg) =>
            {
                // BX normalizes an active-low reset. It is not timed data.
                continue;
            }
            _ => combinational(op, &values)?,
        };
    }

    let expected = signature.output_cycles.as_ref().expect("annotated block");
    for (index, port) in block.output_ports().enumerate() {
        // An invariant's remaining physical outputs are lemma observations.
        if signature.is_invariant && index != 0 {
            break;
        }
        let name = if signature.is_invariant {
            "out"
        } else {
            block.port_name(port)
        };
        let cycle = case
            .map(|c| c.stage)
            .or_else(|| expected.stage_for_port(name))
            .ok_or_else(|| format!("missing stage for output '{name}'"))?;
        let result = values[block.output_value(port).index]
            .stage()
            .and_then(|stage| {
                if let Stage::Cycle(actual) = stage
                    && actual != cycle
                {
                    return Err(format!("expected cycle {cycle}, got cycle {actual}"));
                }
                Ok(())
            });
        if matches!(signature.result, Type::Named(_) | Type::Tuple(_))
            || matches!(expected, OutputCycles::ByPort(_))
        {
            result.map_err(|error| format!("output '{name}': {error}"))?;
        } else {
            result?;
        }
    }
    Ok(())
}

/// Most operations need all operands at one stage. A known selector or
/// controlling Boolean can instead make a result independent of other inputs.
fn combinational(op: &Op, values: &[Value]) -> Result<Value, String> {
    let value = |arg: &NodeRef| &values[arg.index];
    let mut known = None;
    match op {
        Op::Binop(kind @ (Binop::Eq | Binop::Ne), lhs, rhs) => {
            if let (Some(a), Some(b)) = (value(lhs).known(), value(rhs).known()) {
                known = Some(IrValue::bool((a == b) == (*kind == Binop::Eq)));
            }
        }
        Op::Nary(kind @ (NaryOp::And | NaryOp::Or), args) => {
            // E.g. a true pulse at @1 forces the OR high at @1 regardless
            // of the pulse from a slower path.
            let controlling = IrValue::bool(*kind == NaryOp::Or);
            if let Some(arg) = args
                .iter()
                .find(|arg| value(arg).known() == Some(&controlling))
            {
                return Ok(value(arg).clone());
            }
        }
        Op::Sel {
            selector,
            cases,
            default: None,
        } if cases.len() == 2 => {
            let selector = value(selector);
            let data = if let Some(bit) = selector.known().and_then(|v| v.to_bool().ok()) {
                value(&cases[usize::from(bit)]).stage()?
            } else {
                value(&cases[1])
                    .stage()?
                    .join(value(&cases[0]).stage()?, "select")?
            };
            return Ok(Value::Wire(selector.stage()?.join(data, "select")?, None));
        }
        Op::Binop(..)
        | Op::Nary(..)
        | Op::Unop(..)
        | Op::BitSlice { .. }
        | Op::ZeroExt { .. }
        | Op::SignExt { .. }
        | Op::PrioritySel { .. }
        | Op::Sel { .. } => {}
        _ => {
            return Err(format!(
                "unsupported timing operation '{}'",
                op.get_operator()
            ));
        }
    }
    let stage = operands(op)
        .iter()
        .try_fold(Stage::Constant, |stage, arg| {
            stage.join(value(arg).stage()?, op.get_operator())
        })?;
    Ok(Value::Wire(stage, known))
}
