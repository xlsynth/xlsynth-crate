// SPDX-License-Identifier: Apache-2.0

//! Name promoted pins and gather replicas after bypass and driver sharing.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::paths::PortBindings;
use super::{
    Connection, HoistError, HoistedInstance, LogicDirection, ModuleInstance, ModuleInterface,
    ModulePort, PortBinding, append_node,
};
use crate::IrValue;
use crate::ir::{Block, BlockPort, NodePayload, NodeRef, Package, Type};
use crate::ir_rebase_ids::package_max_emitted_node_id;

pub(super) fn gather_ports(
    package: &mut Package,
    models: &BTreeMap<String, ModuleInterface>,
    top_model: &str,
    port_bindings: &PortBindings<'_>,
    instances: &mut [ModuleInstance],
    outputs: &BTreeMap<String, Connection>,
) -> Result<(), HoistError> {
    let mut last_id = package_max_emitted_node_id(package);
    let block = package.get_top_block_mut().unwrap();
    let (ports, replacements) =
        plan_ports(block, models, top_model, port_bindings, instances, outputs)?;
    let mut removed = HashSet::new();
    let mut literals = HashMap::new();
    for port in ports {
        if port.shape.is_empty() {
            let node = block.get_node_mut(port.nodes[0]);
            node.name = Some(port.name.to_owned());
            match &mut node.payload {
                NodePayload::InputPort { name, .. } | NodePayload::OutputPort { name, .. } => {
                    port.name.clone_into(name)
                }
                _ => unreachable!("promoted data port"),
            }
            continue;
        }
        removed.extend(port.nodes.iter().copied());
        match port.pin.direction {
            LogicDirection::Input => pack_output(block, &mut last_id, port)?,
            LogicDirection::Output => {
                unpack_input(block, &mut last_id, &mut literals, port, &replacements)?
            }
        }
    }
    for connection in instances
        .iter_mut()
        .flat_map(|i| i.wiring.connections.values_mut())
    {
        if let Some(element) = replacements.get(&connection.port) {
            connection.clone_from(element);
        }
    }
    if removed.is_empty() {
        return Ok(());
    }
    block.ports.retain(|port| match port {
        BlockPort::Input(node) | BlockPort::Output(node) => !removed.contains(node),
        _ => true,
    });
    let live: HashSet<_> = block
        .nodes
        .iter()
        .flat_map(|n| crate::ir_utils::operands(&n.payload))
        .collect();
    for node in removed {
        let data = block.get_node_mut(node);
        if matches!(data.payload, NodePayload::OutputPort { .. }) {
            data.name = None;
            data.payload = if live.contains(&node) {
                NodePayload::Tuple(Vec::new())
            } else {
                NodePayload::Nil
            };
        }
    }
    block.compact_and_toposort().map_err(HoistError)
}

/// A scalar port or a complete array of pins sorted by replica coordinates.
struct Port<'a> {
    name: &'a str,
    pin: &'a ModulePort,
    shape: &'a [usize],
    nodes: Vec<NodeRef>,
}

/// Resolve names against the unmodified graph so renames can safely swap
/// temporary names and every alias can be checked before changing the IR.
fn plan_ports<'a>(
    block: &Block,
    models: &'a BTreeMap<String, ModuleInterface>,
    top_model: &str,
    port_bindings: &PortBindings<'a>,
    instances: &'a [ModuleInstance],
    outputs: &BTreeMap<String, Connection>,
) -> Result<(Vec<Port<'a>>, HashMap<String, Connection>), HoistError> {
    let mut sites = HashMap::<&str, Vec<&HoistedInstance>>::new();
    for instance in instances.iter() {
        sites
            .entry(&instance.instance_path)
            .or_default()
            .push(&instance.wiring);
    }
    // The temporary names of the promoted ports will all disappear. Other
    // names, including bypassed wrapper nets, must remain available.
    let mut reserved = block.occupied_names();
    let mut promoted = HashMap::new();
    for node in block.input_ports().chain(block.output_ports()) {
        let name = block.port_name(node);
        if !models[top_model].ports.contains_key(name) {
            reserved.remove(name);
            promoted.insert(name.to_owned(), node);
        }
    }
    reserved.extend(models[top_model].ports.keys().cloned());
    for net in instances
        .iter()
        .flat_map(|i| i.wiring.connections.values())
        .chain(outputs.values())
    {
        if !promoted.contains_key(&net.port) {
            reserved.insert(net.port.clone());
        }
    }
    let mut assigned = HashMap::<&str, usize>::new();
    let mut planned = Vec::<Port>::new();
    let mut replacements = HashMap::<String, Connection>::new();
    for instance in instances.iter() {
        let path = instance.instance_path.as_str();
        let Some(mut group) = sites.remove(path) else {
            continue;
        };
        group.sort_by_key(|r| &r.replica_indices);
        let ports = &models[&group[0].model].ports;
        let bindings = port_bindings[&(block.name.as_str(), path)];
        for pin in bindings.keys() {
            if !ports.contains_key(pin) {
                return Err(HoistError(format!(
                    "unknown instance port '{path}.{pin}' in module '{}'",
                    block.name
                )));
            }
        }
        for (pin, port) in ports {
            let binding = bindings.get(pin).ok_or_else(|| {
                HoistError(format!(
                    "missing binding for '{path}.{pin}' in module '{}'",
                    block.name
                ))
            })?;
            let PortBinding::Hoisted(name) = binding else {
                continue;
            };
            let mut nodes: Vec<_> = group
                .iter()
                .map(|r| promoted[&r.connections[pin].port])
                .collect();
            let broadcast = nodes.len() > 1 && nodes.iter().all(|n| *n == nodes[0]);
            if !broadcast && nodes.iter().collect::<HashSet<_>>().len() != nodes.len() {
                return Err(HoistError(format!(
                    "cannot gather '{path}.{pin}': only some replicas share a driver"
                )));
            }
            if !super::valid_emitted_name(name) {
                return Err(HoistError(format!(
                    "invalid port name '{name}' for '{path}.{pin}'"
                )));
            }
            if reserved.contains(name) {
                return Err(HoistError(format!(
                    "port name '{name}' for '{path}.{pin}' collides with an existing name in '{}'",
                    block.name
                )));
            }
            let shape = if broadcast {
                nodes.truncate(1);
                &[][..]
            } else {
                group[0].replica_shape.as_slice()
            };
            // Aliases must agree on both the public name and the exact
            // drivers at every coordinate. Naming cannot merge two signals.
            if let Some(&i) = assigned.get(name.as_str()) {
                if planned[i].shape != shape || planned[i].nodes != nodes {
                    return Err(HoistError(format!(
                        "port '{name}' has different drivers or replica shapes at '{path}.{pin}'"
                    )));
                }
                continue;
            }
            for r in group.iter().take(nodes.len()) {
                let old = &r.connections[pin].port;
                let element = Connection {
                    port: name.clone(),
                    indices: if broadcast {
                        Vec::new()
                    } else {
                        r.replica_indices.clone()
                    },
                };
                if let Some(previous) = replacements.insert(old.clone(), element)
                    && previous.port != *name
                {
                    return Err(HoistError(format!(
                        "conflicting port names '{}' and '{name}' for shared driver at '{path}.{pin}'",
                        previous.port
                    )));
                }
            }
            // Singleton axes cost no extra replicas but still nest the IR
            // type.
            const MAX_REPLICA_RANK: usize = 64;
            if shape.len() > MAX_REPLICA_RANK {
                return Err(HoistError(format!(
                    "cannot gather '{path}.{pin}' across more than {MAX_REPLICA_RANK} replica dimensions"
                )));
            }
            if port.width.checked_mul(nodes.len()).is_none() {
                return Err(HoistError(format!("gathered port '{name}' is too wide")));
            }
            assigned.insert(name, planned.len());
            planned.push(Port {
                name,
                pin: port,
                shape,
                nodes,
            });
        }
    }
    Ok((planned, replacements))
}

/// Build the innermost arrays first. The last coordinate varies fastest.
fn pack_output(block: &mut Block, last_id: &mut usize, port: Port<'_>) -> Result<(), HoistError> {
    let mut ty = port.pin.ty.clone();
    let mut values: Vec<_> = port
        .nodes
        .iter()
        .map(|&node| block.output_value(node))
        .collect();
    for &size in port.shape.iter().rev() {
        ty = Type::new_array(ty, size);
        values = values
            .chunks_exact(size)
            .map(|chunk| {
                append_node(
                    block,
                    last_id,
                    ty.clone(),
                    NodePayload::Array(chunk.to_vec()),
                )
            })
            .collect::<Result<_, _>>()?;
    }
    let output = append_node(
        block,
        last_id,
        Type::nil(),
        NodePayload::OutputPort {
            name: port.name.to_owned(),
            arg: values[0],
            sv_type: None,
        },
    )?;
    block.ports.push(BlockPort::Output(output));

    Ok(())
}

/// Replace each original input in place to preserve all of its users.
fn unpack_input(
    block: &mut Block,
    last_id: &mut usize,
    literals: &mut HashMap<usize, NodeRef>,
    port: Port<'_>,
    replacements: &HashMap<String, Connection>,
) -> Result<(), HoistError> {
    let ty = port
        .shape
        .iter()
        .rev()
        .fold(port.pin.ty.clone(), |ty, &n| Type::new_array(ty, n));
    let array = append_node(
        block,
        last_id,
        ty,
        NodePayload::InputPort {
            name: port.name.to_owned(),
            sv_type: None,
        },
    )?;
    block.ports.push(BlockPort::Input(array));
    for node in port.nodes {
        let indices = replacements[block.port_name(node)]
            .indices
            .iter()
            .map(|&i| index_literal(block, last_id, literals, i))
            .collect::<Result<_, _>>()?;
        let data = block.get_node_mut(node);
        data.name = None;
        data.payload = NodePayload::ArrayIndex {
            array,
            indices,
            assumed_in_bounds: true,
        };
    }

    Ok(())
}

fn index_literal(
    block: &mut Block,
    last_id: &mut usize,
    literals: &mut HashMap<usize, NodeRef>,
    index: usize,
) -> Result<NodeRef, HoistError> {
    if let Some(&literal) = literals.get(&index) {
        return Ok(literal);
    }
    let value = IrValue::make_ubits(64, index as u64).map_err(|e| HoistError(e.to_string()))?;
    let literal = append_node(block, last_id, Type::Bits(64), NodePayload::Literal(value))?;
    literals.insert(index, literal);
    Ok(literal)
}
