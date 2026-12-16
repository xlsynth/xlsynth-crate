// SPDX-License-Identifier: Apache-2.0

//! Extract ordinary block instances and describe how to reconnect them.

use std::collections::{BTreeMap, HashMap};

use serde::{Serialize, Serializer};

mod bypass;
use bypass::{Bypass, PromotedPin, bypass, logic_ports};
mod gather;
mod paths;
pub use paths::{
    EmittedModule, HoistSpec, ModuleInstance, ModuleInterface, ModuleManifest, ModulePort,
    PortBinding, hoist_paths,
};

use crate::block_inline::uniquify_name;
use crate::ir::{Block, BlockPort, InstantiationKind, Node, NodePayload, NodeRef, Type};

/// Emitted module and port names must work in both PIR and SystemVerilog.
fn valid_emitted_name(name: &str) -> bool {
    crate::ir_builder::is_valid_identifier(name)
        && xlsynth_vast::is_system_verilog_simple_identifier(name)
}

/// Use the PIR spelling of each model port type in the manifest.
fn serialize_type<S: Serializer>(ty: &Type, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(ty)
}

/// Direction of a port on the original block interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum LogicDirection {
    Input,
    Output,
}

/// A whole wrapper net, or an element of a gathered port (outermost index
/// first).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Connection {
    pub port: String,
    pub indices: Vec<usize>,
}

impl From<String> for Connection {
    fn from(port: String) -> Self {
        Self {
            port,
            indices: Vec::new(),
        }
    }
}

impl Serialize for Connection {
    /// Encode a whole net as its name and an array element as a port with
    /// indices.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        if self.indices.is_empty() {
            return serializer.serialize_str(&self.port);
        }
        let mut value = serializer.serialize_struct("Connection", 2)?;
        value.serialize_field("port", &self.port)?;
        value.serialize_field("indices", &self.indices)?;
        value.end()
    }
}

/// One occurrence relative to the selected top. Both maps are keyed by model
/// pin. Connections name wrapper nets, which may bypass the logic entirely.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HoistedInstance {
    pub path: Vec<String>,
    pub model: String,
    pub clock: BTreeMap<String, String>,
    pub connections: BTreeMap<String, Connection>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub replica_shape: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub replica_indices: Vec<usize>,
}

/// A malformed package, invalid selection, or unsupported hoist boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoistError(String);

impl std::fmt::Display for HoistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HoistError {}

/// Record a model's interface before modifying the hierarchy.
fn model_interface(block: &Block, path: &str) -> Result<ModuleInterface, HoistError> {
    let mut ports = BTreeMap::new();
    for port in &block.ports {
        let (node, direction) = match port {
            BlockPort::Clock(_) => continue,
            BlockPort::Inout(node) => {
                return Err(HoistError(format!(
                    "cannot hoist inout pin '{path}.{}'",
                    block.port_name(*node)
                )));
            }
            BlockPort::Input(node) => (*node, LogicDirection::Input),
            BlockPort::Output(node) => (*node, LogicDirection::Output),
        };
        let name = block.port_name(node);
        let ty = block.port_type(node);
        let Some(width @ 1..) = ty.checked_bit_count().filter(|_| !ty.contains_token()) else {
            return Err(HoistError(format!(
                "expected a nonempty data pin at '{path}.{name}', got {ty}"
            )));
        };
        ports.insert(
            name.to_owned(),
            ModulePort {
                ty: ty.clone(),
                width,
                direction,
            },
        );
    }
    Ok(ModuleInterface {
        clock: block.clock_port_name().map(str::to_owned),
        ports,
    })
}

/// At the cut, the path is empty and each connection still names a model pin.
fn model_instance(name: &str, model: &ModuleInterface) -> HoistedInstance {
    HoistedInstance {
        path: Vec::new(),
        replica_shape: Vec::new(),
        replica_indices: Vec::new(),
        model: name.to_owned(),
        clock: model
            .clock
            .iter()
            .map(|clk| (clk.clone(), clk.clone()))
            .collect(),
        connections: model
            .ports
            .keys()
            .map(|name| (name.clone(), name.clone().into()))
            .collect(),
    }
}

/// One specialization, keyed by the name of its PIR block in the working
/// package. The package owns the block so definitions stay in dependency order.
struct AppliedBlock {
    original: String,
    hoisted: Vec<ModuleInstance>,
    bypass: Bypass,
}

/// How to handle every replica of a selected source site.
enum ChildAction<'a> {
    Hoist(&'a paths::HoistTarget<'a>),
    Retain { implementation: String },
}

/// Apply the selected child actions and propagate their wiring to the parent.
/// `actions` and `instance_groups` use source names. Each retained child
/// selected by an action must already have its implementation in `applied`.
fn apply_block(
    block: &mut Block,
    path: &str,
    actions: &HashMap<&str, ChildAction<'_>>,
    instance_groups: &BTreeMap<String, crate::ir_verify::InstanceGroup>,
    applied: &HashMap<String, AppliedBlock>,
    models: &BTreeMap<String, ModuleInterface>,
    last_id: &mut usize,
) -> Result<AppliedBlock, HoistError> {
    let mut used = block
        .occupied_names()
        .into_iter()
        .map(|name| (name, 1))
        .collect();
    // Verification guarantees exactly one node for every data pin, including
    // unused outputs. Converting it in place preserves users, positions and
    // IDs.
    let mut pins = HashMap::new();
    for (index, node) in block.nodes.iter().enumerate() {
        if let NodePayload::InstantiationInput {
            instantiation,
            port_name,
            ..
        }
        | NodePayload::InstantiationOutput {
            instantiation,
            port_name,
        } = &node.payload
        {
            pins.insert(
                (instantiation.clone(), port_name.clone()),
                NodeRef { index },
            );
        }
    }
    let mut hoisted = Vec::new();
    let mut child_bypasses = HashMap::new();
    let mut promoted_pins = HashMap::new();
    let parent_clock = block.clock_port_name().map(str::to_owned);
    for mut inst in std::mem::take(&mut block.instantiations) {
        let Some((&site, action)) = inst
            .source_name
            .as_deref()
            .and_then(|site| actions.get_key_value(site))
        else {
            block.instantiations.push(inst);
            continue;
        };
        let start = hoisted.len();
        match action {
            ChildAction::Hoist(target) => {
                hoisted.push(ModuleInstance {
                    instance_path: site.to_owned(),
                    wiring: model_instance(&inst.block, &models[&inst.block]),
                    emitted_block: target.emit_block.map(str::to_owned),
                });
            }
            ChildAction::Retain { implementation } => {
                let child = &applied[implementation];
                inst.block.clone_from(implementation);
                child_bypasses.insert(inst.name.clone(), &child.bypass);
                // A shared implementation can occur under several prefixes.
                hoisted.extend(child.hoisted.iter().cloned().map(|mut record| {
                    record.instance_path = format!("{site}.{}", record.instance_path);
                    record
                }));
            }
        }
        if inst.kind != InstantiationKind::Block {
            return Err(HoistError(format!(
                "cannot hoist through external instance '{path}.{}'",
                inst.name
            )));
        }
        // A shared child port appears in more than one manifest record, but
        // PIR requires exactly one connection per port on this instance.
        let mut forwarded = HashMap::<String, String>::new();
        for promoted in &mut hoisted[start..] {
            let record = &mut promoted.wiring;
            record.path.insert(0, inst.name.clone());
            if let Some(index) = &inst.source_replica_index {
                record
                    .replica_shape
                    .splice(..0, instance_groups[site].shape.iter().copied());
                record.replica_indices.splice(..0, index.iter().copied());
            }
            for clock in record.clock.values_mut() {
                *clock = parent_clock
                    .as_ref()
                    .ok_or_else(|| {
                        HoistError(format!(
                            "clocked instance '{path}.{}' requires a parent clock",
                            inst.name
                        ))
                    })?
                    .to_owned();
            }
            for (pin, net) in &mut record.connections {
                let connection = &mut net.port;
                if let Some(name) = forwarded.get(connection) {
                    *connection = name.clone();
                    continue;
                }
                let base = format!("{}__{connection}", inst.name)
                    .replace(|c: char| !c.is_ascii_alphanumeric() && c != '_', "_");
                let name = uniquify_name(&base, &mut used);
                let (port, external) = match action {
                    ChildAction::Hoist(target) => {
                        let node = pins[&(inst.name.clone(), connection.clone())];
                        (
                            expose_pin(block, node, &name),
                            target.external_ports.contains(pin.as_str()),
                        )
                    }
                    ChildAction::Retain { implementation } => {
                        let port = &models[&record.model].ports[pin];
                        (
                            forward_pin(block, last_id, &inst.name, connection, &name, port)?,
                            applied[implementation].bypass.is_external(connection),
                        )
                    }
                };
                let (BlockPort::Input(node) | BlockPort::Output(node)) = port else {
                    unreachable!("only data pins are promoted")
                };
                promoted_pins.insert(
                    node,
                    PromotedPin {
                        path: format!("{path}.{}.{pin}", promoted.instance_path),
                        external,
                    },
                );
                block.ports.push(port);
                forwarded.insert(connection.clone(), name.clone());
                *connection = name;
            }
        }
        if matches!(action, ChildAction::Retain { .. }) {
            block.instantiations.push(inst);
        }
    }
    let bypass = bypass(block, &promoted_pins, &child_bypasses, &mut hoisted)?;
    Ok(AppliedBlock {
        original: block.name.clone(),
        hoisted,
        bypass,
    })
}

/// Swap the pin's role in place so all existing graph edges stay valid.
fn expose_pin(block: &mut Block, node: NodeRef, name: &str) -> BlockPort {
    let data = block.get_node_mut(node);
    data.name = Some(name.to_owned());
    match data.payload {
        NodePayload::InstantiationInput { arg, .. } => {
            data.payload = NodePayload::OutputPort {
                name: name.to_owned(),
                arg,
                sv_type: None,
            };
            BlockPort::Output(node)
        }
        NodePayload::InstantiationOutput { .. } => {
            data.payload = NodePayload::InputPort {
                name: name.to_owned(),
                sv_type: None,
            };
            BlockPort::Input(node)
        }
        _ => unreachable!("indexed instance pin"),
    }
}

/// Append one source and one sink with package-wide IDs in dependency order.
fn forward_pin(
    block: &mut Block,
    last_id: &mut usize,
    instance: &str,
    child_port: &str,
    parent_port: &str,
    port: &ModulePort,
) -> Result<BlockPort, HoistError> {
    let instantiation = instance.to_owned();
    let port_name = child_port.to_owned();
    let name = parent_port.to_owned();
    let mut append = |ty, payload| append_node(block, last_id, ty, payload);
    // A model output enters the remaining logic. A model input leaves it.
    match port.direction {
        LogicDirection::Output => {
            let source = append(
                port.ty.clone(),
                NodePayload::InputPort {
                    name,
                    sv_type: None,
                },
            )?;
            append(
                Type::nil(),
                NodePayload::InstantiationInput {
                    instantiation,
                    port_name,
                    arg: source,
                },
            )?;
            Ok(BlockPort::Input(source))
        }
        LogicDirection::Input => {
            let source = append(
                port.ty.clone(),
                NodePayload::InstantiationOutput {
                    instantiation,
                    port_name,
                },
            )?;
            let sink = append(
                Type::nil(),
                NodePayload::OutputPort {
                    name,
                    arg: source,
                    sv_type: None,
                },
            )?;
            Ok(BlockPort::Output(sink))
        }
    }
}

/// Append a node and advance the package-wide `last_id` shared by all blocks.
fn append_node(
    block: &mut Block,
    last_id: &mut usize,
    ty: Type,
    payload: NodePayload,
) -> Result<NodeRef, HoistError> {
    *last_id = last_id
        .checked_add(1)
        .ok_or_else(|| HoistError("node ID overflow during hoist".into()))?;
    let name = match &payload {
        NodePayload::InputPort { name, .. } | NodePayload::OutputPort { name, .. } => {
            Some(name.clone())
        }
        _ => None,
    };
    let node = NodeRef {
        index: block.nodes.len(),
    };
    block.nodes.push(Node {
        text_id: *last_id,
        name,
        ty,
        payload,
        pos: None,
    });
    Ok(node)
}
