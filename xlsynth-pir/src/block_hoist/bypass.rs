// SPDX-License-Identifier: Apache-2.0

//! Bypass whole signals at a cut. Each retained parent substitutes its
//! actual arguments for bypassed child outputs before inspecting its own
//! ports. The wrapper makes the same substitutions at the emitted module
//! boundary.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{Connection, HoistError, ModuleInstance};
use crate::ir::{Block, BlockPort, NodePayload, NodeRef, Unop};
use crate::ir_utils::{is_observable_effect_root, operands};

/// The original path and wiring choice for a temporary logic port.
pub(super) struct PromotedPin {
    pub path: String,
    pub external: bool,
}

/// Direct connections resolved by the parent of a specialized block.
#[derive(Default)]
pub(super) struct Bypass {
    // Both names are local to this block, before deleting the ports.
    outputs: BTreeMap<String, String>,
    removed_inputs: HashSet<String>,
    // Trace retained feedthroughs for driver sharing without removing the wire.
    feedthroughs: HashMap<String, String>,
}

impl Bypass {
    /// Check whether bypassing removed this pin from the logic interface.
    pub(super) fn is_external(&self, pin: &str) -> bool {
        self.outputs.contains_key(pin) || self.removed_inputs.contains(pin)
    }

    /// Redirect hoisted instance inputs to their drivers and return the
    /// direct connections still needed for original wrapper outputs.
    pub(super) fn finish(&self, instances: &mut [ModuleInstance]) -> BTreeMap<String, Connection> {
        let mut outputs = self.outputs.clone();
        for instance in instances {
            for net in instance.wiring.connections.values_mut() {
                if let Some(driver) = self.outputs.get(&net.port) {
                    outputs.remove(&net.port);
                    net.port.clone_from(driver);
                }
            }
        }
        // The remaining sinks are original outputs of the wrapper.
        outputs
            .into_iter()
            .map(|(pin, net)| (pin, net.into()))
            .collect()
    }
}

/// Collect the non-clock ports that remain on the emitted logic block.
pub(super) fn logic_ports(block: &Block) -> BTreeSet<String> {
    block
        .input_ports()
        .chain(block.output_ports())
        .chain(block.inout_ports())
        .map(|p| block.port_name(p).to_owned())
        .collect()
}

/// Remove direct wrapper connections and merge identical logic outputs.
/// Keep a named feedthrough in PIR even when its endpoints are both ports.
///
/// `children` maps retained instance names to their bypasses. Trace the
/// temporary ports in `promoted` through those connections, update
/// `instances` to use shared ports and return the wiring for the parent.
pub(super) fn bypass(
    block: &mut Block,
    promoted: &HashMap<NodeRef, PromotedPin>,
    children: &HashMap<String, &Bypass>,
    instances: &mut [ModuleInstance],
) -> Result<Bypass, HoistError> {
    let mut result = Bypass::default();
    // An unused external result has no sinks to detach, but its temporary
    // input must still disappear. A named result keeps its input even if idle.
    let mut detached: Vec<_> = block
        .input_ports()
        .filter(|n| promoted.get(n).is_some_and(|pin| pin.external))
        .collect();
    let mut removed = HashSet::new();
    let aliases = reconnect_children(block, children, &mut removed, &mut detached);
    let mut drivers = HashMap::new();
    let mut shared = HashMap::new();
    for output in block.output_ports().collect::<Vec<_>>() {
        let arg = block.output_value(output);
        let driver = trace_driver(block, arg, &aliases)?;
        let source = promoted.get(&driver);
        let sink = promoted.get(&output);
        let Some(pin) = sink.or(source) else {
            continue;
        };

        // All promoted sinks on a net must agree with each other and with
        // the producer, even when the driver is an original block input.
        let mut duplicate = None;
        if let Some(sink) = sink {
            let first = *drivers.entry(driver).or_insert(output);
            let other = source.unwrap_or(&promoted[&first]);
            if sink.external != other.external {
                return Err(HoistError(format!(
                    "'{}' and '{}' share a net but disagree on external wiring",
                    other.path, sink.path
                )));
            }
            duplicate = (first != output).then_some(first);
        }

        let name = block.port_name(output).to_owned();
        if pin.external {
            let NodePayload::InputPort { name: input, .. } = &block.get_node(driver).payload else {
                return Err(HoistError(format!(
                    "'{}' cannot be external: its driver in the remaining logic requires a hoisted port",
                    pin.path
                )));
            };
            result.outputs.insert(name, input.clone());
        } else if let Some(first) = duplicate {
            shared.insert(name, block.port_name(first).to_owned());
        } else {
            if let NodePayload::InputPort { name: input, .. } = &block.get_node(driver).payload {
                result.feedthroughs.insert(name, input.clone());
            }
            continue;
        }
        removed.insert(output);
        detached.push(arg);
        let node = block.get_node_mut(output);
        node.payload = NodePayload::Tuple(Vec::new());
        node.name = None;
    }
    if !shared.is_empty() {
        for instance in instances {
            for net in instance.wiring.connections.values_mut() {
                if let Some(first) = shared.get(&net.port) {
                    net.port.clone_from(first);
                }
            }
        }
    }
    if !detached.is_empty() {
        prune_detached_inputs(block, detached, &mut removed, &mut result, promoted)?;
    }
    for input in block.input_ports() {
        if let Some(pin) = promoted.get(&input)
            && pin.external
        {
            return Err(HoistError(format!(
                "'{}' cannot be external: a consumer in the remaining logic requires a hoisted port",
                pin.path
            )));
        }
    }
    // Reconnecting a child output can introduce a forward reference even
    // when every input still has a consumer.
    block.compact_and_toposort().map_err(HoistError)?;
    Ok(result)
}

/// Trace identities and recorded child feedthroughs without changing PIR.
fn trace_driver(
    block: &Block,
    mut node: NodeRef,
    aliases: &HashMap<NodeRef, NodeRef>,
) -> Result<NodeRef, HoistError> {
    for _ in 0..block.nodes.len() {
        if let NodePayload::Unop(Unop::Identity, next) = block.get_node(node).payload {
            node = next;
        } else if let Some(&next) = aliases.get(&node) {
            node = next;
        } else {
            return Ok(node);
        }
    }
    Err(HoistError(format!("cycle in wiring of '{}'", block.name)))
}

/// Walk back from detached drivers through dead identities and record
/// which inputs the parent can disconnect. Preserve resets needed by
/// registers or observable effects even when they have no explicit users.
fn prune_detached_inputs(
    block: &mut Block,
    mut detached: Vec<NodeRef>,
    removed: &mut HashSet<NodeRef>,
    result: &mut Bypass,
    promoted: &HashMap<NodeRef, PromotedPin>,
) -> Result<(), HoistError> {
    // Only discard inputs whose last use disappeared. An input can also
    // feed arithmetic, a retained instance, a register or an assertion.
    let mut uses = vec![0usize; block.nodes.len()];
    for node in &block.nodes {
        for operand in operands(&node.payload) {
            uses[operand.index] += 1;
        }
    }
    // An unused child output can leave a dangling chain of identities.
    // Only follow real PIR edges when dropping those chains.
    let no_aliases = HashMap::new();
    for (index, node) in block.nodes.iter().enumerate() {
        if uses[index] == 0
            && let NodePayload::Unop(Unop::Identity, arg) = node.payload
            && let Some(pin) = promoted.get(&trace_driver(block, arg, &no_aliases)?)
            && pin.external
        {
            detached.push(NodeRef { index });
        }
    }
    // Only sinks with live unit-valued users need a replacement tuple.
    for &sink in removed.iter() {
        if uses[sink.index] == 0 {
            block.get_node_mut(sink).payload = NodePayload::Nil;
        }
    }
    while let Some(node) = detached.pop() {
        if uses[node.index] != 0 {
            continue;
        }
        match &block.get_node(node).payload {
            NodePayload::Unop(Unop::Identity, arg) => {
                uses[arg.index] -= 1;
                detached.push(*arg);
            }
            NodePayload::InputPort { name, .. } => {
                let name = name.clone();
                if block.reset.as_ref().is_some_and(|r| r.port == node) {
                    // Codegen also uses reset to disable assertions.
                    if block.registers.iter().any(|r| r.reset_value.is_some())
                        || block
                            .nodes
                            .iter()
                            .any(|n| is_observable_effect_root(&n.payload))
                    {
                        continue;
                    }
                    block.reset = None;
                }
                result.removed_inputs.insert(name);
                removed.insert(node);
            }
            _ => continue,
        }
        block.get_node_mut(node).payload = NodePayload::Nil;
    }
    block.ports.retain(|p| match p {
        BlockPort::Input(node) | BlockPort::Output(node) => !removed.contains(node),
        _ => true,
    });
    Ok(())
}

/// Replace removed child outputs with their drivers. Retained feedthroughs
/// contribute aliases for net checks and keep their original PIR edges.
/// For each removed child input, add its sink to `removed` and its driver
/// to `detached` for use counting after all children have been reconnected.
fn reconnect_children(
    block: &mut Block,
    children: &HashMap<String, &Bypass>,
    removed: &mut HashSet<NodeRef>,
    detached: &mut Vec<NodeRef>,
) -> HashMap<NodeRef, NodeRef> {
    let mut aliases = HashMap::new();
    if children.is_empty() {
        return aliases;
    }
    // Collect actuals first: output nodes can precede input nodes in PIR.
    let mut actuals = HashMap::new();
    for (index, node) in block.nodes.iter_mut().enumerate() {
        if let NodePayload::InstantiationInput {
            instantiation,
            port_name,
            arg,
        } = &node.payload
            && let Some(child) = children.get(instantiation)
        {
            actuals.insert((instantiation.clone(), port_name.clone()), *arg);
            if child.removed_inputs.contains(port_name) {
                detached.push(*arg);
                removed.insert(NodeRef { index });
                node.payload = NodePayload::Tuple(Vec::new());
                node.name = None;
            }
        }
    }
    for (index, node) in block.nodes.iter_mut().enumerate() {
        if let NodePayload::InstantiationOutput {
            instantiation,
            port_name,
        } = &node.payload
            && let Some(child) = children.get(instantiation)
        {
            if let Some(input) = child.outputs.get(port_name) {
                let actual = actuals[&(instantiation.clone(), input.clone())];
                node.payload = NodePayload::Unop(Unop::Identity, actual);
            } else if let Some(input) = child.feedthroughs.get(port_name) {
                let actual = actuals[&(instantiation.clone(), input.clone())];
                aliases.insert(NodeRef { index }, actual);
            }
        }
    }
    aliases
}
