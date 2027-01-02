// SPDX-License-Identifier: Apache-2.0

//! Index the wiring of ordinary PIR block instances.

use std::collections::HashMap;

use crate::ir::{Block, NodeGraph, NodePayload, NodeRef};

/// Caller values for one instance in the callee's data port order.
#[derive(Debug)]
pub struct InstanceBindings {
    /// Arguments of the caller's `instantiation_input` nodes.
    pub inputs: Vec<NodeRef>,
    /// The caller's `instantiation_output` nodes.
    pub outputs: Vec<NodeRef>,
    /// The input connection nodes themselves, used during substitution.
    pub(super) input_nodes: Vec<NodeRef>,
}

impl InstanceBindings {
    /// Find the parent value driving a particular child port, e.g. reset.
    pub(super) fn input_for_port(&self, child: &Block, port: NodeRef) -> Result<NodeRef, String> {
        child
            .input_ports()
            .zip(&self.inputs)
            .find_map(|(p, &value)| (p == port).then_some(value))
            .ok_or_else(|| format!("missing input port {} in '{}'", port.index, child.name))
    }
}

/// Collect the connections once for each declaration in a verified block.
/// The result is parallel to `block.instantiations`, including portless calls.
pub fn instance_bindings<'a>(
    block: &Block,
    lookup: impl Fn(&str) -> Option<&'a Block>,
) -> Result<Vec<InstanceBindings>, String> {
    if block.instantiations.is_empty() {
        return Ok(Vec::new());
    }
    let mut connections = HashMap::new();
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
            && connections
                .insert(
                    (instantiation.as_str(), port_name.as_str()),
                    NodeRef { index },
                )
                .is_some()
        {
            return Err(format!(
                "duplicate connection for '{instantiation}.{port_name}'"
            ));
        }
    }
    let mut instances = Vec::with_capacity(block.instantiations.len());
    for instance in &block.instantiations {
        let child = lookup(&instance.block).ok_or_else(|| {
            format!(
                "missing block '{}' for instance '{}'",
                instance.block, instance.name
            )
        })?;
        let connection = |port| {
            let name = child.port_name(port);
            connections
                .get(&(instance.name.as_str(), name))
                .copied()
                .ok_or_else(|| format!("missing connection for '{}.{name}'", instance.name))
        };
        let input_nodes = child
            .input_ports()
            .map(connection)
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = child
            .output_ports()
            .map(connection)
            .collect::<Result<_, _>>()?;
        let inputs = input_nodes
            .iter()
            .map(|&node| match block.get_node(node).payload {
                NodePayload::InstantiationInput { arg, .. } => Ok(arg),
                _ => Err(format!("invalid input connection at node {}", node.index)),
            })
            .collect::<Result<_, _>>()?;
        instances.push(InstanceBindings {
            inputs,
            outputs,
            input_nodes,
        });
    }
    Ok(instances)
}

/// Additional operand edges for treating each instance as one eager call.
/// One output depends on every input value and the other outputs depend on
/// it. This keeps the number of edges linear in the number of connections.
/// Calls without outputs cannot participate in a cycle.
pub fn instance_dependencies(graph: &NodeGraph) -> HashMap<NodeRef, Vec<NodeRef>> {
    let mut first = HashMap::new();
    let mut dependencies = HashMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if let NodePayload::InstantiationOutput { instantiation, .. } = &node.payload {
            let output = NodeRef { index };
            let anchor = *first.entry(instantiation).or_insert(output);
            if anchor != output {
                dependencies.insert(output, vec![anchor]);
            }
        }
    }
    if first.is_empty() {
        return dependencies;
    }
    for node in &graph.nodes {
        if let NodePayload::InstantiationInput {
            instantiation, arg, ..
        } = &node.payload
            && let Some(&anchor) = first.get(instantiation)
        {
            dependencies.entry(anchor).or_default().push(*arg);
        }
    }
    dependencies
}
