// SPDX-License-Identifier: Apache-2.0

//! Find false cycles seen by consumers that schedule one entire IR node at
//! a time. Analyze definitions without expanding the instance tree.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{
    BlockHierarchy, BuilderError, CycleModel, DependencyGraph, FunctionDependencies,
    OutputDependencies, Projection, graph_output_dependencies, verify_graph_acyclic,
};
use crate::ir::{Block, NodePayload, Package, PackageMember, Type};
use crate::ir_utils::{operands, sccs_from_dependencies};

/// Package member index to node indices, in deterministic allocation order.
pub(super) type BlockNodeSites = BTreeMap<usize, BTreeSet<usize>>;

/// Candidate rewrites on feedback paths. Prefer exposing tuple fields before
/// copying a callee, then try calls that ignore some part of a cyclic argument.
#[derive(Default)]
pub(super) struct CycleSites {
    pub(super) projections: BlockNodeSites,
    pub(super) partial_arguments: BlockNodeSites,
    pub(super) tuple_results: BlockNodeSites,
}

/// Find whole-node cycles bottom up. Only cyclic packages need a second,
/// top-down pass to trace spurious dependencies into their children.
pub(super) fn find_false_cycle_sites(
    package: &Package,
    model: CycleModel,
) -> Result<Option<CycleSites>, BuilderError> {
    let blocks = package
        .members
        .iter()
        .enumerate()
        .filter_map(|(i, member)| match member {
            PackageMember::Block(block) => Some((i, block)),
            PackageMember::Function(_) => None,
        });
    let children: HashSet<_> = blocks
        .clone()
        .flat_map(|(_, block)| {
            block
                .instantiations
                .iter()
                .filter_map(|instance| instance.referenced_block())
        })
        .collect();
    // Verified definitions are ordered children before parents. Explicit
    // operands alone are acyclic, so a standalone leaf needs no analysis.
    let mut whole = BlockHierarchy::default();
    let mut cyclic = BTreeMap::new();
    for (index, block) in blocks.clone() {
        let child = children.contains(block.name.as_str());
        if !child && block.instantiations.is_empty() {
            continue;
        }
        let graph = whole.whole_node_graph(block)?;
        if child {
            whole.summaries.insert(
                block.name.clone(),
                graph_output_dependencies(block, &graph)?,
            );
        }
        if !block.instantiations.is_empty() && verify_graph_acyclic(block, &graph).is_err() {
            cyclic.insert(index, graph);
        }
    }
    if cyclic.is_empty() {
        return Ok(None);
    }

    let mut precise = BlockHierarchy {
        model,
        ..BlockHierarchy::default()
    };
    let callees: HashMap<_, _> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Function(function) => Some((function.name.as_str(), function)),
            PackageMember::Block(_) => None,
        })
        .collect();
    let get_fn = |name: &str| callees.get(name).copied();
    let mut functions = FunctionDependencies::new(&get_fn);
    let mut requests: BTreeMap<&str, OutputDependencies> = BTreeMap::new();
    let mut sites = CycleSites::default();
    for (index, block) in blocks.rev() {
        let requested = requests.remove(block.name.as_str());
        let mut graph = if let Some(graph) = cyclic.remove(&index) {
            // Verify every cyclic block under the requested dependency model.
            // A real child dependency can lie on a false cycle. Only descend
            // into child connections absent from its precise summary.
            precise.verify_graph(
                block,
                &|name| package.get_block(name),
                &mut functions,
                &mut BTreeSet::new(),
            )?;
            graph
        } else if requested.is_some() {
            whole.whole_node_graph(block)?
        } else {
            continue;
        };
        if let Some(outputs) = requested {
            graph.close_feedback_paths(block, &outputs);
        }
        let definitions: HashMap<_, _> = block
            .instantiations
            .iter()
            .filter_map(|instance| Some((instance.name.as_str(), instance.referenced_block()?)))
            .collect();
        for component in sccs_from_dependencies(&graph.dependencies)
            .into_iter()
            .filter(|scc| scc.cyclic)
        {
            let members: HashSet<_> = component.nodes.iter().map(|r| r.index).collect();
            let has_tuple = component
                .nodes
                .iter()
                .any(|node| matches!(block.nodes[node.index].payload, NodePayload::Tuple(_)));
            for node in component.nodes {
                let value = &block.nodes[node.index];
                match &value.payload {
                    NodePayload::InstantiationOutput {
                        instantiation,
                        port_name,
                    } => {
                        let child = definitions[instantiation.as_str()];
                        let used = &precise.summaries[child][port_name];
                        for input in graph.cyclic_inputs(block, node.index, &members) {
                            if !used.contains(input) {
                                requests
                                    .entry(child)
                                    .or_default()
                                    .entry(port_name.clone())
                                    .or_default()
                                    .insert(input.to_owned());
                            }
                        }
                    }
                    NodePayload::TupleIndex { .. } if has_tuple => {
                        sites
                            .projections
                            .entry(index)
                            .or_default()
                            .insert(node.index);
                    }
                    NodePayload::Invoke { operands, to_apply } => {
                        if callees[to_apply.as_str()].ffi_proto().is_some() {
                            // The body of a foreign function is not available.
                            continue;
                        }
                        let deps: HashSet<_> = functions
                            .dependencies(node.index, &[], &value.payload)?
                            .into_iter()
                            .filter(|dep| dep.fields.is_empty())
                            .map(|dep| dep.index)
                            .collect();
                        if operands
                            .iter()
                            .any(|arg| members.contains(&arg.index) && !deps.contains(&arg.index))
                        {
                            sites
                                .partial_arguments
                                .entry(index)
                                .or_default()
                                .insert(node.index);
                        } else if matches!(value.ty, Type::Tuple(_)) {
                            sites
                                .tuple_results
                                .entry(index)
                                .or_default()
                                .insert(node.index);
                        }
                    }
                    _ => {
                        // All other operations retain their operands.
                    }
                }
            }
        }
    }
    Ok(Some(sites))
}

impl BlockHierarchy {
    /// Use all explicit operands, including every argument of an invoke.
    fn whole_node_graph(&self, block: &Block) -> Result<DependencyGraph, BuilderError> {
        self.dependency_graph(block, |_, _, payload| {
            Ok(operands(payload)
                .into_iter()
                .map(Projection::whole)
                .collect())
        })
    }
}

impl DependencyGraph {
    /// A child can be acyclic on its own. Add the inverse edge for each
    /// requested port pair so that SCCs include the path through the child.
    fn close_feedback_paths(&mut self, block: &Block, outputs: &OutputDependencies) {
        let inputs: HashMap<_, _> = block
            .input_ports()
            .map(|node| (block.port_name(node), node.index))
            .collect();
        for output in block.output_ports() {
            if let Some(ports) = outputs.get(block.port_name(output)) {
                for input in ports {
                    self.dependencies[inputs[input.as_str()]].push(output.index);
                }
            }
        }
    }

    /// Input ports connected to this instance output on the feedback path.
    fn cyclic_inputs<'a>(
        &self,
        block: &'a Block,
        output: usize,
        members: &HashSet<usize>,
    ) -> impl Iterator<Item = &'a str> {
        self.dependencies[output].iter().filter_map(|&edge| {
            let NodePayload::InstantiationInput { port_name, .. } = &block.nodes[edge].payload
            else {
                unreachable!("instance output edges are input connections");
            };
            members.contains(&edge).then_some(port_name.as_str())
        })
    }
}
