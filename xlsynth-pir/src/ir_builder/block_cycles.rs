// SPDX-License-Identifier: Apache-2.0

//! Hierarchical combinational dependencies without cloning or expanding blocks.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{BlockCycleConnection, BlockCycleStep, BuilderError};
use crate::ir::{Block, BlockPort, InstantiationKind, NodePayload, NodeRef, Package};
use crate::ir_utils::operands;

type InputDependencies = BTreeSet<String>;
type OutputDependencies = BTreeMap<String, InputDependencies>;

// Bound summaries retained between independent append operations.
const MAX_RETAINED_DEPENDENCY_ENTRIES: usize = 131_072;

/// Caches ordinary output-to-input dependencies for each verified block.
#[derive(Default)]
pub(crate) struct BlockHierarchy {
    summaries: BTreeMap<String, OutputDependencies>,
    dependency_entries: usize,
}

/// Checks implicit instance connections as well as explicit graph edges.
///
/// Each distinct child block is checked once and summarized by the input ports
/// reaching each output. Registers cut dependencies, so sequential feedback is
/// permitted. Inout reads are sources and drives are sinks. External blocks use
/// their behavioral model's dependencies. Foreign-function implementations are
/// opaque to this analysis.
pub fn verify_block_combinational_cycles(
    block: &Block,
    package: &Package,
) -> Result<(), BuilderError> {
    // Only children need interface summaries; nobody consumes the root's.
    BlockHierarchy::default().check(block, &|name| package.get_block(name))
}

impl BlockHierarchy {
    /// Checks one candidate and bounds summaries retained for later appends.
    pub(crate) fn check<'p>(
        &mut self,
        block: &Block,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
    ) -> Result<(), BuilderError> {
        let result = self
            .verify_graph(block, get_block, &mut BTreeSet::new())
            .map(|_| ());
        self.evict_if_over_budget(MAX_RETAINED_DEPENDENCY_ENTRIES);
        result
    }

    /// Evicts only between complete checks so dependencies remain available
    /// throughout recursive traversal, including a check that fails.
    fn evict_if_over_budget(&mut self, limit: usize) {
        if self.dependency_entries > limit {
            self.summaries.clear();
            self.dependency_entries = 0;
        }
    }

    /// Memoizes ordinary boundary dependencies in an unchanged package.
    pub(crate) fn summarize(
        &mut self,
        block: &Block,
        package: &Package,
    ) -> Result<(), BuilderError> {
        self.summarize_with(block, &|name| package.get_block(name), &mut BTreeSet::new())
    }

    /// Memoizes only each child's interface dependencies, not interior nodes.
    fn summarize_with<'p>(
        &mut self,
        block: &Block,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
        active: &mut BTreeSet<String>,
    ) -> Result<(), BuilderError> {
        if self.summaries.contains_key(&block.name) {
            return Ok(());
        }
        let graph = self.verify_graph(block, get_block, active)?;
        let summary = graph_output_dependencies(block, &graph)?;
        self.insert_summary(block, summary);
        Ok(())
    }

    /// Checks the hierarchy with explicit frames so deep nesting does not use
    /// the process stack.
    fn verify_graph<'a, 'p: 'a>(
        &mut self,
        block: &'a Block,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
        active: &mut BTreeSet<String>,
    ) -> Result<Vec<Vec<NodeRef>>, BuilderError> {
        if !active.insert(block.name.clone()) {
            return Err(invalid(format!(
                "recursive block instantiation involving '{}'",
                block.name
            )));
        }
        let mut pending = vec![(block, 0usize)];
        while let Some((parent, next)) = pending.last_mut() {
            if let Some(instance) = parent.instantiations.get(*next) {
                *next += 1;
                let Some(child_name) = instance.referenced_block() else {
                    continue;
                };
                let child = get_block(child_name)
                    .ok_or_else(|| invalid(format!("missing child block '{child_name}'")))?;
                if child.clock_port_name().is_some() && parent.clock_port_name().is_none() {
                    return Err(invalid(format!(
                        "clocked child '{}' requires a clock on parent block '{}'",
                        child.name, parent.name
                    )));
                }
                if self.summaries.contains_key(&child.name) {
                    continue;
                }
                if !active.insert(child.name.clone()) {
                    return Err(invalid(format!(
                        "recursive block instantiation involving '{}'",
                        child.name
                    )));
                }
                pending.push((child, 0));
            } else {
                let (completed, _) = pending.pop().expect("active hierarchy frame");
                if pending.is_empty() {
                    break;
                }
                let graph = self.verify_graph_local(completed)?;
                let summary = graph_output_dependencies(completed, &graph)?;
                self.insert_summary(completed, summary);
                active.remove(&completed.name);
            }
        }
        let graph = self.verify_graph_local(block)?;
        active.remove(&block.name);
        Ok(graph)
    }

    /// Tracks retained summary size for the incremental-check cache budget.
    fn insert_summary(&mut self, block: &Block, summary: OutputDependencies) {
        let entries = 1 + summary.len() + summary.values().map(BTreeSet::len).sum::<usize>();
        self.dependency_entries = self.dependency_entries.saturating_add(entries);
        self.summaries.insert(block.name.clone(), summary);
    }

    /// Checks one block after all of its child summaries are available.
    fn verify_graph_local(&self, block: &Block) -> Result<Vec<Vec<NodeRef>>, BuilderError> {
        let mut input_connections: BTreeMap<&str, BTreeMap<&str, NodeRef>> = BTreeMap::new();
        for (index, node) in block.nodes.iter().enumerate() {
            if let NodePayload::InstantiationInput {
                instantiation,
                port_name,
                ..
            } = &node.payload
            {
                input_connections
                    .entry(instantiation)
                    .or_default()
                    .insert(port_name, NodeRef { index });
            }
        }
        let definitions: BTreeMap<_, _> = block
            .instantiations
            .iter()
            .map(|instance| (instance.name.as_str(), instance))
            .collect();
        let mut dependencies = Vec::with_capacity(block.nodes.len());
        for node in &block.nodes {
            let mut edges = operands(&node.payload);
            if let NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } = &node.payload
            {
                let definition = definitions.get(instantiation.as_str()).ok_or_else(|| {
                    invalid(format!(
                        "unknown instance '{instantiation}' in block '{}'",
                        block.name
                    ))
                })?;
                // Follow the input sink node so a cycle can name the
                // connection. Its explicit operand already
                // points to the driving value.
                let connected = input_connections.get(instantiation.as_str());
                match &definition.kind {
                    InstantiationKind::Block | InstantiationKind::BehavioralExternBlock { .. } => {
                        let summary = &self.summaries[&definition.block];
                        let inputs = summary.get(port_name).ok_or_else(|| {
                            invalid(format!(
                                "unknown output '{port_name}' on child '{}'",
                                definition.block
                            ))
                        })?;
                        for input in inputs {
                            let connection = connected
                                .and_then(|ports| ports.get(input.as_str()))
                                .ok_or_else(|| {
                                    invalid(format!(
                                        "unconnected input '{input}' on instance '{instantiation}'"
                                    ))
                                })?;
                            edges.push(*connection);
                        }
                    }
                    InstantiationKind::Extern | InstantiationKind::OpaqueExternBlock { .. } => {
                        // The extern interface doesn't tell us which inputs can
                        // affect this output combinationally, so traversal
                        // stops here.
                    }
                }
            }
            dependencies.push(edges);
        }
        verify_graph_acyclic(block, &dependencies)?;
        Ok(dependencies)
    }
}

/// Checks even unobserved nodes in O(nodes + edges) time and O(nodes) space.
fn verify_graph_acyclic(block: &Block, dependencies: &[Vec<NodeRef>]) -> Result<(), BuilderError> {
    let mut colors = vec![0u8; block.nodes.len()];
    for root in 0..block.nodes.len() {
        if colors[root] == 2 {
            continue;
        }
        colors[root] = 1;
        let mut pending = vec![(root, 0usize)];
        while let Some((node, next_edge)) = pending.last_mut() {
            if let Some(dependency) = dependencies[*node].get(*next_edge) {
                *next_edge += 1;
                let index = dependency.index;
                let color = colors.get(index).ok_or_else(|| {
                    invalid(format!(
                        "block '{}' references missing node {index}",
                        block.name
                    ))
                })?;
                match color {
                    1 => {
                        let start = pending
                            .iter()
                            .position(|(node, _)| *node == index)
                            .expect("active node is on the DFS path");
                        return Err(cycle_error(block, &pending[start..]));
                    }
                    0 => {
                        colors[index] = 1;
                        pending.push((index, 0));
                    }
                    _ => {
                        // This dependency's subgraph has already been checked.
                    }
                }
            } else {
                let (node, _) = pending.pop().expect("DFS frame exists");
                colors[node] = 2;
            }
        }
    }
    Ok(())
}

/// Converts the cyclic segment of the DFS path into block-local text IDs.
fn cycle_error(block: &Block, path: &[(usize, usize)]) -> BuilderError {
    let steps = path
        .iter()
        .zip(path.iter().cycle().skip(1))
        .map(|(&(index, _), &(next, _))| {
            let node = &block.nodes[index];
            let dependency = &block.nodes[next];
            let connection = match (&node.payload, &dependency.payload) {
                (
                    NodePayload::InstantiationOutput {
                        instantiation,
                        port_name: output_port,
                    },
                    NodePayload::InstantiationInput {
                        port_name: input_port,
                        ..
                    },
                ) => Some(BlockCycleConnection {
                    instance: instantiation.clone(),
                    input_port: input_port.clone(),
                    output_port: output_port.clone(),
                    input_node_id: dependency.text_id,
                }),
                _ => None,
            };
            BlockCycleStep {
                node_id: node.text_id,
                connection,
            }
        })
        .collect();
    BuilderError::CombinationalCycle {
        block: block.name.clone(),
        steps,
    }
}

/// One named ordinary input or output boundary vertex.
struct Boundary<'a> {
    name: &'a str,
    node: NodeRef,
}

/// Collects ordinary interface dependencies without expanding data bits.
fn graph_output_dependencies(
    block: &Block,
    dependencies: &[Vec<NodeRef>],
) -> Result<OutputDependencies, BuilderError> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for port in &block.ports {
        match port {
            BlockPort::Input(reference) => {
                let Some(NodePayload::InputPort { name, .. }) =
                    block.nodes.get(reference.index).map(|node| &node.payload)
                else {
                    return Err(invalid("block input references an invalid node"));
                };
                inputs.push(Boundary {
                    name,
                    node: *reference,
                });
            }
            BlockPort::Output(reference) => {
                let Some(NodePayload::OutputPort { name, .. }) =
                    block.nodes.get(reference.index).map(|node| &node.payload)
                else {
                    return Err(invalid("block output references an invalid node"));
                };
                outputs.push(Boundary {
                    name,
                    node: *reference,
                });
            }
            BlockPort::Clock(_) | BlockPort::Inout(_) => {
                // Clock and resolved inout connectivity do not add dataflow
                // edges.
            }
        }
    }
    let input_nodes: Vec<_> = inputs.iter().map(|port| port.node).collect();
    let output_nodes: Vec<_> = outputs.iter().map(|port| port.node).collect();
    let mut cones = PortCones::new(dependencies.len());
    let drivers = collect_port_dependencies(dependencies, &input_nodes, &output_nodes, &mut cones);
    Ok(outputs
        .into_iter()
        .zip(drivers)
        .map(|(output, sources)| {
            (
                output.name.to_string(),
                sources
                    .into_iter()
                    .map(|index| inputs[index].name.to_string())
                    .collect(),
            )
        })
        .collect())
}

/// Finds boundary pairs by advancing whichever traversal has made less useful
/// progress. A group of up to 64 ports shares each visited edge, and the
/// opposite direction can take over at a group boundary.
fn collect_port_dependencies(
    dependencies: &[Vec<NodeRef>],
    inputs: &[NodeRef],
    outputs: &[NodeRef],
    search: &mut PortCones,
) -> Vec<Vec<usize>> {
    let mut drivers = vec![Vec::new(); outputs.len()];
    if inputs.is_empty() || outputs.is_empty() {
        return drivers;
    }
    let mut input_index = vec![usize::MAX; dependencies.len()];
    let mut output_index = vec![usize::MAX; dependencies.len()];
    for (index, node) in inputs.iter().enumerate() {
        input_index[node.index] = index;
    }
    for (index, node) in outputs.iter().enumerate() {
        output_index[node.index] = index;
    }
    let mut input_groups = inputs.chunks(u64::BITS as usize);
    let mut output_groups = outputs.chunks(u64::BITS as usize);
    let mut completed_inputs = vec![false; inputs.len()];
    let mut completed_outputs = vec![false; outputs.len()];
    let mut users = None;
    let edge_count = dependencies
        .iter()
        .fold(0usize, |n, edges| n.saturating_add(edges.len()));
    let quantum = dependencies.len().saturating_add(edge_count);
    let mut from_inputs = inputs.len() < outputs.len();
    while input_groups.len() != 0 && output_groups.len() != 0 {
        if from_inputs {
            let edges = users.get_or_insert_with(|| {
                let mut users = vec![Vec::new(); dependencies.len()];
                for (index, args) in dependencies.iter().enumerate() {
                    for arg in args {
                        users[arg.index].push(NodeRef { index });
                    }
                }
                users
            });
            search.advance(
                &mut input_groups,
                edges,
                quantum,
                &input_index,
                &mut completed_inputs,
                |dest, sources, ports| {
                    let row = output_index[dest.index];
                    if row != usize::MAX && !completed_outputs[row] {
                        for source in reached_ports(sources, ports) {
                            if source != dest {
                                drivers[row].push(input_index[source.index]);
                            }
                        }
                    }
                },
            );
        } else {
            search.advance(
                &mut output_groups,
                dependencies,
                quantum,
                &output_index,
                &mut completed_outputs,
                |dest, sources, ports| {
                    let column = input_index[dest.index];
                    if column != usize::MAX && !completed_inputs[column] {
                        for output in reached_ports(sources, ports) {
                            if output != dest {
                                drivers[output_index[output.index]].push(column);
                            }
                        }
                    }
                },
            );
        }
        from_inputs = !from_inputs;
    }
    drivers
}

/// Enumerates starting ports whose paths reached a common destination.
fn reached_ports(mut mask: u64, ports: &[NodeRef]) -> impl Iterator<Item = NodeRef> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let index = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(ports[index])
    })
}

/// Coalesces up to 64 boundary cones in reusable graph-sized scratch storage.
struct PortCones {
    masks: Vec<(u64, u64)>,
    ready: VecDeque<NodeRef>,
    touched: Vec<NodeRef>,
    #[cfg(test)]
    work: usize,
}

impl PortCones {
    /// Allocates scratch storage once for both traversal directions.
    fn new(nodes: usize) -> Self {
        Self {
            masks: vec![(0, 0); nodes],
            ready: VecDeque::new(),
            touched: Vec::new(),
            #[cfg(test)]
            work: 0,
        }
    }

    /// Advances complete port groups until the work reaches one graph scan.
    fn advance(
        &mut self,
        groups: &mut std::slice::Chunks<'_, NodeRef>,
        edges: &[Vec<NodeRef>],
        mut budget: usize,
        source_index: &[usize],
        completed: &mut [bool],
        mut visit: impl FnMut(NodeRef, u64, &[NodeRef]),
    ) {
        while let Some(ports) = groups.next() {
            for (bit, &node) in ports.iter().enumerate() {
                self.masks[node.index] = (1 << bit, 1 << bit);
                self.ready.push_back(node);
                self.touched.push(node);
            }
            while let Some(node) = self.ready.pop_front() {
                let delta = std::mem::take(&mut self.masks[node.index].1);
                let work = 1 + edges[node.index].len();
                budget = budget.saturating_sub(work);
                #[cfg(test)]
                {
                    self.work += work;
                }
                for &next in &edges[node.index] {
                    let (seen, pending) = &mut self.masks[next.index];
                    let new = delta & !*seen;
                    if new == 0 {
                        continue;
                    }
                    if *seen == 0 {
                        self.touched.push(next);
                    }
                    if *pending == 0 {
                        self.ready.push_back(next);
                    }
                    *seen |= new;
                    *pending |= new;
                }
            }
            for dest in self.touched.drain(..) {
                let (sources, _) = std::mem::take(&mut self.masks[dest.index]);
                visit(dest, sources, ports);
            }
            for port in ports {
                completed[source_index[port.index]] = true;
            }
            if budget == 0 {
                break;
            }
        }
    }
}

fn invalid(reason: impl Into<String>) -> BuilderError {
    BuilderError::InvalidOperation(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockBuilder;
    use crate::ir::Type;
    use crate::ir_parser::Parser;

    fn check(source: &str) -> Result<(), BuilderError> {
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        verify_block_combinational_cycles(package.get_top_block().unwrap(), &package)
    }

    #[test]
    fn shared_output_cone_is_traversed_once() {
        let chain = 1_500;
        let output_count = 1_024;
        let mut edges = vec![Vec::new(); chain + output_count + 2];
        for index in 2..chain + 2 {
            edges[index].push(NodeRef { index: index - 1 });
        }
        let outputs: Vec<_> = (chain + 2..edges.len())
            .map(|index| {
                edges[index].push(NodeRef { index: chain + 1 });
                NodeRef { index }
            })
            .collect();
        let mut search = PortCones::new(edges.len());
        let drivers =
            collect_port_dependencies(&edges, &[NodeRef { index: 1 }], &outputs, &mut search);
        assert!(drivers.iter().all(|row| row == &[0]));
        let graph_work = edges.len() + edges.iter().map(Vec::len).sum::<usize>();
        assert!(
            search.work <= graph_work,
            "shared cone work {} exceeds one graph scan {graph_work}",
            search.work
        );
    }

    #[test]
    fn grouped_cones_preserve_boundary_pairs_after_switching_direction() {
        for (input_count, output_count) in [(65, 66), (66, 65)] {
            let mut child = BlockBuilder::new("child");
            let mut expected = OutputDependencies::new();
            let mut groups = Vec::new();
            let mut all_inputs = BTreeSet::new();
            for group in ["a", "b"] {
                let mut ports = Vec::new();
                let mut names = BTreeSet::new();
                for i in 0..input_count {
                    let name = format!("{group}_in_{i}");
                    ports.push(child.input_port(&name, Type::Bits(1)).unwrap());
                    names.insert(name);
                }
                let shared = child.concat(&ports).unwrap();
                for i in 0..output_count {
                    let name = format!("{group}_out_{i}");
                    child.output_port(&name, shared).unwrap();
                    expected.insert(name, names.clone());
                }
                groups.push(shared);
                all_inputs.extend(names);
            }
            let both = child.concat(&groups).unwrap();
            child.output_port("both", both).unwrap();
            expected.insert("both".into(), all_inputs);
            let tail = child.input_port("tail", Type::Bits(1)).unwrap();
            child.output_port("last", tail).unwrap();
            expected.insert("last".into(), BTreeSet::from(["tail".into()]));

            let package = child.build_package("cones").unwrap();
            let mut hierarchy = BlockHierarchy::default();
            hierarchy
                .summarize(package.get_top_block().unwrap(), &package)
                .unwrap();
            assert_eq!(hierarchy.summaries["child"], expected);
        }
    }

    /// Compare grouped traversal against an independent per-output DFS on
    /// reconvergent DAGs spanning multiple boundary groups.
    #[test]
    fn grouped_dependencies_match_a_scalar_graph_oracle() {
        for (input_count, output_count) in [(65, 80), (80, 65)] {
            for seed in 0..8u64 {
                let count = 1 + input_count + 45 + output_count;
                let mut edges = vec![Vec::new(); count];
                let mut state = seed + 1;
                for (index, args) in edges.iter_mut().enumerate().skip(input_count + 1) {
                    for _ in 0..3 {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        args.push(NodeRef {
                            index: 1 + state as usize % (index - 1),
                        });
                    }
                }
                let inputs: Vec<_> = (1..=input_count).map(|index| NodeRef { index }).collect();
                let outputs: Vec<_> = (count - output_count..count)
                    .map(|index| NodeRef { index })
                    .collect();
                let mut search = PortCones::new(count);
                let actual = collect_port_dependencies(&edges, &inputs, &outputs, &mut search);
                for (output, actual) in outputs.iter().zip(actual) {
                    let mut pending = vec![*output];
                    let mut visited = vec![false; count];
                    let mut expected = BTreeSet::new();
                    while let Some(current) = pending.pop() {
                        if std::mem::replace(&mut visited[current.index], true) {
                            continue;
                        }
                        if (1..=input_count).contains(&current.index) {
                            expected.insert(current.index - 1);
                        }
                        pending.extend(&edges[current.index]);
                    }
                    assert_eq!(
                        actual.into_iter().collect::<BTreeSet<_>>(),
                        expected,
                        "seed {seed}, output {}",
                        output.index
                    );
                }
            }
        }
    }

    #[test]
    fn summaries_keep_shared_and_independent_output_cones_separate() {
        let source = r#"package shared_cones
top block child(x: bits[8], y: bits[8], z: bits[8], left: bits[8], right: bits[8], direct: bits[8]) {
  x: bits[8] = input_port(name=x, id=1)
  y: bits[8] = input_port(name=y, id=2)
  z: bits[8] = input_port(name=z, id=3)
  shared: bits[8] = xor(x, y, id=4)
  diamond: bits[8] = and(shared, x, id=5)
  combined: bits[8] = xor(shared, z, id=6)
  left: () = output_port(diamond, name=left, id=7)
  right: () = output_port(combined, name=right, id=8)
  direct: () = output_port(z, name=direct, id=9)
}
"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        let mut hierarchy = BlockHierarchy::default();
        hierarchy
            .summarize(package.get_top_block().unwrap(), &package)
            .unwrap();
        let expected = BTreeMap::from([
            ("left".into(), BTreeSet::from(["x".into(), "y".into()])),
            (
                "right".into(),
                BTreeSet::from(["x".into(), "y".into(), "z".into()]),
            ),
            ("direct".into(), BTreeSet::from(["z".into()])),
        ]);
        assert_eq!(hierarchy.summaries["child"], expected);

        let mut root_check = BlockHierarchy::default();
        root_check
            .verify_graph(
                package.get_top_block().unwrap(),
                &|name| package.get_block(name),
                &mut BTreeSet::new(),
            )
            .unwrap();
        assert!(root_check.summaries.is_empty());
    }

    #[test]
    fn cached_dependency_entries_are_evicted_between_checks() {
        let mut builder = BlockBuilder::new("leaf");
        let input = builder.input_port("input", Type::Bits(1)).unwrap();
        builder.output_port("output", input).unwrap();
        let package = builder.build_package("cache_budget").unwrap();
        let leaf = package.get_top_block().unwrap();
        let mut hierarchy = BlockHierarchy::default();
        hierarchy.summarize(leaf, &package).unwrap();
        assert_eq!(hierarchy.dependency_entries, 3);
        hierarchy.evict_if_over_budget(1);
        assert!(hierarchy.summaries.is_empty());
        assert_eq!(hierarchy.dependency_entries, 0);
        hierarchy.summarize(leaf, &package).unwrap();
        assert_eq!(hierarchy.dependency_entries, 3);
    }

    #[test]
    fn summaries_handle_many_disjoint_output_cones() {
        let mut builder = BlockBuilder::new("disjoint");
        let mut expected = BTreeMap::new();
        for index in 0..4096 {
            let input_name = format!("input_{index}");
            let output_name = format!("output_{index}");
            let input = builder.input_port(&input_name, Type::Bits(1)).unwrap();
            builder.output_port(&output_name, input).unwrap();
            expected.insert(output_name, BTreeSet::from([input_name]));
        }
        let package = builder.build_package("disjoint_cones").unwrap();
        let mut hierarchy = BlockHierarchy::default();
        hierarchy
            .summarize(package.get_top_block().unwrap(), &package)
            .unwrap();
        assert_eq!(hierarchy.summaries["disjoint"], expected);
    }

    #[test]
    fn rejects_feedback_through_a_combinational_child() {
        let source = r#"package cycle
block child(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=1)
  y: () = output_port(x, name=y, id=2)
}
top block parent(out: bits[8]) {
  instantiation child_instance(block=child, kind=block)
  value: bits[8] = instantiation_output(instantiation=child_instance, port_name=y, id=3)
  connect: () = instantiation_input(value, instantiation=child_instance, port_name=x, id=4)
  out: () = output_port(value, name=out, id=5)
}
"#;
        assert_eq!(
            check(source),
            Err(BuilderError::CombinationalCycle {
                block: "parent".into(),
                steps: vec![
                    BlockCycleStep {
                        node_id: 3,
                        connection: Some(BlockCycleConnection {
                            instance: "child_instance".into(),
                            input_port: "x".into(),
                            output_port: "y".into(),
                            input_node_id: 4,
                        }),
                    },
                    BlockCycleStep {
                        node_id: 4,
                        connection: None,
                    },
                ],
            })
        );
    }

    #[test]
    fn allows_register_broken_feedback_and_constant_output_feedback() {
        let registered = r#"package sequential
block child(clk: clock, x: bits[8], y: bits[8]) {
  reg state(bits[8])
  x: bits[8] = input_port(name=x, id=1)
  q: bits[8] = register_read(register=state, id=2)
  update: () = register_write(x, register=state, id=3)
  y: () = output_port(q, name=y, id=4)
}
top block parent(clk: clock, out: bits[8]) {
  instantiation child_instance(block=child, kind=block)
  value: bits[8] = instantiation_output(instantiation=child_instance, port_name=y, id=5)
  connect: () = instantiation_input(value, instantiation=child_instance, port_name=x, id=6)
  out: () = output_port(value, name=out, id=7)
}
"#;
        check(registered).unwrap();
        let constant = r#"package independent
block child(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=1)
  zero: bits[8] = literal(value=0, id=2)
  y: () = output_port(zero, name=y, id=3)
}
top block parent(out: bits[8]) {
  instantiation child_instance(block=child, kind=block)
  value: bits[8] = instantiation_output(instantiation=child_instance, port_name=y, id=4)
  connect: () = instantiation_input(value, instantiation=child_instance, port_name=x, id=5)
  out: () = output_port(value, name=out, id=6)
}
"#;
        check(constant).unwrap();
    }

    #[test]
    fn rejects_cross_instance_feedback_through_nested_hierarchy() {
        let source = r#"package nested
block leaf(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=1)
  y: () = output_port(x, name=y, id=2)
}
block child(x: bits[8], y: bits[8]) {
  instantiation inner(block=leaf, kind=block)
  x: bits[8] = input_port(name=x, id=3)
  connect: () = instantiation_input(x, instantiation=inner, port_name=x, id=4)
  value: bits[8] = instantiation_output(instantiation=inner, port_name=y, id=5)
  y: () = output_port(value, name=y, id=6)
}
top block parent(out: bits[8]) {
  instantiation first(block=child, kind=block)
  instantiation second(block=child, kind=block)
  left: bits[8] = instantiation_output(instantiation=first, port_name=y, id=7)
  right: bits[8] = instantiation_output(instantiation=second, port_name=y, id=8)
  first_input: () = instantiation_input(right, instantiation=first, port_name=x, id=9)
  second_input: () = instantiation_input(left, instantiation=second, port_name=x, id=10)
  out: () = output_port(left, name=out, id=11)
}
"#;
        assert!(matches!(
            check(source),
            Err(BuilderError::CombinationalCycle { .. })
        ));
    }

    #[test]
    fn rejects_hidden_cycles_in_children_without_outputs() {
        let source = r#"package hidden
block leaf(x: bits[8], y: bits[8]) {
  x: bits[8] = input_port(name=x, id=1)
  y: () = output_port(x, name=y, id=2)
}
block child() {
  instantiation inner(block=leaf, kind=block)
  value: bits[8] = instantiation_output(instantiation=inner, port_name=y, id=3)
  connect: () = instantiation_input(value, instantiation=inner, port_name=x, id=4)
}
top block parent() {
  instantiation hidden_instance(block=child, kind=block)
}
"#;
        assert!(matches!(
            check(source),
            Err(BuilderError::CombinationalCycle { .. })
        ));
    }

    #[test]
    fn rejects_missing_clocks_inside_existing_nested_hierarchy() {
        let source = r#"package nested_clock
block leaf(tick: clock, y: bits[8]) {
  zero: bits[8] = literal(value=0, id=1)
  y: () = output_port(zero, name=y, id=2)
}
block middle(y: bits[8]) {
  instantiation inner(block=leaf, kind=block)
  value: bits[8] = instantiation_output(instantiation=inner, port_name=y, id=3)
  y: () = output_port(value, name=y, id=4)
}
top block parent(clk: clock, out: bits[8]) {
  instantiation middle_instance(block=middle, kind=block)
  value: bits[8] = instantiation_output(instantiation=middle_instance, port_name=y, id=5)
  out: () = output_port(value, name=out, id=6)
}
"#;
        assert_eq!(
            check(source),
            Err(invalid(
                "clocked child 'leaf' requires a clock on parent block 'middle'"
            ))
        );
    }

    #[test]
    fn extern_feedback_stops_at_boundary_even_with_passthrough_body() {
        let source = r#"package foreign_cycle
fn foreign(x: bits[8] id=1) -> bits[8] {
  ret x: bits[8] = param(name=x, id=1)
}
top block parent(out: bits[8]) {
  instantiation external(foreign_function=foreign, kind=extern)
  value: bits[8] = instantiation_output(instantiation=external, port_name=return, id=3)
  connect: () = instantiation_input(value, instantiation=external, port_name=x, id=4)
  out: () = output_port(value, name=out, id=5)
}
"#;
        check(source).unwrap();
    }
}
