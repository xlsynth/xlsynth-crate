// SPDX-License-Identifier: Apache-2.0

//! Hierarchical combinational dependencies without cloning or expanding blocks.

use std::collections::{BTreeMap, BTreeSet, HashMap};

mod field_dependencies;
mod specialize;
mod whole_nodes;
use super::{BlockCycleConnection, BlockCycleStep, BuilderError};
use crate::ir::{self, Block, BlockPort, InstantiationKind, NodePayload, NodeRef, Package};
use field_dependencies::{FunctionDependencies, Projection};
pub use specialize::BlockOutputLowering;
pub(crate) use whole_nodes::{BlockNodeSites, whole_node_cycle_sites};

/// Maps each ordinary output port to the ordinary inputs it uses in this cycle.
pub type OutputDependencies = BTreeMap<String, BTreeSet<String>>;

// Bound summaries retained between independent append operations.
const MAX_RETAINED_DEPENDENCY_ENTRIES: usize = 131_072;

/// Caches ordinary output-to-input dependencies for each verified block.
#[derive(Default)]
pub(crate) struct BlockHierarchy {
    summaries: BTreeMap<String, OutputDependencies>,
    dependency_entries: usize,
}

/// Verifies package structure and returns the output dependencies of `top` and
/// every block definition it instantiates transitively. Rejects combinational
/// cycles even in unobserved descendants. Package member order lists children
/// before parents.
///
/// Follows tuple fields through ordinary function calls and selects. The
/// resulting dependencies are structural, with the same register, inout and
/// external boundaries as [`verify_block_combinational_cycles`].
pub fn block_output_dependencies(
    package: &Package,
    top: &str,
) -> Result<BTreeMap<String, OutputDependencies>, BuilderError> {
    crate::ir_verify::verify_package_structure(package)
        .map_err(|error| invalid(error.to_string()))?;
    let block = package
        .get_block(top)
        .ok_or_else(|| invalid(format!("block '{top}' not found")))?;
    let mut hierarchy = BlockHierarchy::default();
    hierarchy.summarize(block, package)?;
    Ok(hierarchy.summaries)
}

/// Checks implicit instance connections as well as explicit graph edges.
///
/// For each child output port, trace its same-cycle cone of influence back to
/// the child's input ports. Register reads end a path at stored state. An
/// output driven by a register therefore has an empty input set, while
/// `ready || !valid_q` depends only on `ready` when `valid_q` is a register.
/// Compute this summary once per child definition during the hierarchy check
/// and follow the corresponding parent wires at each instance.
///
/// Inout reads are sources and drives are sinks. External blocks use their
/// behavioral model's dependencies. Foreign-function implementations are opaque
/// to this analysis. The block and its package members must already be
/// structurally verified.
pub fn verify_block_combinational_cycles(
    block: &Block,
    package: &Package,
) -> Result<(), BuilderError> {
    // Only children need interface summaries; nobody consumes the root's.
    BlockHierarchy::default().check(block, &|name| package.get_block(name), &|name| {
        package.get_fn(name)
    })
}

impl BlockHierarchy {
    /// Checks one candidate and bounds summaries retained for later appends.
    pub(crate) fn check<'p>(
        &mut self,
        block: &Block,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
        get_fn: &dyn Fn(&str) -> Option<&'p ir::Fn>,
    ) -> Result<(), BuilderError> {
        let result = self
            .verify_graph(
                block,
                get_block,
                &mut FunctionDependencies::new(get_fn),
                &mut BTreeSet::new(),
            )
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

    /// Checks a block and memoizes its output-to-input dependencies.
    pub(crate) fn summarize(
        &mut self,
        block: &Block,
        package: &Package,
    ) -> Result<(), BuilderError> {
        self.summarize_with(
            block,
            &|name| package.get_block(name),
            &mut FunctionDependencies::new(&|name| package.get_fn(name)),
            &mut BTreeSet::new(),
        )
    }

    /// Memoizes only each child's interface dependencies, not interior nodes.
    fn summarize_with<'p>(
        &mut self,
        block: &Block,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
        functions: &mut FunctionDependencies<'_, 'p>,
        active: &mut BTreeSet<String>,
    ) -> Result<(), BuilderError> {
        if self.summaries.contains_key(&block.name) {
            return Ok(());
        }
        let graph = self.verify_graph(block, get_block, functions, active)?;
        let summary = graph_output_dependencies(block, &graph)?;
        let entries = 1 + summary.len() + summary.values().map(BTreeSet::len).sum::<usize>();
        self.dependency_entries = self.dependency_entries.saturating_add(entries);
        self.summaries.insert(block.name.clone(), summary);
        Ok(())
    }

    /// Checks the hierarchy and returns cycle-free, instance-aware graph edges.
    fn verify_graph<'p>(
        &mut self,
        block: &Block,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
        functions: &mut FunctionDependencies<'_, 'p>,
        active: &mut BTreeSet<String>,
    ) -> Result<DependencyGraph, BuilderError> {
        if !active.insert(block.name.clone()) {
            return Err(invalid(format!(
                "recursive block instantiation involving '{}'",
                block.name
            )));
        }
        let parent_has_clock = block.clock_port_name().is_some();
        for instance in &block.instantiations {
            if let Some(child_name) = instance.referenced_block() {
                let child = get_block(child_name)
                    .ok_or_else(|| invalid(format!("missing child block '{child_name}'")))?;
                if !parent_has_clock && let Some(clock_name) = child.clock_port_name() {
                    return Err(invalid(format!(
                        "instance `{}` of block `{}` requires clock port \
                         `{clock_name}`, but parent block `{}` has no clock",
                        instance.name, child.name, block.name
                    )));
                }
                // Check unobserved children as well as visible output cones.
                self.summarize_with(child, get_block, functions, active)?;
            }
        }
        let graph = self.dependency_graph(block, |index, fields, payload| {
            functions.dependencies(index, fields, payload)
        })?;
        verify_graph_acyclic(block, &graph)?;
        active.remove(&block.name);
        Ok(graph)
    }

    /// Combine a node dependency policy with the child port summaries.
    fn dependency_graph(
        &self,
        block: &Block,
        mut dependencies: impl FnMut(
            usize,
            &[usize],
            &NodePayload,
        ) -> Result<Vec<Projection>, BuilderError>,
    ) -> Result<DependencyGraph, BuilderError> {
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
        let mut graph = DependencyGraph::new(block.nodes.len());
        let mut index = 0;
        while index < graph.len() {
            let (node_index, fields) = graph.value(index);
            let node = &block.nodes[node_index];
            let mut edges = dependencies(node_index, fields, &node.payload)?;
            if let NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } = &node.payload
                && fields.is_empty()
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
                            edges.push(Projection::whole(*connection));
                        }
                    }
                    InstantiationKind::Extern | InstantiationKind::OpaqueExternBlock { .. } => {
                        // The extern interface doesn't tell us which inputs can
                        // affect this output combinationally, so traversal
                        // stops here.
                    }
                }
            }
            let edges = edges
                .into_iter()
                .map(|value| graph.intern(value))
                .collect::<Result<_, _>>()?;
            graph.dependencies.push(edges);
            index += 1;
        }
        Ok(graph)
    }
}

/// A vertex is a whole block node or a demanded field of that node. Keeping
/// field vertices distinct also preserves paths through shared tuple producers.
struct DependencyGraph {
    whole_nodes: usize,
    fields: Vec<Projection>,
    projected: HashMap<Projection, usize>,
    dependencies: Vec<Vec<usize>>,
}

impl DependencyGraph {
    fn new(nodes: usize) -> Self {
        Self {
            whole_nodes: nodes,
            fields: Vec::new(),
            projected: HashMap::new(),
            dependencies: Vec::with_capacity(nodes),
        }
    }

    fn len(&self) -> usize {
        self.whole_nodes + self.fields.len()
    }

    /// Returns the original block node and any selected fields for a vertex.
    fn value(&self, index: usize) -> (usize, &[usize]) {
        if index < self.whole_nodes {
            (index, &[])
        } else {
            let field = &self.fields[index - self.whole_nodes];
            (field.index, &field.fields)
        }
    }

    /// Original node indices denote whole values. Append field vertices on
    /// demand.
    fn intern(&mut self, value: Projection) -> Result<usize, BuilderError> {
        if value.index >= self.whole_nodes {
            return Err(invalid(format!(
                "block references missing node {}",
                value.index
            )));
        }
        if value.fields.is_empty() {
            return Ok(value.index);
        }
        Ok(*self.projected.entry(value.clone()).or_insert_with(|| {
            let index = self.whole_nodes + self.fields.len();
            self.fields.push(value);
            index
        }))
    }
}

/// Checks even unobserved nodes in time linear in the projected graph.
fn verify_graph_acyclic(block: &Block, graph: &DependencyGraph) -> Result<(), BuilderError> {
    let mut colors = vec![0u8; graph.len()];
    for root in 0..block.nodes.len() {
        if colors[root] == 2 {
            continue;
        }
        colors[root] = 1;
        let mut pending = vec![(root, 0usize)];
        while let Some((node, next_edge)) = pending.last_mut() {
            if let Some(&index) = graph.dependencies[*node].get(*next_edge) {
                *next_edge += 1;
                let color = colors[index];
                match color {
                    1 => {
                        let start = pending
                            .iter()
                            .position(|(node, _)| *node == index)
                            .expect("active node is on the DFS path");
                        return Err(cycle_error(block, graph, &pending[start..]));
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
fn cycle_error(block: &Block, graph: &DependencyGraph, path: &[(usize, usize)]) -> BuilderError {
    let steps = path
        .iter()
        .zip(path.iter().cycle().skip(1))
        .map(|(&(index, _), &(next, _))| {
            let node = &block.nodes[graph.value(index).0];
            let dependency = &block.nodes[graph.value(next).0];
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

/// Traces each output cone in a checked graph, retaining only interface sets.
///
/// Each output visits a reachable vertex/edge at most once. The scratch storage
/// is O(vertices), independent of transitive dependency sizes at interior
/// nodes; only the output-to-input relation itself can require quadratic
/// storage.
fn graph_output_dependencies(
    block: &Block,
    graph: &DependencyGraph,
) -> Result<OutputDependencies, BuilderError> {
    // Tag visits by output instead of clearing O(nodes) storage for each cone.
    let mut visited = vec![None; graph.len()];
    let mut pending = Vec::new();
    let mut summary = BTreeMap::new();
    for port in &block.ports {
        let BlockPort::Output(reference) = port else {
            continue;
        };
        let node = block
            .nodes
            .get(reference.index)
            .ok_or_else(|| invalid("block output references a missing node"))?;
        let NodePayload::OutputPort { name, .. } = &node.payload else {
            return Err(invalid("block output does not reference an output_port"));
        };
        let mut inputs = BTreeSet::new();
        visited[reference.index] = Some(*reference);
        pending.push(reference.index);
        while let Some(node) = pending.pop() {
            if let NodePayload::InputPort { name, .. } = &block.nodes[graph.value(node).0].payload {
                inputs.insert(name.clone());
            }
            for &dependency in &graph.dependencies[node] {
                if visited[dependency] != Some(*reference) {
                    visited[dependency] = Some(*reference);
                    pending.push(dependency);
                }
            }
        }
        summary.insert(name.clone(), inputs);
    }
    Ok(summary)
}

fn invalid(reason: impl Into<String>) -> BuilderError {
    BuilderError::InvalidOperation(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BlockBuilder;
    use crate::block_invoke_inline::BlockInvokeInliner;
    use crate::ir::Type;
    use crate::ir_parser::Parser;
    use crate::ir_utils::operands;

    fn check(source: &str) -> Result<(), BuilderError> {
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        verify_block_combinational_cycles(package.get_top_block().unwrap(), &package)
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
                &mut FunctionDependencies::new(&|name| package.get_fn(name)),
                &mut BTreeSet::new(),
            )
            .unwrap();
        assert!(root_check.summaries.is_empty());
    }

    #[test]
    fn selected_helper_field_depends_on_control_and_both_alternatives() {
        let source = r#"package selected_fields
fn choose(s: bits[1] id=1, a: bits[8] id=2, b: bits[8] id=3, sibling: bits[8] id=4) -> (bits[8], bits[8]) {
  left: (bits[8], bits[8]) = tuple(a, sibling, id=5)
  right: (bits[8], bits[8]) = tuple(b, sibling, id=6)
  ret result: (bits[8], bits[8]) = sel(s, cases=[left, right], id=7)
}
fn pick(pair: (bits[8], bits[8]) id=15, unused: bits[8] id=16) -> bits[8] {
  ret first: bits[8] = tuple_index(pair, index=0, id=17)
}
top block stage(s: bits[1], a: bits[8], b: bits[8], sibling: bits[8], out: bits[8]) {
  s: bits[1] = input_port(name=s, id=8)
  a: bits[8] = input_port(name=a, id=9)
  b: bits[8] = input_port(name=b, id=10)
  sibling: bits[8] = input_port(name=sibling, id=11)
  both: (bits[8], bits[8]) = invoke(s, a, b, sibling, to_apply=choose, id=12)
  first: bits[8] = invoke(both, sibling, to_apply=pick, id=13)
  out: () = output_port(first, name=out, id=14)
  start: token = after_all(id=18)
  check: token = assert(start, s, message="disconnected", id=19)
}
"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        let dependencies = block_output_dependencies(&package, "stage").unwrap();
        let expected = BTreeSet::from(["a".into(), "b".into(), "s".into()]);
        assert_eq!(dependencies["stage"]["out"], expected);

        let original = package.get_top_block().unwrap();
        let inliner = BlockInvokeInliner::new(&package).unwrap();
        assert!(
            inliner
                .expose_block_dependencies("stage", 0)
                .unwrap_err()
                .contains("budget")
        );
        let exposed = inliner.expose_block_dependencies("stage", 64).unwrap();
        for (index, node) in original.nodes.iter().enumerate() {
            assert_eq!(exposed.nodes[index].text_id, node.text_id);
        }
        assert!(exposed.nodes.iter().any(|node| matches!(
            &node.payload,
            NodePayload::Assert { message, .. } if message == "disconnected"
        )));
        // Follow whole operands only, as a scheduler without field analysis
        // would. Neither the sibling field nor the unused argument is needed.
        let mut inputs = BTreeSet::new();
        let mut pending: Vec<_> = exposed.output_ports().collect();
        while let Some(node) = pending.pop() {
            let payload = &exposed.get_node(node).payload;
            if let NodePayload::InputPort { name, .. } = payload {
                inputs.insert(name.clone());
            }
            pending.extend(operands(payload));
        }
        assert_eq!(inputs, expected);
    }

    // Verifies: Two scalar calls share a definition that takes one tuple field.
    // Catches: Charging the budget for an unrelated select or duplicate body.
    #[test]
    fn restricted_calls_share_one_parameter_field_and_leave_siblings_intact() {
        let source = r#"package shared_field
fn pick(pair: (bits[1], bits[1]) id=1, unused: bits[1] id=2) -> bits[1] {
  ret first: bits[1] = tuple_index(pair, index=0, id=3)
}
top block stage(a: bits[1], b: bits[1], y: bits[1], z: bits[1]) {
  a: bits[1] = input_port(name=a, id=4)
  b: bits[1] = input_port(name=b, id=5)
  left: (bits[1], bits[1]) = tuple(a, b, id=6)
  right: (bits[1], bits[1]) = tuple(b, a, id=7)
  both: (bits[1], bits[1]) = sel(b, cases=[left, right], id=8)
  sibling: bits[1] = tuple_index(both, index=0, id=9)
  first: bits[1] = invoke(left, sibling, to_apply=pick, id=10)
  second: bits[1] = invoke(left, a, to_apply=pick, id=11)
  combined: bits[1] = or(first, second, id=12)
  y: () = output_port(combined, name=y, id=13)
  z: () = output_port(sibling, name=z, id=14)
}"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        let dependencies = block_output_dependencies(&package, "stage").unwrap();
        let deps = &dependencies["stage"];
        let mut block = package.get_top_block().unwrap().clone();
        let functions = [package.get_fn("pick").unwrap()];
        let original = block.nodes.len();
        // y ignores the select and z can already use it whole.
        let mut lowering = BlockOutputLowering::new(deps, 1);
        lowering.project_fields(&mut block).unwrap();
        let variants = lowering.specialize_calls(&mut block, &functions).unwrap();
        assert_eq!(variants.len(), 1);
        assert_eq!(block.nodes.len(), original);
        let f = &variants[0];
        assert_eq!(f.params.as_slice(), &[f.ret_node_ref.unwrap()]);
        let a = block.input_ports().next().unwrap();
        let calls = block.nodes.iter().filter(|node| {
            matches!(&node.payload, NodePayload::Invoke { to_apply, operands }
                if to_apply == &f.name && operands == &[a])
        });
        assert_eq!(calls.count(), 2);
    }

    // Verifies: A nested call takes a shared subtuple.
    // Catches: Copying inner results or passing a redundant field.
    #[test]
    fn restricted_outer_preserves_available_nested_call() {
        let source = r#"package available
fn taps(t: (bits[1], bits[1]) id=1, x: bits[1] id=2) -> ((bits[1], bits[1]), bits[1]) {
  tap: bits[1] = not(x, id=3)
  ret result: ((bits[1], bits[1]), bits[1]) = tuple(t, tap, id=4)
}
fn outer(p: (bits[1], (bits[1], bits[1])) id=5, x: bits[1] id=6) -> ((bits[1], bits[1]), bits[1]) {
  t: (bits[1], bits[1]) = tuple_index(p, index=1, id=7)
  n: bits[1] = not(x, id=8)
  inner: ((bits[1], bits[1]), bits[1]) = invoke(t, n, to_apply=taps, id=9)
  both: (bits[1], bits[1]) = tuple_index(inner, index=0, id=10)
  tap: bits[1] = tuple_index(inner, index=1, id=11)
  head: bits[1] = tuple_index(t, index=0, id=12)
  combined: bits[1] = xor(tap, head, id=13)
  ret result: ((bits[1], bits[1]), bits[1]) = tuple(both, combined, id=14)
}
top block Top(t: (bits[1], bits[1]), x: bits[1], u: bits[1], y: ((bits[1], bits[1]), bits[1])) {
  t: (bits[1], bits[1]) = input_port(name=t, id=15)
  x: bits[1] = input_port(name=x, id=16)
  u: bits[1] = input_port(name=u, id=17)
  p: (bits[1], (bits[1], bits[1])) = tuple(u, t, id=18)
  result: ((bits[1], bits[1]), bits[1]) = invoke(p, x, to_apply=outer, id=19)
  y: () = output_port(result, name=y, id=20)
}"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        let deps = block_output_dependencies(&package, "Top").unwrap();
        let mut block = package.get_top_block().unwrap().clone();
        let functions = ["taps", "outer"].map(|name| package.get_fn(name).unwrap());
        let mut lowering = BlockOutputLowering::new(&deps["Top"], 9);
        let variants = lowering.specialize_calls(&mut block, &functions).unwrap();
        assert_eq!(variants.len(), 1);
        assert_eq!(variants[0].params.len(), 2);
        assert_eq!(
            block.nodes.len(),
            package.get_top_block().unwrap().nodes.len()
        );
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
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        assert!(matches!(
            block_output_dependencies(&package, "parent"),
            Err(BuilderError::CombinationalCycle { block, .. }) if block == "child"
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
                "instance `inner` of block `leaf` requires clock port `tick`, but parent block `middle` has no clock"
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
