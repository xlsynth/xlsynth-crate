// SPDX-License-Identifier: Apache-2.0

//! Compute each Lean output group from only the inputs in its signature.
//!
//! A cycle or an extra input can appear when a scheduler follows a tuple
//! producer's whole operands. Keep the original whole value, but compute a
//! demanded field using only its required inputs. Function bodies remain shared
//! across calls that need the same result.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{Context, Result, bail};
use xlsynth_pir::block_cycles::OutputDependencies;
use xlsynth_pir::block_cycles::field_dependencies::{FunctionDependencies, Projection};
use xlsynth_pir::ir::{Block, Fn, Node, NodeGraph, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::{compute_users, get_sccs, operands, remap_payload_with};

/// Bound copied source locations separately from the number of generated nodes.
const MAX_COPIED_SOURCE_POSITIONS: usize = 1_000_000;

/// Wires on paths from unavailable inputs to outputs, or on a cycle through
/// connected instance ports. Only demand values from the affected sinks.
#[derive(Default)]
struct Restricted {
    roots: Vec<Projection>,
    wires: HashSet<NodeRef>,
}

impl Restricted {
    /// Trace explicit edges after connecting child output groups to the
    /// parent wires that drive their required inputs.
    fn new(block: &Block, outputs: &OutputDependencies) -> Result<Self> {
        let mut restricted = Self::default();
        if !block.instantiations.is_empty() {
            for component in get_sccs(block, |_| [])? {
                if component.cyclic {
                    restricted.wires.extend(component.nodes);
                }
            }
            // Connecting a verified block can only close a cycle through an
            // instance input, even when the child has no observed outputs.
            for node in &block.nodes {
                if let NodePayload::InstantiationInput { arg, .. } = node.payload
                    && restricted.wires.contains(&arg)
                {
                    restricted.roots.push(Projection::whole(arg));
                }
            }
        }
        // Walk forward from inputs with the same permitted outputs.
        // One discarded input can feed many outputs without a new walk
        // for each output. Branches fed by several groups are revisited
        // once per contributing group.
        let mut permitted: HashMap<&str, BTreeSet<usize>> = HashMap::new();
        for port in block.output_ports() {
            for input in &outputs[block.port_name(port)] {
                permitted.entry(input).or_default().insert(port.index);
            }
        }
        let mut groups = BTreeMap::new();
        for input in block.input_ports() {
            let allowed = permitted.remove(block.port_name(input)).unwrap_or_default();
            if allowed.len() < outputs.len() {
                groups.entry(allowed).or_insert_with(Vec::new).push(input);
            }
        }
        let users = compute_users(block);
        for (allowed, mut pending) in groups {
            let mut reached = HashSet::new();
            let mut extra = Vec::new();
            while let Some(wire) = pending.pop() {
                if !reached.insert(wire) {
                    continue;
                }
                if matches!(block.get_node(wire).payload, NodePayload::OutputPort { .. })
                    && !allowed.contains(&wire.index)
                {
                    extra.push(wire);
                }
                pending.extend(users.get(&wire).unwrap());
            }
            // Restrict just the paths that end at a forbidden output.
            while let Some(wire) = extra.pop() {
                if reached.remove(&wire) {
                    restricted.wires.insert(wire);
                    extra.extend(operands(&block.get_node(wire).payload));
                }
            }
        }
        for port in block.output_ports() {
            if restricted.wires.contains(&port) {
                restricted.roots.push(Projection::whole(port));
            }
        }
        Ok(restricted)
    }
}

/// Exposes verified output dependencies in one connected scheduling graph.
/// The two steps share a budget. Either step leaves the graph and budget
/// unchanged on error. Original block indices and effects are retained.
/// The resulting graph is for scheduling, not package serialization.
pub(super) struct BlockOutputLowering<'a> {
    outputs: &'a OutputDependencies,
    remaining: usize,
    positions: usize,
}

impl<'a> BlockOutputLowering<'a> {
    /// Supply the result of `block_output_dependencies` for this block.
    /// The node allowance covers both the block and all new definitions.
    pub(super) fn new(outputs: &'a OutputDependencies, max_added_nodes: usize) -> Self {
        Self {
            outputs,
            remaining: max_added_nodes,
            positions: MAX_COPIED_SOURCE_POSITIONS,
        }
    }

    /// Project explicit fields up to the first call on each path.
    /// Instance calls must have explicit operands so feedback is visible.
    pub(super) fn project_fields(&mut self, block: &mut Block) -> Result<()> {
        self.lower(block, None).map(|_| ())
    }

    /// Look through concrete pure functions listed in callee-before-caller
    /// order. Other calls require all their arguments. Each restricted
    /// result gets one reusable definition taking just the needed inputs or
    /// fields. Definitions follow their callees and use symbols outside the
    /// IR identifier alphabet.
    pub(super) fn specialize_calls(
        &mut self,
        block: &mut Block,
        functions: &[&Fn],
    ) -> Result<Vec<Fn>> {
        self.lower(block, Some(functions))
    }

    fn lower(&mut self, block: &mut Block, functions: Option<&[&Fn]>) -> Result<Vec<Fn>> {
        let restricted = Restricted::new(block, self.outputs)?;
        let project_only = functions.is_none();
        let functions = functions.unwrap_or_default();
        let callees: HashMap<_, _> = functions.iter().map(|&f| (f.name.as_str(), f)).collect();
        let get_fn = |name: &str| callees.get(name).copied();
        let mut lowering = Lowering {
            project_only,
            callees: &callees,
            dependencies: FunctionDependencies::new(&get_fn),
            demands: HashMap::new(),
            last_id: block.nodes.iter().map(|n| n.text_id).max().unwrap_or(0),
            remaining: self.remaining,
            positions: self.positions,
        };
        let mut values = Values::default();
        lowering.build(block, Some(restricted.wires), restricted.roots, &mut values)?;

        // Walk backwards so all callers register their demands before
        // the first definition for a callee is built.
        let mut variants = Vec::new();
        for &function in functions.iter().rev() {
            if let Some(paths) = lowering.demands.remove(function.name.as_str()) {
                for (path, name) in paths {
                    variants.push(lowering.variant(function, &path, name)?);
                }
            }
        }
        variants.reverse();
        for (wire, payload) in values.replacements {
            block.get_node_mut(wire).replace_payload(payload);
        }
        block.nodes.extend(values.nodes);
        self.remaining = lowering.remaining;
        self.positions = lowering.positions;
        Ok(variants)
    }
}

/// Shared signatures, pending definitions and a single block-local budget.
struct Lowering<'a, 'p> {
    project_only: bool,
    callees: &'a HashMap<&'p str, &'p Fn>,
    dependencies: FunctionDependencies<'a, 'p>,
    demands: HashMap<&'p str, BTreeMap<Vec<usize>, String>>,
    last_id: usize,
    remaining: usize,
    positions: usize,
}

/// A projection has one destination per graph. Defer edits to original nodes
/// until all projections have read their original operands.
#[derive(Default)]
struct Values {
    refs: HashMap<Projection, NodeRef>,
    whole: HashSet<NodeRef>,
    nodes: Vec<Node>,
    replacements: Vec<(NodeRef, NodePayload)>,
}

/// How to assemble a value once its projected operands are available.
enum Operation {
    Forward,
    Original,
    Field(usize),
    Call(String),
}

/// An explicit postorder traversal avoids recursion through the operand graph.
enum Step {
    Demand(Projection),
    Finish(Projection, Operation, Vec<Projection>),
}

impl<'p> Lowering<'_, 'p> {
    /// Bind precisely the formal fields in the ordered return summary.
    fn variant(&mut self, function: &'p Fn, path: &[usize], name: String) -> Result<Fn> {
        let mut values = Values::default();
        let mut params = Vec::new();
        let parameters = self.dependencies.parameters(function, path)?.to_vec();
        for param in parameters {
            let source = function.params[param.index];
            let value = Projection::at(source, &param.fields);
            let mut node = self.node(function, &value, NodePayload::Param)?;
            node.name = Some(format!("arg{}", params.len()));
            let wire = NodeRef {
                index: 1 + values.nodes.len(),
            };
            params.push(wire);
            values.refs.insert(value, wire);
            values.nodes.push(node);
        }
        let result = Projection::at(function.ret_node_ref.unwrap(), path);
        // Several fields of one nested call may need different arguments.
        // Keep that call shared if the result cone already needs them all.
        let mut pending = vec![result.clone()];
        let mut seen = HashSet::new();
        while let Some(value) = pending.pop() {
            if !seen.insert(value.clone()) {
                continue;
            }
            if value.fields.is_empty() {
                values.whole.insert(NodeRef { index: value.index });
            }
            let payload = &function.nodes[value.index].payload;
            if !matches!(payload, NodePayload::Param) {
                pending.extend(self.dependencies.dependencies(
                    value.index,
                    &value.fields,
                    payload,
                )?);
            }
        }
        self.build(function, None, vec![result.clone()], &mut values)?;
        let ret = values.refs[&result];
        let mut graph = NodeGraph::new(name);
        graph.nodes.extend(values.nodes);
        Ok(Fn {
            ret_ty: graph.get_node_ty(ret).clone(),
            ret_node_ref: Some(ret),
            graph,
            params,
        })
    }

    /// Use the verifier's projected operands for calls and structural
    /// operations. An opaque value is computed whole before reading a field.
    fn operation(
        &mut self,
        graph: &NodeGraph,
        value: &Projection,
        restrict: bool,
        whole: &HashSet<NodeRef>,
    ) -> Result<(Operation, Vec<Projection>)> {
        let path = &value.fields;
        let payload = &graph.nodes[value.index].payload;
        let op = match payload {
            NodePayload::Invoke { to_apply, operands }
                if restrict
                    && self.callees.contains_key(to_apply.as_str())
                    && !operands.iter().all(|arg| whole.contains(arg)) =>
            {
                let function = self.callees[to_apply.as_str()];
                let params = self.dependencies.parameters(function, path)?;
                // Keep the original call when every formal is needed whole.
                if params.iter().filter(|p| p.fields.is_empty()).count() < function.params.len() {
                    let paths = self.demands.entry(&function.name).or_default();
                    let next = paths.len();
                    let name = paths
                        .entry(path.clone())
                        .or_insert_with(|| format!("projection {to_apply} {next}"));
                    Some(Operation::Call(name.clone()))
                } else {
                    None
                }
            }
            // Keep existing reads of instance results, and of ordinary
            // invokes during the first pass through explicit tuple fields.
            NodePayload::TupleIndex { tuple, .. }
                if path.is_empty()
                    && matches!(&graph.get_node(*tuple).payload,
                        NodePayload::Invoke { to_apply, .. }
                            if !self.callees.contains_key(to_apply.as_str())) =>
            {
                None
            }
            NodePayload::TupleIndex { .. } | NodePayload::Unop(Unop::Identity, _) => {
                Some(Operation::Forward)
            }
            NodePayload::Tuple(_) if !path.is_empty() => Some(Operation::Forward),
            NodePayload::Sel { .. }
            | NodePayload::OneHotSel { .. }
            | NodePayload::PrioritySel { .. }
                if !path.is_empty() =>
            {
                Some(Operation::Original)
            }
            _ => None,
        };
        if let Some(op) = op {
            let edges = self.dependencies.dependencies(value.index, path, payload)?;
            Ok((op, edges))
        } else if let Some((&index, rest)) = path.split_first() {
            let tuple = Projection::at(NodeRef { index: value.index }, rest);
            Ok((Operation::Field(index), vec![tuple]))
        } else {
            let edges = operands(payload)
                .into_iter()
                .map(Projection::whole)
                .collect();
            Ok((Operation::Original, edges))
        }
    }

    /// Original block wires are available by index even during feedback.
    /// A function body contains just its result cone, in dependency order.
    fn build(
        &mut self,
        graph: &NodeGraph,
        restricted: Option<HashSet<NodeRef>>,
        roots: Vec<Projection>,
        values: &mut Values,
    ) -> Result<()> {
        let base = if restricted.is_some() {
            graph.nodes.len()
        } else {
            1
        };
        let mut pending: Vec<_> = roots.into_iter().map(Step::Demand).collect();
        while let Some(step) = pending.pop() {
            let (value, op, edges) = match step {
                Step::Demand(value) => {
                    if values.refs.contains_key(&value) {
                        continue;
                    }
                    let source = NodeRef { index: value.index };
                    let restrict = restricted.as_ref().is_none_or(|set| set.contains(&source));
                    if restricted.is_some() && value.fields.is_empty() {
                        values.refs.insert(value.clone(), source);
                        // Until callee summaries are available, a discarded
                        // operand must not spend the projection budget.
                        let stop = self.project_only
                            && matches!(graph.get_node(source).payload, NodePayload::Invoke { .. });
                        if !restrict || stop {
                            continue;
                        }
                    }
                    let (op, edges) = self.operation(graph, &value, restrict, &values.whole)?;
                    pending.push(Step::Finish(value, op, edges.clone()));
                    pending.extend(edges.into_iter().rev().map(Step::Demand));
                    continue;
                }
                Step::Finish(value, op, edges) => (value, op, edges),
            };
            let existing_wire = restricted.is_some() && value.fields.is_empty();
            let args: Vec<_> = edges.iter().map(|arg| values.refs[arg]).collect();
            let payload = match op {
                Operation::Forward if !existing_wire => {
                    values.refs.insert(value, args[0]);
                    continue;
                }
                Operation::Forward => NodePayload::Unop(Unop::Identity, args[0]),
                Operation::Original if existing_wire => continue,
                Operation::Original => {
                    remap_payload_with(&graph.nodes[value.index].payload, |(slot, _)| args[slot])
                }
                Operation::Field(index) => NodePayload::TupleIndex {
                    tuple: args[0],
                    index,
                },
                Operation::Call(to_apply) => NodePayload::Invoke {
                    to_apply,
                    operands: args,
                },
            };
            if existing_wire {
                values.replacements.push((values.refs[&value], payload));
            } else {
                let wire = NodeRef {
                    index: base + values.nodes.len(),
                };
                values.nodes.push(self.node(graph, &value, payload)?);
                values.refs.insert(value, wire);
            }
        }
        Ok(())
    }

    /// Charge emitted nodes and copied provenance before allocation.
    fn node(
        &mut self,
        graph: &NodeGraph,
        value: &Projection,
        payload: NodePayload,
    ) -> Result<Node> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .context("specializing block outputs exceeds the additional IR node budget")?;
        self.last_id = self
            .last_id
            .checked_add(1)
            .context("node IDs overflow while specializing block outputs")?;
        let source = &graph.nodes[value.index];
        let mut ty = &source.ty;
        for &field in value.fields.iter().rev() {
            let Type::Tuple(members) = ty else {
                bail!("projected a field of a non-tuple");
            };
            ty = &members[field];
        }
        // Explicit projections are synthetic. The original block nodes
        // still carry their source locations.
        let pos = if self.callees.is_empty() {
            None
        } else {
            self.positions = self
                .positions
                .checked_sub(source.pos.as_ref().map_or(0, Vec::len))
                .context("specializing calls exceeds the source-position budget")?;
            source.pos.clone()
        };
        Ok(Node {
            text_id: self.last_id,
            name: None,
            ty: ty.clone(),
            payload,
            pos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::BlockOutputLowering;
    use xlsynth_pir::block_cycles::block_output_dependencies;
    use xlsynth_pir::ir::NodePayload;
    use xlsynth_pir::ir_parser::Parser;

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

    // Verifies: One selector and two new helpers share both limits.
    // Catches: Resetting the node or position count between steps or helpers.
    // Negative test: Either allowance one below the required total must fail.
    #[test]
    fn block_and_helpers_share_growth_limits() {
        let source = r#"package growth
file_number 0 "growth.x"
fn flip(x: bits[1] id=1, u: bits[1] id=2) -> bits[1] {
  ret n: bits[1] = not(x, id=3, pos=[(0,1,1)])
}
fn twice(x: bits[1] id=4, u: bits[1] id=5) -> bits[1] {
  first: bits[1] = invoke(x, u, to_apply=flip, id=6)
  ret n: bits[1] = not(first, id=7, pos=[(0,2,1)])
}
top block Top(a: bits[1], b: bits[1], y: bits[1]) {
  a: bits[1] = input_port(name=a, id=8)
  b: bits[1] = input_port(name=b, id=9)
  pair: (bits[1], bits[1]) = tuple(a, b, id=10)
  choice: (bits[1], bits[1]) = sel(a, cases=[pair, pair], id=11)
  selected: bits[1] = tuple_index(choice, index=0, id=12)
  call: bits[1] = invoke(a, b, to_apply=twice, id=13)
  result: bits[1] = xor(selected, call, id=14)
  y: () = output_port(result, name=y, id=15)
}"#;
        let package = Parser::new(source).parse_and_verify_package().unwrap();
        let deps = block_output_dependencies(&package, "Top").unwrap();
        let functions = ["flip", "twice"].map(|name| package.get_fn(name).unwrap());
        let lower = |nodes, positions| {
            let mut block = package.get_top_block().unwrap().clone();
            let mut lowering = BlockOutputLowering::new(&deps["Top"], nodes);
            lowering.positions = positions;
            lowering.project_fields(&mut block).unwrap();
            lowering.specialize_calls(&mut block, &functions)
        };
        assert_eq!(lower(6, 2).unwrap().len(), 2);
        assert!(lower(5, 2).unwrap_err().to_string().contains("node budget"));
        assert!(
            lower(6, 1)
                .unwrap_err()
                .to_string()
                .contains("position budget")
        );
    }
}
