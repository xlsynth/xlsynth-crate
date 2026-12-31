// SPDX-License-Identifier: Apache-2.0

//! Wire a verified hierarchy into a graph with separate output and write
//! values, or a function for the interpreter.

use std::collections::{HashMap, HashSet};
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use crate::IrValue;
use crate::block_inline::collect_block_hierarchy;
use crate::ir::{
    Block, Fn, Node, NodeGraph, NodePayload, NodeRef, Package, PackageMember, Type, Unop,
};
use crate::ir_utils::{
    compact_and_toposort_with_mapping_in_place, compact_graph_and_toposort_with_mapping_in_place,
    remap_payload_with,
};

use super::block_call_lowering::{self, Definitions};
use super::{BlockEvalField, BlockEvalSite, BlockEventLayout, events};

/// The operations for one cycle of a block, with no synthetic return node.
/// Sources are input ports and register reads. Each independent result is an
/// operand of an output port or a register write, in the order used by the
/// plan.
#[derive(Clone, Debug)]
pub struct BlockEvalGraph {
    /// Operations in dependency order. Register reads refer to pre-edge state.
    pub graph: NodeGraph,
    /// Input ports followed by register reads, both in interface order.
    pub params: Vec<NodeRef>,
    /// Output data followed by reset, data and enable operands for writes.
    pub results: Vec<NodeRef>,
}

impl Deref for BlockEvalGraph {
    type Target = NodeGraph;

    fn deref(&self) -> &NodeGraph {
        &self.graph
    }
}

impl DerefMut for BlockEvalGraph {
    fn deref_mut(&mut self) -> &mut NodeGraph {
        &mut self.graph
    }
}

/// Elaboration wires the same nodes for both backends. Only the interpreter
/// needs PIR function parameters and a return tuple.
pub(super) trait CycleBody: DerefMut<Target = NodeGraph> + Sized {
    fn finish(cycle: BlockEvalGraph, fresh_id: &mut impl FnMut() -> usize) -> Self;
    fn compact(&mut self) -> Result<Vec<Option<NodeRef>>, String>;
}

impl CycleBody for BlockEvalGraph {
    fn finish(cycle: BlockEvalGraph, _: &mut impl FnMut() -> usize) -> Self {
        cycle
    }

    fn compact(&mut self) -> Result<Vec<Option<NodeRef>>, String> {
        let mapping = compact_graph_and_toposort_with_mapping_in_place(&mut self.graph)?;
        for node in self.params.iter_mut().chain(&mut self.results) {
            *node = mapping[node.index].ok_or("cycle interface refers to a removed node")?;
        }
        Ok(mapping)
    }
}

impl CycleBody for Fn {
    fn finish(cycle: BlockEvalGraph, fresh_id: &mut impl FnMut() -> usize) -> Self {
        let BlockEvalGraph {
            mut graph,
            params,
            results,
        } = cycle;
        for (index, &param) in params.iter().enumerate() {
            let node = graph.get_node_mut(param);
            node.name = Some(format!("p{index}"));
            node.payload = NodePayload::Param;
        }
        let ret_ty = Type::Tuple(
            results
                .iter()
                .map(|r| Box::new(graph.get_node_ty(*r).clone()))
                .collect(),
        );
        let ret_node_ref = Some(NodeRef {
            index: graph.nodes.len(),
        });
        graph.nodes.push(Node {
            name: None,
            ty: ret_ty.clone(),
            payload: NodePayload::Tuple(results),
            text_id: fresh_id(),
            pos: None,
        });
        Fn {
            graph,
            params,
            ret_ty,
            ret_node_ref,
        }
    }

    fn compact(&mut self) -> Result<Vec<Option<NodeRef>>, String> {
        compact_and_toposort_with_mapping_in_place(self)
    }
}

/// Scheduled operations and the metadata needed to interpret a cycle.
pub(super) struct Prepared<G = Fn> {
    pub(super) body: G,
    pub(super) inputs: Vec<BlockEvalField>,
    pub(super) outputs: Vec<BlockEvalField>,
    pub(super) registers: Vec<BlockEvalField>,
    pub(super) updates: Vec<RegisterUpdate>,
    pub(super) origins: Vec<Option<NodeOrigin>>,
    pub(super) calls: HashMap<usize, BlockCall>,
    pub(super) event_layouts: HashMap<String, BlockEventLayout>,
    pub(super) retained_covers: HashMap<usize, BlockEvalSite>,
    // Child update indices are relative to the corresponding child graph.
    pub(super) callee_updates: HashMap<String, Vec<RegisterUpdate>>,
}

/// A retained call's position in the caller's hierarchy and register snapshot.
pub(super) struct BlockCall {
    pub(super) path: String,
    pub(super) registers: std::ops::Range<usize>,
}

/// Original site of a projected node, including its instance in the block
/// hierarchy.
#[derive(Clone, Debug)]
pub(super) struct NodeOrigin {
    pub(super) instance: Arc<str>,
    pub(super) node_ref: NodeRef,
    pub(super) text_id: usize,
}

/// All writes to one register and its shared reset, indexed by cycle result
/// position.
#[derive(Clone, Default)]
pub struct RegisterUpdate {
    /// Reset bit sample, active-low flag and synchronous reset value.
    pub reset: Option<(usize, bool, IrValue)>,
    /// Write ports in conflict-reporting order.
    pub writes: Vec<Write>,
}

/// The data and optional enable of a register write in the cycle results.
#[derive(Clone)]
pub struct Write {
    /// Write-data field in the cycle result.
    pub data: usize,
    /// Optional load-enable field in the cycle result.
    pub enable: Option<usize>,
    /// Source node used in conflict diagnostics.
    pub node_id: usize,
}

/// One occurrence of a block. Its node range holds either the inlined body
/// or a call and result fields. Both use the same register preorder.
pub(super) struct Instance<'a> {
    block: &'a Block,
    pub(super) callee: Option<&'a Prepared<BlockEvalGraph>>,
    pub(super) path: String,
    pub(super) parent: Option<(usize, &'a str)>,
    children: HashMap<&'a str, usize>,
    pub(super) node_base: usize,
    pub(super) register_base: usize,
    register_index: HashMap<&'a str, usize>,
    pub(super) child_inputs: HashMap<(&'a str, &'a str), NodeRef>,
    output_data: HashMap<&'a str, NodeRef>,
}

impl Instance<'_> {
    /// Returns the projected node reference for a node of this instance
    /// before sorting.
    pub(super) fn projected(&self, node: NodeRef) -> NodeRef {
        NodeRef {
            index: self.node_base + node.index,
        }
    }
}

/// Escaping each segment lets state files distinguish a literal dot from a
/// hierarchy separator.
fn qualified(path: &str, segment: &str) -> String {
    let segment = segment.replace('$', "$$").replace('.', "$d");
    if path.is_empty() {
        segment
    } else {
        format!("{path}.{segment}")
    }
}

/// Enumerates reachable instances in declaration preorder, allocating
/// independent register slots. External blocks elaborate their behavioral
/// model.
fn elaborate<'a>(
    definitions: &'a Definitions<'a>,
    top: &'a Block,
    inline: &HashSet<String>,
) -> Result<Vec<Instance<'a>>, String> {
    let blocks = &definitions.blocks;
    let mut instances: Vec<Instance<'a>> = Vec::new();
    let mut pending = vec![(top, String::new(), None::<(usize, &'a str)>)];
    let mut node_base = 1;
    let mut register_base = 0;
    while let Some((block, path, parent)) = pending.pop() {
        let index = instances.len();
        if let Some((parent_index, name)) = parent {
            instances[parent_index].children.insert(name, index);
        }
        if let Some(callee) = definitions.callees.get(block.name.as_str())
            && !inline.contains(&path)
        {
            let output_data = callee
                .outputs
                .iter()
                .enumerate()
                .map(|(i, port)| (port.name.as_str(), NodeRef { index: 1 + i }))
                .collect();
            instances.push(Instance {
                block,
                callee: Some(callee),
                path,
                parent,
                node_base,
                register_base,
                output_data,
                children: HashMap::new(),
                register_index: HashMap::new(),
                child_inputs: HashMap::new(),
            });
            node_base += 1 + callee.body.results.len();
            register_base += callee.registers.len();
            continue;
        }
        block.reject_inouts("block evaluation")?;
        if block.reset.as_ref().is_some_and(|reset| reset.asynchronous) {
            return Err(format!(
                "block '{}' at instance '{path}' has an unsupported asynchronous reset",
                block.name
            ));
        }
        let clock = block.clock_port_name();
        for inst in block.instantiations.iter().rev() {
            let child_path = qualified(&path, &inst.name);
            let model = inst.referenced_block().ok_or_else(|| {
                format!(
                    "unsupported extern instance '{child_path}' in block '{}'",
                    block.name
                )
            })?;
            let child = blocks.get(model).ok_or_else(|| {
                format!("instance '{child_path}' references missing block '{model}'")
            })?;
            if clock.is_none() && child.clock_port_name().is_some() {
                return Err(format!(
                    "clocked instance '{child_path}' requires a clock on parent block '{}'",
                    block.name
                ));
            }
            // The package verifier requires a child to precede its parent,
            // ruling out recursion.
            pending.push((*child, child_path, Some((index, inst.name.as_str()))));
        }
        let register_index = block
            .registers
            .iter()
            .enumerate()
            .map(|(i, r)| (r.name.as_str(), i))
            .collect();
        let child_inputs = block
            .nodes
            .iter()
            .filter_map(|node| match &node.payload {
                NodePayload::InstantiationInput {
                    instantiation,
                    port_name,
                    arg,
                } => Some(((instantiation.as_str(), port_name.as_str()), *arg)),
                _ => None,
            })
            .collect();
        let output_data = block
            .output_ports()
            .map(|port| (block.port_name(port), block.output_value(port)))
            .collect();
        instances.push(Instance {
            block,
            callee: None,
            path,
            parent,
            children: HashMap::new(),
            node_base,
            register_base,
            register_index,
            child_inputs,
            output_data,
        });
        node_base += block.nodes.len();
        register_base += block.registers.len();
    }
    Ok(instances)
}

/// Results 0..output_count are visible outputs; subsequent elements
/// drive register writes.
pub(super) struct BlockEvalGraphBuilder<'a, 'pkg> {
    pub(super) instances: &'a [Instance<'pkg>],
    top_inputs: HashMap<&'pkg str, NodeRef>,
    pub(super) register_params: usize,
    pub(super) result: Vec<NodeRef>,
    pub(super) updates: Vec<RegisterUpdate>,
}

impl BlockEvalGraphBuilder<'_, '_> {
    /// Record a write operand and give the update plan its result index.
    fn project_result(&mut self, value: NodeRef) -> usize {
        let index = self.result.len();
        self.result.push(value);
        index
    }

    /// Resolves hierarchy connections as data dependencies, leaving Q reads
    /// independent of D.
    fn lower(&mut self, instance_index: usize, node: &Node) -> Result<NodePayload, String> {
        let inst = &self.instances[instance_index];
        match &node.payload {
            NodePayload::InputPort { name, .. } => {
                let value = if let Some((parent_index, child_name)) = inst.parent {
                    let parent = &self.instances[parent_index];
                    let arg = parent
                        .child_inputs
                        .get(&(child_name, name))
                        .ok_or_else(|| {
                            format!(
                                "missing connection to input '{name}' of instance '{}'",
                                inst.path
                            )
                        })?;
                    parent.projected(*arg)
                } else {
                    self.top_inputs[name.as_str()]
                };
                Ok(NodePayload::Unop(Unop::Identity, value))
            }
            NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } => {
                let child = &self.instances[inst.children[instantiation.as_str()]];
                let arg = child.output_data[port_name.as_str()];
                Ok(NodePayload::Unop(Unop::Identity, child.projected(arg)))
            }
            NodePayload::RegisterRead { register } => {
                let index = inst.register_base + inst.register_index[register.as_str()];
                Ok(NodePayload::Unop(
                    Unop::Identity,
                    NodeRef {
                        index: self.register_params + index,
                    },
                ))
            }
            NodePayload::RegisterWrite {
                arg,
                register,
                load_enable,
                reset,
            } => {
                let local_index = inst.register_index[register.as_str()];
                let reg_index = inst.register_base + local_index;
                if self.updates[reg_index].reset.is_none()
                    && let Some(reset) = reset
                {
                    let reset_bit = self.project_result(inst.projected(*reset));
                    let metadata = inst
                        .block
                        .reset
                        .as_ref()
                        .ok_or("register write lacks block reset metadata")?;
                    let value = inst.block.registers[local_index]
                        .reset_value
                        .clone()
                        .ok_or("register write lacks reset value")?;
                    self.updates[reg_index].reset = Some((reset_bit, metadata.active_low, value));
                }
                let data = self.project_result(inst.projected(*arg));
                let enable = load_enable.map(|e| self.project_result(inst.projected(e)));
                self.updates[reg_index].writes.push(Write {
                    data,
                    enable,
                    node_id: node.text_id,
                });
                Ok(NodePayload::Tuple(vec![]))
            }
            // Wiring and register writes have unit graph values; their data
            // edges are represented by outputs, child input aliases or register
            // update records.
            NodePayload::OutputPort { .. }
            | NodePayload::InstantiationInput { .. }
            | NodePayload::Nil => Ok(NodePayload::Tuple(vec![])),
            NodePayload::Assert {
                token,
                activate,
                message,
                label,
            } => {
                let site = if label.is_empty() {
                    format!("node {}", node.text_id)
                } else {
                    label.clone()
                };
                Ok(NodePayload::Assert {
                    token: inst.projected(*token),
                    activate: inst.projected(*activate),
                    message: message.clone(),
                    label: if inst.path.is_empty() {
                        site
                    } else {
                        format!("{}.{site}", inst.path)
                    },
                })
            }
            payload => Ok(remap_payload_with(payload, |(_, dep)| inst.projected(dep))),
        }
    }
}

/// Allocate distinct IDs for the entire projection, including retained calls.
/// Fill gaps so source functions keep their diagnostic IDs, even at
/// `usize::MAX`.
fn fresh_ids(package: &Package) -> impl FnMut() -> usize {
    let used_ids: HashSet<_> = package
        .members
        .iter()
        .flat_map(|member| member.graph().nodes.iter().map(|node| node.text_id))
        .collect();
    let mut ids = (1..=usize::MAX).filter(move |id| !used_ids.contains(id));
    move || ids.next().expect("IR node ID overflow")
}

/// Keep all instances visible to the interpreter's node observers.
pub(super) fn prepare<G: CycleBody>(package: &Package, top: &str) -> Result<Prepared<G>, String> {
    let block = package
        .get_block(top)
        .ok_or_else(|| format!("block '{top}' not found"))?;
    build_block_eval_graph(&Definitions::new(package), block, &mut fresh_ids(package))
}

/// Keep only definitions still called after feedback expansion.
pub(super) fn prepare_program(
    package: &Package,
    top: &str,
    plan_block_inlining: impl FnOnce(&Package) -> HashSet<&str>,
) -> Result<(Prepared<BlockEvalGraph>, Vec<BlockEvalGraph>), String> {
    let block = package
        .get_block(top)
        .ok_or_else(|| format!("block '{top}' not found"))?;
    // A child prepared in isolation reports paths relative to its own root.
    // On failure prefer the original top-relative diagnostic, if available.
    let diagnostic = |error| {
        prepare::<BlockEvalGraph>(package, top)
            .err()
            .unwrap_or(error)
    };
    // Even a standalone block needs event slots for multi-writer registers.
    let hierarchy;
    let retained: Vec<_> = if block.instantiations.is_empty() {
        Vec::new()
    } else {
        hierarchy = collect_block_hierarchy(package, top).map_err(diagnostic)?;
        // Use definition order regardless of the policy's selection order.
        let names = plan_block_inlining(&hierarchy);
        hierarchy
            .members
            .iter()
            .filter_map(|member| match member {
                PackageMember::Block(child)
                    if child.name != top && names.contains(child.name.as_str()) =>
                {
                    Some(child)
                }
                _ => None,
            })
            .collect()
    };
    let mut definitions = Definitions::new(package);
    let mut fresh_id = fresh_ids(package);
    for child in &retained {
        let callee =
            build_block_eval_graph(&definitions, child, &mut fresh_id).map_err(diagnostic)?;
        definitions.callees.insert(child.name.clone(), callee);
    }
    let mut root = build_block_eval_graph::<BlockEvalGraph>(&definitions, block, &mut fresh_id)?;
    // Walk callers before their dependencies, then restore definition order.
    let mut called = HashSet::new();
    let record_calls = |body: &BlockEvalGraph, called: &mut HashSet<String>| {
        for node in &body.nodes {
            if let NodePayload::Invoke { to_apply, .. } = &node.payload {
                called.insert(to_apply.clone());
            }
        }
    };
    if !retained.is_empty() {
        record_calls(&root.body, &mut called);
    }
    let mut callees = Vec::new();
    for block in retained.into_iter().rev() {
        let callee = definitions
            .callees
            .remove(&block.name)
            .expect("prepared definition");
        if called.contains(&callee.body.name) {
            record_calls(&callee.body, &mut called);
            callees.push(callee);
        }
    }
    callees.reverse();
    if !callees.is_empty() || root.updates.iter().any(|u| u.writes.len() > 1) {
        events::build_hierarchy_event_layouts(&mut root, &mut callees, &mut fresh_id)?;
    }
    let bodies = callees
        .into_iter()
        .map(|callee| {
            root.callee_updates
                .insert(callee.body.name.clone(), callee.updates);
            callee.body
        })
        .collect();
    Ok((root, bodies))
}

/// Build the evaluation graph, inlining additional instances when a retained
/// call prevents scheduling. Each retry expands at least one instance.
fn build_block_eval_graph<G: CycleBody>(
    definitions: &Definitions<'_>,
    block: &Block,
    fresh_id: &mut impl FnMut() -> usize,
) -> Result<Prepared<G>, String> {
    let mut inline = HashSet::new();
    loop {
        let instances = elaborate(definitions, block, &inline)?;
        let name = definitions.cycle_name(&block.name);
        if let Some(prepared) =
            try_build_block_eval_graph(definitions, &instances, name, fresh_id, &mut inline)?
        {
            return Ok(prepared);
        }
    }
}

/// Build and schedule the graph for these instances. Return `None` only
/// after adding instances to `inline` for the next attempt.
fn try_build_block_eval_graph<G: CycleBody>(
    definitions: &Definitions<'_>,
    instances: &[Instance<'_>],
    function_name: String,
    fresh_id: &mut impl FnMut() -> usize,
    inline: &mut HashSet<String>,
) -> Result<Option<Prepared<G>>, String> {
    let block = instances[0].block;
    let fields = |port| BlockEvalField {
        name: block.port_name(port).to_owned(),
        ty: block.port_type(port).clone(),
    };
    let inputs: Vec<_> = block.input_ports().map(fields).collect();
    let outputs: Vec<_> = block.output_ports().map(fields).collect();
    let mut registers = Vec::new();
    for inst in instances {
        if let Some(callee) = inst.callee {
            // Descendant names are already escaped within their own scope.
            registers.extend(callee.registers.iter().map(|reg| BlockEvalField {
                name: format!("{}.{}", inst.path, reg.name),
                ty: reg.ty.clone(),
            }));
        } else {
            registers.extend(inst.block.registers.iter().map(|reg| BlockEvalField {
                name: qualified(&inst.path, &reg.name),
                ty: reg.ty.clone(),
            }));
        }
    }
    let last = instances.last().expect("at least the root");
    let param_base = last.node_base
        + last.callee.map_or_else(
            || last.block.nodes.len(),
            |callee| 1 + callee.body.results.len(),
        );
    let mut builder = BlockEvalGraphBuilder {
        instances,
        top_inputs: block
            .input_ports()
            .enumerate()
            .map(|(i, port)| {
                (
                    block.port_name(port),
                    NodeRef {
                        index: param_base + i,
                    },
                )
            })
            .collect(),
        register_params: param_base + inputs.len(),
        result: block
            .output_ports()
            .map(|port| instances[0].projected(block.output_value(port)))
            .collect(),
        updates: (0..registers.len())
            .map(|_| RegisterUpdate::default())
            .collect(),
    };
    let mut graph = NodeGraph::new(function_name);
    let mut origins = vec![None];
    let mut calls = HashMap::new();
    for (index, inst) in instances.iter().enumerate() {
        if let Some(callee) = inst.callee {
            builder.emit_call(inst, callee, &mut graph, fresh_id)?;
            calls.insert(
                graph.nodes[inst.node_base].text_id,
                BlockCall {
                    path: inst.path.clone(),
                    registers: inst.register_base..inst.register_base + callee.registers.len(),
                },
            );
            origins.resize(graph.nodes.len(), None);
            continue;
        }
        let path: Arc<str> = Arc::from(inst.path.as_str());
        for (source_index, node) in inst.block.nodes.iter().enumerate() {
            graph.nodes.push(Node {
                name: None,
                ty: node.ty.clone(),
                text_id: fresh_id(),
                pos: node.pos.clone(),
                // Rewrites may leave removed nodes with their original
                // annotated types. Preserve those tombstones until compaction
                // checks and removes them.
                payload: if source_index != 0 && matches!(node.payload, NodePayload::Nil) {
                    NodePayload::Nil
                } else {
                    builder.lower(index, node)?
                },
            });
            origins.push(Some(NodeOrigin {
                instance: Arc::clone(&path),
                node_ref: NodeRef {
                    index: source_index,
                },
                text_id: node.text_id,
            }));
        }
    }
    let mut params = Vec::new();
    for (index, field) in inputs.iter().chain(&registers).enumerate() {
        params.push(NodeRef {
            index: graph.nodes.len(),
        });
        graph.nodes.push(Node {
            name: None,
            ty: field.ty.clone(),
            text_id: fresh_id(),
            pos: None,
            payload: if index < inputs.len() {
                NodePayload::InputPort {
                    name: field.name.clone(),
                    sv_type: None,
                }
            } else {
                NodePayload::RegisterRead {
                    register: field.name.clone(),
                }
            },
        });
        origins.push(None);
    }
    let mut body = G::finish(
        BlockEvalGraph {
            graph,
            params,
            results: builder.result,
        },
        fresh_id,
    );
    // A parent and a child can each be acyclic alone, but their wiring can
    // close a combinational loop. This also schedules reused instances for a
    // single pass per edge.
    let Some(mapping) =
        block_call_lowering::schedule(&mut body, definitions, instances, inline, fresh_id)
            .map_err(|e| format!("cannot schedule block '{}': {e}", block.name))?
    else {
        return Ok(None);
    };
    let mut sorted = vec![None; body.nodes.len()];
    for (origin, new_ref) in origins.into_iter().zip(mapping) {
        if let Some(new_ref) = new_ref {
            sorted[new_ref.index] = origin;
        }
    }
    Ok(Some(Prepared {
        body,
        inputs,
        outputs,
        registers,
        updates: builder.updates,
        origins: sorted,
        calls,
        retained_covers: HashMap::new(),
        event_layouts: HashMap::new(),
        callee_updates: HashMap::new(),
    }))
}

#[cfg(test)]
mod tests {
    use crate::IrValue;
    use crate::block_eval::{BlockEvalError, BlockEvaluator, RegisterInit};
    use crate::ir_parser::Parser;

    #[test]
    fn projection_fills_gaps_even_when_the_maximum_id_is_taken() {
        let mut pkg = Parser::new(
            r#"package sparse
top fn f(x: bits[1] id=2) -> bits[1] {
  ret y: bits[1] = not(x, id=3)
}"#,
        )
        .parse_and_verify_package()
        .unwrap();
        let f = pkg.get_top_fn_mut().unwrap();
        let ret = f.ret_node_ref.unwrap();
        f.get_node_mut(ret).text_id = usize::MAX;

        let mut fresh_id = super::fresh_ids(&pkg);
        assert_eq!([fresh_id(), fresh_id()], [1, 3]);
    }

    #[test]
    fn instance_paths_distinguish_literal_separators_and_attribute_child_failures() {
        let ir = r#"package test

block leaf(clk: clock) {
  reg q(bits[1])
  current: bits[1] = register_read(register=q, id=1)
  hold: () = register_write(current, register=q, id=2)
  start: token = after_all(id=3)
  check: token = assert(start, current, message="q must be one", id=4)
}

block nested(clk: clock) {
  instantiation b(block=leaf, kind=block)
}

block unrelated(clk: clock, rst: bits[1]) {
  #![reset(port="rst", asynchronous=true, active_low=false)]
  rst: bits[1] = input_port(name=rst, id=5)
}

top block dut(clk: clock) {
  instantiation a(block=nested, kind=block)
  instantiation direct(block=leaf, kind=block)
  instantiation escaped(block=leaf, kind=block)
}
"#;
        let mut pkg = Parser::new(ir).parse_and_validate_package().unwrap();
        // Direct Rust producers can use punctuation in these names.
        let dut = pkg.get_block_mut("dut").unwrap();
        dut.instantiations[1].name = "a.b".to_string();
        dut.instantiations[2].name = "a$db".to_string();

        let evaluator = BlockEvaluator::prepare(&pkg, "dut").unwrap();
        let names: Vec<_> = evaluator
            .registers()
            .iter()
            .map(|field| field.name.as_str())
            .collect();
        assert_eq!(names, ["a.b.q", "a$db.q", "a$$db.q"]);
        let state = evaluator
            .initial_state(RegisterInit::Supplied(vec![
                IrValue::bool(true),
                IrValue::bool(false),
                IrValue::bool(true),
            ]))
            .unwrap();
        let BlockEvalError::Runtime(failure) = evaluator.step(&state, &[]).unwrap_err() else {
            panic!("expected an assertion failure in the second instance")
        };
        assert_eq!(failure.assertion_failures.len(), 1);
        assert_eq!(failure.assertion_failures[0].label, "a$db.node 4");
    }

    #[test]
    fn unsupported_instances_only_fail_when_reachable_from_the_selected_top() {
        let ir = r#"package test
fn stub() -> bits[1] {
  ret zero: bits[1] = literal(value=0, id=1)
}
block foreign() {
  instantiation external(foreign_function=stub, kind=extern)
}
block clocked(clk: clock) {
}
block missing_clock() {
  instantiation child(block=clocked, kind=block)
}
top block empty() {
}
"#;
        let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
        BlockEvaluator::prepare(&pkg, "empty").unwrap();
        for (top, expected) in [
            (
                "foreign",
                "unsupported extern instance 'external' in block 'foreign'",
            ),
            (
                "missing_clock",
                "clocked instance 'child' requires a clock on parent block 'missing_clock'",
            ),
        ] {
            match BlockEvaluator::prepare(&pkg, top) {
                Err(BlockEvalError::Preparation(actual)) => assert_eq!(actual, expected),
                _ => panic!("expected a preparation error for {top}"),
            }
        }
    }

    #[test]
    fn hierarchy_feedback_uses_old_q_and_each_blocks_reset_polarity() {
        let ir = r#"package test

block leaf(clk: clock, rst_n: bits[1], d: bits[1], out: bits[1]) {
  #![reset(port="rst_n", asynchronous=false, active_low=true)]
  reg q(bits[1], reset_value=1)
  rst_n: bits[1] = input_port(name=rst_n, id=1)
  d: bits[1] = input_port(name=d, id=2)
  old: bits[1] = register_read(register=q, id=3)
  w: () = register_write(d, register=q, reset=rst_n, id=4)
  out: () = output_port(old, name=out, id=5)
}

top block feedback(clk: clock, rst: bits[1], out: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg q(bits[1], reset_value=0)
  instantiation child(block=leaf, kind=block)
  rst: bits[1] = input_port(name=rst, id=6)
  q1: bits[1] = register_read(register=q, id=7)
  q2: bits[1] = instantiation_output(instantiation=child, port_name=out, id=8)
  invert: bits[1] = not(q2, id=9)
  w1: () = register_write(q2, register=q, reset=rst, id=10)
  w2: () = instantiation_input(invert, instantiation=child, port_name=d, id=11)
  connect_reset: () = instantiation_input(rst, instantiation=child, port_name=rst_n, id=12)
  out: () = output_port(q1, name=out, id=13)
}
"#;
        let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
        let evaluator = BlockEvaluator::prepare(&pkg, "feedback").unwrap();
        let low = IrValue::bool(false);
        let high = IrValue::bool(true);
        let start = evaluator
            .initial_state(RegisterInit::Supplied(vec![low.clone(), high.clone()]))
            .unwrap();
        let reset_child = evaluator.step(&start, std::slice::from_ref(&low)).unwrap();
        assert_eq!(reset_child.outputs, [low.clone()]);
        assert_eq!(
            reset_child.next_state.values(),
            [high.clone(), high.clone()]
        );
        let reset_parent = evaluator
            .step(&reset_child.next_state, std::slice::from_ref(&high))
            .unwrap();
        assert_eq!(reset_parent.outputs, [high]);
        assert_eq!(reset_parent.next_state.values(), [low.clone(), low]);

        // Bypassing the child's register closes a cycle through the parent's
        // inverter.
        let invalid = ir.replace("output_port(old, name=out", "output_port(d, name=out");
        let pkg = Parser::new(&invalid).parse_and_validate_package().unwrap();
        match BlockEvaluator::prepare(&pkg, "feedback") {
            Err(BlockEvalError::Preparation(error)) => {
                assert!(error.contains("cycle detected"), "{error}")
            }
            _ => panic!("expected a combinational cycle during preparation"),
        }
    }
}
