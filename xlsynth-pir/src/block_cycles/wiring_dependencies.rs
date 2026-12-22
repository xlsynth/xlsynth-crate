// SPDX-License-Identifier: Apache-2.0

//! Refine only feedback paths. Children have already been checked in
//! isolation. For each selected child output we need just the corresponding
//! parts of its inputs, independent of which instance made the request.

use std::collections::HashMap;

use super::bit_ranges::{BitRange, Piece, Routing};
use super::{
    BuilderError, DependencyGraph, FunctionDependencies, Projection, invalid, verify_dependencies,
};
use crate::ir::{self, Block, NodeGraph, NodePayload, NodeRef, Type, Unop};
use crate::ir_utils::sccs_from_dependencies;

/// Trace all cyclic components so a false cycle cannot hide a genuine one
/// elsewhere in the same block. Ordinary acyclic blocks never enter this path.
pub(super) fn verify<'a, 'p: 'a>(
    block: &'a Block,
    coarse: &DependencyGraph,
    get_block: &dyn Fn(&str) -> Option<&'p Block>,
    functions: &mut FunctionDependencies<'_, 'p>,
) -> Result<(), BuilderError> {
    let mut root = Cone::default();
    for component in sccs_from_dependencies(&coarse.dependencies) {
        if component.cyclic {
            for node in component.nodes {
                let (index, fields) = coarse.value(node.index);
                root.intern(Demand {
                    value: Projection::at(NodeRef { index }, fields),
                    bits: None,
                });
            }
        }
    }

    let top = Key::Block(&block.name);
    let mut context = Context {
        definitions: HashMap::from([(top, Definition::block(block))]),
        summaries: HashMap::new(),
    };
    let mut stack = vec![(top, root)];
    let mut budget = MAX_RANGE_WORK;
    let mut edges = Vec::new();

    // Suspend callers until their requested summary is available. Neither
    // nested invokes nor a long sequence of slices uses the Rust call stack.
    while let Some((key, cone)) = stack.last_mut() {
        let Some(request) = cone.values.get(cone.next) else {
            let (key, cone) = stack.pop().unwrap();
            if stack.is_empty() {
                return verify_dependencies(block, &edges, |i| cone.values[i].value.index);
            }
            context
                .summaries
                .insert((key, cone.values[0].clone()), cone.inputs);
            continue;
        };
        let step = context.step(*key, request, get_block, functions)?;
        // Charge for a new summary even when it reaches no inputs.
        let work = match &step {
            Step::Operands(deps) => 1 + deps.len(),
            Step::Input | Step::Summary(..) => 1,
        };
        budget = budget.checked_sub(work).ok_or_else(|| {
            invalid(format!(
                "bit-range analysis of '{}' exceeded its wiring expansion budget",
                block.name
            ))
        })?;
        match step {
            Step::Summary(child, result) => {
                let mut child_cone = Cone::default();
                child_cone.intern(result);
                stack.push((child, child_cone));
                continue;
            }
            Step::Input => {
                cone.inputs.push(request.clone());
                if *key == top {
                    edges.push(Vec::new());
                }
            }
            Step::Operands(deps) => {
                let mut inputs = Vec::new();
                for dep in deps {
                    let index = cone.intern(dep);
                    if *key == top {
                        inputs.push(index);
                    }
                }
                if *key == top {
                    edges.push(inputs);
                }
            }
        }
        cone.next += 1;
    }
    unreachable!("the root cone returns its cycle check")
}

// A single-bit shift around a bus can request one distinct slice per bit.
// Bound expansion across all callees, independent of the numeric bus widths.
const MAX_RANGE_WORK: usize = 1_000_000;

/// A summary key includes the definition and the projected output, never
/// the instance path. The same input ranges serve every use of that output.
struct Context<'a> {
    definitions: HashMap<Key<'a>, Definition<'a>>,
    summaries: HashMap<(Key<'a>, Demand), Vec<Demand>>,
}

enum Step<'a> {
    Input,
    Operands(Vec<Demand>),
    Summary(Key<'a>, Demand),
}

impl<'a> Context<'a> {
    /// Substitute a cached input selection at a call or instance boundary.
    /// A cache miss returns the callee and the output to trace first.
    fn step<'p: 'a>(
        &mut self,
        key: Key<'a>,
        request: &Demand,
        get_block: &dyn Fn(&str) -> Option<&'p Block>,
        functions: &mut FunctionDependencies<'_, 'p>,
    ) -> Result<Step<'a>, BuilderError> {
        let graph = self.definitions[&key].graph;
        let payload = &graph.nodes[request.value.index].payload;
        let deps = match payload {
            NodePayload::InputPort { .. } | NodePayload::Param => return Ok(Step::Input),
            NodePayload::InstantiationInput { arg, .. } => vec![request.at(*arg)],
            NodePayload::InstantiationOutput {
                instantiation,
                port_name,
            } => {
                let Some(&name) = self.definitions[&key].children.get(instantiation.as_str())
                else {
                    // Opaque externs have no traversable behavioral model.
                    return Ok(Step::Operands(vec![]));
                };
                let child = Key::Block(name);
                if let std::collections::hash_map::Entry::Vacant(slot) =
                    self.definitions.entry(child)
                {
                    let block = get_block(name)
                        .ok_or_else(|| invalid(format!("missing block '{name}'")))?;
                    slot.insert(Definition::block(block));
                }
                let callee = &self.definitions[&child];
                let result = request.at(callee.outputs[port_name.as_str()]);
                let Some(inputs) = self.summaries.get(&(child, result.clone())) else {
                    return Ok(Step::Summary(child, result));
                };
                let connections = &self.definitions[&key].connections;
                let mut edges = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let NodePayload::InputPort { name, .. } =
                        &callee.graph.nodes[input.value.index].payload
                    else {
                        return Err(invalid("expected child input port"));
                    };
                    // Retain the sink node for the instance/port cycle witness.
                    let connection = connections
                        .get(&(instantiation.as_str(), name.as_str()))
                        .ok_or_else(|| {
                            invalid(format!(
                                "unconnected input '{name}' on instance '{instantiation}'"
                            ))
                        })?;
                    edges.push(input.at(*connection));
                }
                edges
            }
            NodePayload::Invoke { to_apply, operands } => {
                let function = (functions.get_fn)(to_apply)
                    .ok_or_else(|| invalid(format!("missing invoked function '{to_apply}'")))?;
                if function.ffi_proto().is_some() {
                    operands.iter().copied().map(Demand::whole).collect()
                } else {
                    let child = Key::Function(&function.name);
                    let result = request.at(function
                        .ret_node_ref
                        .ok_or_else(|| invalid("missing return value"))?);
                    let Some(params) = self.summaries.get(&(child, result.clone())) else {
                        self.definitions
                            .entry(child)
                            .or_insert_with(|| Definition::function(function));
                        return Ok(Step::Summary(child, result));
                    };
                    let ordinals = &self.definitions[&child].params;
                    params
                        .iter()
                        .map(|param| param.at(operands[ordinals[&param.value.index]]))
                        .collect()
                }
            }
            _ => request.operands(self.definitions.get_mut(&key).unwrap(), functions)?,
        };
        Ok(Step::Operands(deps))
    }
}

/// A selected tuple field, optionally restricted to a contiguous bit range.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct Demand {
    value: Projection,
    bits: Option<BitRange>,
}

impl Demand {
    fn whole(node: NodeRef) -> Self {
        Self {
            value: Projection::whole(node),
            bits: None,
        }
    }

    /// Transfer a selection across a port or a parameter boundary.
    fn at(&self, node: NodeRef) -> Self {
        Self {
            value: Projection::at(node, &self.value.fields),
            bits: self.bits,
        }
    }

    /// Follow wiring without splitting logic into individual bits. Tuple
    /// selectors may pass the request through to a nested bits value.
    fn operands(
        &self,
        definition: &mut Definition,
        functions: &mut FunctionDependencies<'_, '_>,
    ) -> Result<Vec<Self>, BuilderError> {
        let graph = definition.graph;
        let index = self.value.index;
        let node = &graph.nodes[index];
        if let Type::Bits(width) = node.ty {
            let piece = Piece {
                node: NodeRef { index },
                range: self.bits.unwrap_or(BitRange { start: 0, width }),
            };
            if let Some(wiring) = definition.routing.project(graph, piece) {
                return Ok(wiring
                    .inputs()
                    .iter()
                    .map(|piece| Self {
                        value: Projection::whole(piece.node),
                        bits: Some(piece.range),
                    })
                    .collect());
            }
        }
        let bits = match node.payload {
            NodePayload::Tuple(_)
            | NodePayload::TupleIndex { .. }
            | NodePayload::Unop(Unop::Identity, _) => self.bits,
            _ => None,
        };
        Ok(functions
            .dependencies(index, &self.value.fields, &node.payload)?
            .into_iter()
            .map(|value| Self { value, bits })
            .collect())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Key<'a> {
    Block(&'a str),
    Function(&'a str),
}

/// Index boundaries once per referenced definition, independent of the number
/// of requested ranges or instances of the definition.
struct Definition<'a> {
    graph: &'a NodeGraph,
    routing: Routing,
    outputs: HashMap<&'a str, NodeRef>,
    children: HashMap<&'a str, &'a str>,
    connections: HashMap<(&'a str, &'a str), NodeRef>,
    params: HashMap<usize, usize>,
}

impl<'a> Definition<'a> {
    fn block(block: &'a Block) -> Self {
        Self {
            graph: block,
            routing: Routing::default(),
            outputs: block
                .output_ports()
                .map(|port| (block.port_name(port), block.output_value(port)))
                .collect(),
            children: block
                .instantiations
                .iter()
                .filter_map(|inst| Some((inst.name.as_str(), inst.referenced_block()?)))
                .collect(),
            connections: block
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(index, node)| {
                    if let NodePayload::InstantiationInput {
                        instantiation,
                        port_name,
                        ..
                    } = &node.payload
                    {
                        Some((
                            (instantiation.as_str(), port_name.as_str()),
                            NodeRef { index },
                        ))
                    } else {
                        None
                    }
                })
                .collect(),
            params: HashMap::new(),
        }
    }

    fn function(function: &'a ir::Fn) -> Self {
        Self {
            graph: function,
            routing: Routing::default(),
            outputs: HashMap::new(),
            children: HashMap::new(),
            connections: HashMap::new(),
            params: function
                .params
                .iter()
                .enumerate()
                .map(|(i, param)| (param.index, i))
                .collect(),
        }
    }
}

/// A worklist of distinct projections. Only the root needs explicit edges;
/// child queries retain just the input projections reached from one output.
#[derive(Default)]
struct Cone {
    next: usize,
    values: Vec<Demand>,
    indices: HashMap<Demand, usize>,
    inputs: Vec<Demand>,
}

impl Cone {
    /// Reuse a demand already scheduled for this cone.
    fn intern(&mut self, demand: Demand) -> usize {
        *self.indices.entry(demand.clone()).or_insert_with(|| {
            let index = self.values.len();
            self.values.push(demand);
            index
        })
    }
}
