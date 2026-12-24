// SPDX-License-Identifier: Apache-2.0

//! Check fixed-latency paths in verified Block IR, before optimization.
//! Follow the output backwards, preserving tuple fields across registers.
//! Propagate time forwards only from the requested source. In particular a
//! FIFO counter that also feeds the output does not have to be a pipeline.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use xlsynth_pir::block_cycles::field_dependencies::{FunctionDependencies, Projection};
use xlsynth_pir::ir::{self, Block, NodeGraph, NodePayload as Op, NodeRef, Package, Type};
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;

/// Limit analysis of very large packed shifts, replicated blocks, or loops.
/// Reject an inconclusive assertion rather than silently skipping paths.
const MAX_PROJECTIONS: usize = 1_000_000;

/// Local text IDs survive sorting. Physical outputs are created after the block
/// body.
pub(crate) enum Node {
    Local(usize),
    Output(String),
}

/// A zero-cost reference to a node or port field, not a new IR operation.
pub(crate) struct Point {
    pub label: String,
    pub node: Node,
    pub fields: Vec<usize>,
}

/// A fixed delay, or a set of arrivals that must coincide. At most one
/// endpoint is a list, so a check describes a fan-in or a fan-out.
pub(crate) struct Check {
    pub sources: Vec<Point>,
    pub destinations: Vec<Point>,
    pub cycles: Option<u64>,
    pub location: String,
}

/// Resolve local IDs only after the builder has sorted and rebased the nodes.
/// Share the physical connections across all assertions in the block.
pub(crate) fn check(
    package: &Package,
    name: &str,
    base: usize,
    checks: &[Check],
) -> Result<(), String> {
    let block = package
        .get_block(name)
        .ok_or_else(|| format!("missing block '{name}'"))?;
    let nodes: HashMap<_, _> = block
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.text_id, NodeRef { index }))
        .collect();
    let resolve = |point: &Point| -> Result<Projection, String> {
        let node = match &point.node {
            Node::Local(id) => *nodes
                .get(&(base + id))
                .ok_or("missing local timing binding")?,
            Node::Output(port) => block.output_value(
                block
                    .get_output_port(port)
                    .ok_or_else(|| format!("missing output '{port}'"))?,
            ),
        };
        Ok(Projection::at(node, &point.fields))
    };

    let get_fn = |name: &str| package.get_fn(name);
    let mut functions = FunctionDependencies::new(&get_fn);
    let mut wiring = HashMap::new();
    for check in checks {
        let mut first = None;
        for from in &check.sources {
            let source = resolve(from)?;
            for to in &check.destinations {
                let end = Signal {
                    scope: 0,
                    value: resolve(to)?,
                    bits: None,
                };
                let (stage, trace) = distance(
                    package,
                    block,
                    source.clone(),
                    end,
                    &mut functions,
                    &mut wiring,
                )
                .map_err(|why| {
                    format!("{}: {} -> {}: {why}", check.location, from.label, to.label)
                })?;
                if let Some(expected) = check.cycles {
                    if stage != expected {
                        return Err(format!(
                            "{}: {} -> {}: expected {expected} cycles, found {stage}{trace}",
                            check.location, from.label, to.label
                        ));
                    }
                } else if let Some((other, expected, other_trace)) = &first {
                    if stage != *expected {
                        return Err(format!(
                            "{}: misaligned arrivals from {}:\n  {other} @{expected}{other_trace}\n  {} @{stage}{trace}",
                            check.location, from.label, to.label
                        ));
                    }
                } else {
                    first = Some((&to.label, stage, trace));
                }
            }
        }
    }
    Ok(())
}

/// One field in a concrete instance. Sibling SRAMs must not share nodes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Signal {
    scope: usize,
    value: Projection,
    bits: Option<Range<usize>>,
}

/// Cache physical connections once per block definition.
struct Wiring<'p> {
    registers: ir::RegisterAccesses<'p>,
    connections: HashMap<(&'p str, &'p str), NodeRef>,
}

impl<'p> Wiring<'p> {
    /// Index registers and instance ports once, even for a replicated child.
    fn new(block: &'p Block) -> Self {
        let mut connections = HashMap::new();
        for node in &block.nodes {
            if let Op::InstantiationInput {
                instantiation,
                port_name,
                arg,
            } = &node.payload
            {
                connections.insert((instantiation.as_str(), port_name.as_str()), *arg);
            }
        }
        Self {
            registers: block.register_accesses(),
            connections,
        }
    }
}

/// Calls have no clock edge. Keep their arguments local to each call site
/// so that a slice of a packed delay line can be traced through a helper.
#[derive(Clone, Copy)]
enum Scope<'p> {
    Block(&'p Block, Option<(usize, &'p str)>),
    Call {
        function: &'p ir::Fn,
        parent: usize,
        site: usize,
        iteration: usize,
    },
}

impl<'p> Scope<'p> {
    fn graph(self) -> &'p NodeGraph {
        match self {
            Scope::Block(block, _) => block,
            Scope::Call { function, .. } => function,
        }
    }

    fn block(self) -> &'p Block {
        let Scope::Block(block, _) = self else {
            unreachable!("block operation in a function")
        };
        block
    }
}

/// Intern each block instance and call site once per backwards traversal.
/// The same definition can occur at different pipeline depths.
struct Scopes<'p> {
    nodes: Vec<Scope<'p>>,
    instances: HashMap<(usize, &'p str), usize>,
    calls: HashMap<(usize, usize, usize), usize>,
}

impl<'p> Scopes<'p> {
    fn new(root: &'p Block) -> Self {
        Self {
            nodes: vec![Scope::Block(root, None)],
            instances: HashMap::new(),
            calls: HashMap::new(),
        }
    }

    /// Resolve an instance only when the selected output depends on it.
    fn instance(
        &mut self,
        package: &'p Package,
        parent: usize,
        name: &'p str,
    ) -> Result<usize, String> {
        let key = (parent, name);
        if let Some(&child) = self.instances.get(&key) {
            return Ok(child);
        }
        let inst = self.nodes[parent]
            .block()
            .instantiations
            .iter()
            .find(|i| i.name == name && i.kind.is_block())
            .ok_or_else(|| format!("unsupported instance '{name}'"))?;
        let target = package
            .get_block(&inst.block)
            .ok_or_else(|| format!("missing block '{}'", inst.block))?;
        let id = self.nodes.len();
        self.nodes.push(Scope::Block(target, Some(key)));
        self.instances.insert(key, id);
        Ok(id)
    }

    /// A loop iteration is a call with its own carry argument.
    fn call(
        &mut self,
        function: &'p ir::Fn,
        parent: usize,
        site: usize,
        iteration: usize,
    ) -> usize {
        *self
            .calls
            .entry((parent, site, iteration))
            .or_insert_with(|| {
                self.nodes.push(Scope::Call {
                    function,
                    parent,
                    site,
                    iteration,
                });
                self.nodes.len() - 1
            })
    }

    /// Follow a parameter back to its caller, or to the previous iteration
    /// for a loop carry. The induction variable has no signal dependency.
    fn argument(&mut self, owner: Scope<'p>, index: usize) -> Option<(usize, NodeRef)> {
        let Scope::Call {
            function,
            parent,
            site,
            iteration,
        } = owner
        else {
            unreachable!()
        };
        let i = function
            .param_index(NodeRef { index })
            .expect("verified function parameter");
        match &self.nodes[parent].graph().nodes[site].payload {
            Op::Invoke { operands, .. } => Some((parent, operands[i])),
            // Counted loop body signature: (index, carry, invariants...).
            Op::CountedFor {
                init,
                invariant_args,
                ..
            } => match i {
                0 => None,
                1 if iteration == 0 => Some((parent, *init)),
                1 => Some((
                    self.call(function, parent, site, iteration - 1),
                    function.ret_node_ref.expect("verified loop body"),
                )),
                _ => Some((parent, invariant_args[i - 2])),
            },
            _ => unreachable!(),
        }
    }
}

/// Bound expression work even when both operands reuse the same subtree.
const INDEX_EXPRESSION_BUDGET: usize = 64;

/// Resolve only statically known array indices, including the induction
/// variable of a particular counted-for iteration. Do not guess a dynamic
/// address.
fn static_index(
    graph: &NodeGraph,
    node: NodeRef,
    induction: Option<(NodeRef, usize)>,
    remaining: &mut usize,
) -> Option<usize> {
    *remaining = remaining.checked_sub(1)?;
    let Type::Bits(width) = graph.get_node_ty(node) else {
        return None;
    };
    let value = match graph.get_node(node).payload {
        Op::Literal(ref value) => ir_bits_to_usize(value.as_bits().ok()?)?,
        Op::Param if induction.is_some_and(|(param, _)| param == node) => induction?.1,
        Op::Binop(op, a, b) => {
            let lhs = static_index(graph, a, induction, remaining)?;
            let rhs = static_index(graph, b, induction, remaining)?;
            match op {
                ir::Binop::Add => lhs.checked_add(rhs)?,
                ir::Binop::Sub => lhs.checked_sub(rhs)?,
                ir::Binop::Umul => lhs.checked_mul(rhs)?,
                ir::Binop::Umod => lhs.checked_rem(rhs)?,
                _ => return None,
            }
        }
        _ => return None,
    };
    // A wrapped offset is not a known address.
    (*width >= usize::BITS as usize || value < (1usize << *width)).then_some(value)
}

/// Select the corresponding member of a constructed array, or follow the one
/// update that wrote the selected lane. Array and tuple indices share the same
/// innermost-first representation across registers and function arguments.
fn array_dependency(
    graph: &NodeGraph,
    value: &Projection,
    induction: Option<(NodeRef, usize)>,
) -> Result<Option<Projection>, String> {
    let index = |idx| {
        let mut remaining = INDEX_EXPRESSION_BUDGET;
        static_index(graph, idx, induction, &mut remaining)
    };
    let op = &graph.nodes[value.index].payload;
    let next = match op {
        Op::ArrayIndex { array, indices, .. } if indices.len() == 1 => {
            let Type::Array(ty) = graph.get_node_ty(*array) else {
                unreachable!()
            };
            let mut path = Projection::at(*array, &value.fields);
            let Some(lane) = index(indices[0]) else {
                return Ok(None);
            };
            path.fields
                .push(lane.min(ty.element_count.saturating_sub(1)));
            path
        }
        Op::Array(elements) if !value.fields.is_empty() => {
            let (lane, rest) = value.fields.split_last().unwrap();
            Projection::at(
                *elements
                    .get(*lane)
                    .ok_or("array projection out of bounds")?,
                rest,
            )
        }
        Op::ArrayUpdate {
            array,
            indices,
            value: update,
            ..
        } if !value.fields.is_empty() && indices.len() == 1 => {
            let (lane, rest) = value.fields.split_last().unwrap();
            let Some(pos) = index(indices[0]) else {
                return Ok(None);
            };
            if *lane == pos {
                Projection::at(*update, rest)
            } else {
                Projection::at(*array, &value.fields)
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(next))
}

/// BX may either register a record intact or wire its members directly.
/// Follow only tuple construction and projection, not the logic producing
/// a member: e.g. the launch of a gated valid is the gate, not its reset.
fn launch_wires(
    block: &Block,
    root: Projection,
) -> Result<HashMap<usize, Vec<Vec<usize>>>, String> {
    let mut wires = HashMap::<usize, Vec<Vec<usize>>>::new();
    let mut pending = vec![root];
    let mut seen = HashSet::new();
    while let Some(mut value) = pending.pop() {
        if !seen.insert(value.clone()) {
            continue;
        }
        if seen.len() > MAX_PROJECTIONS {
            return Err("launch exceeds the projection budget".into());
        }
        if let Some(next) = array_dependency(block, &value, None)? {
            pending.push(next);
            continue;
        }
        match &block.nodes[value.index].payload {
            Op::Tuple(elements) => {
                if let Some(field) = value.fields.pop() {
                    value.index = elements[field].index;
                    pending.push(value);
                } else {
                    pending.extend(elements.iter().copied().map(Projection::whole));
                }
            }
            Op::TupleIndex { tuple, index } => {
                value.fields.push(*index);
                value.index = tuple.index;
                pending.push(value);
            }
            Op::Literal(_) => { /* Constants do not define a launch. */ }
            Op::Unop(ir::Unop::Identity, arg) => {
                value.index = arg.index;
                pending.push(value);
            }
            _ => wires.entry(value.index).or_default().push(value.fields),
        }
    }
    Ok(wires)
}

/// Build edges backwards from the capture port, stopping at the launch
/// signal. Keep slices on wiring operations so a packed shift register
/// is a fixed delay rather than an apparent feedback loop.
fn distance<'p>(
    package: &'p Package,
    root: &'p Block,
    launch: Projection,
    end: Signal,
    functions: &mut FunctionDependencies<'_, 'p>,
    wiring: &mut HashMap<&'p str, Wiring<'p>>,
) -> Result<(u64, String), String> {
    let wires = launch_wires(root, launch)?;
    let mut starts = Vec::new();
    let mut scopes = Scopes::new(root);
    let mut users: HashMap<Signal, Vec<(Signal, u64)>> = HashMap::new();
    let mut seen = HashSet::new();
    let mut pending = vec![end.clone()];
    while let Some(signal) = pending.pop() {
        if !seen.insert(signal.clone()) {
            continue;
        }
        if seen.len() > MAX_PROJECTIONS {
            return Err("latency check exceeds the projection budget".into());
        }
        if signal.scope == 0
            && let Some(fields) = wires.get(&signal.value.index)
            && fields.iter().any(|path| {
                signal.value.fields.ends_with(path) || path.ends_with(&signal.value.fields)
            })
        {
            starts.push(signal);
            continue;
        }
        let scope = signal.scope;
        let owner = scopes.nodes[scope];
        let graph = owner.graph();
        let value = &signal.value;
        let fields = &value.fields;
        let bits = signal.bits.clone();
        let op = &graph.nodes[value.index].payload;
        let mut edge = |scope, value, bits, delay| {
            let input = Signal { scope, value, bits };
            users
                .entry(input.clone())
                .or_default()
                .push((signal.clone(), delay));
            pending.push(input);
        };
        let induction = if let Scope::Call {
            parent,
            site,
            iteration,
            function,
        } = owner
            && let Op::CountedFor { stride, .. } = scopes.nodes[parent].graph().nodes[site].payload
        {
            iteration
                .checked_mul(stride)
                .map(|i| (function.params[0], i))
        } else {
            None
        };
        if let Some(next) = array_dependency(graph, value, induction)? {
            edge(scope, next, bits, 0);
            continue;
        }
        match op {
            Op::RegisterRead { register } => {
                let block = owner.block();
                let local = wiring
                    .entry(block.name.as_str())
                    .or_insert_with(|| Wiring::new(block));
                let write = local.registers.unique_write(register)?;
                let Op::RegisterWrite {
                    arg, load_enable, ..
                } = block.get_node(write).payload
                else {
                    unreachable!()
                };
                edge(scope, Projection::at(arg, fields), bits, 1);
                // A read enable may be the very signal the author named.
                if let Some(enable) = load_enable {
                    edge(scope, Projection::whole(enable), None, 1);
                }
            }
            Op::InstantiationOutput {
                instantiation,
                port_name,
            } => {
                let child = scopes.instance(package, scope, instantiation)?;
                let target = scopes.nodes[child].block();
                let output = target
                    .get_output_port(port_name)
                    .ok_or_else(|| format!("missing output '{port_name}'"))?;
                edge(
                    child,
                    Projection::at(target.output_value(output), fields),
                    bits,
                    0,
                );
            }
            Op::InputPort { name, .. } => {
                if let Scope::Block(_, Some((parent, instance))) = owner {
                    let caller = scopes.nodes[parent].block();
                    let local = wiring
                        .entry(caller.name.as_str())
                        .or_insert_with(|| Wiring::new(caller));
                    let arg = local
                        .connections
                        .get(&(instance, name.as_str()))
                        .ok_or_else(|| format!("missing input '{instance}.{name}'"))?;
                    edge(parent, Projection::at(*arg, fields), bits, 0);
                }
            }
            Op::CountedFor {
                trip_count: 0,
                init,
                ..
            } => {
                edge(scope, Projection::at(*init, fields), bits, 0);
            }
            Op::Invoke { to_apply: name, .. } | Op::CountedFor { body: name, .. } => {
                let function = package
                    .get_fn(name)
                    .ok_or_else(|| format!("missing function '{name}'"))?;
                if function.ffi_proto().is_some() {
                    return Err(format!("opaque function '{name}'"));
                }
                let result = function
                    .ret_node_ref
                    .ok_or_else(|| format!("missing result of '{name}'"))?;
                let iteration = match op {
                    Op::CountedFor { trip_count, .. } => trip_count - 1,
                    _ => 0,
                };
                let child = scopes.call(function, scope, value.index, iteration);
                edge(child, Projection::at(result, fields), bits, 0);
            }
            Op::Param => {
                if let Some((parent, arg)) = scopes.argument(owner, value.index) {
                    edge(parent, Projection::at(arg, fields), bits, 0);
                }
            }
            // BX lowers even a literal width-slice offset as a dynamic slice.
            Op::DynamicBitSlice { arg, start, width }
                if matches!(&graph.get_node(*start).payload, Op::Literal(_)) =>
            {
                let Op::Literal(v) = &graph.get_node(*start).payload else {
                    unreachable!()
                };
                let Type::Bits(limit) = graph.get_node_ty(*arg) else {
                    unreachable!()
                };
                let offset = v
                    .as_bits()
                    .ok()
                    .and_then(ir_bits_to_usize)
                    .unwrap_or(*limit);
                let part = bits.unwrap_or(0..*width);
                let lo = offset.saturating_add(part.start);
                let hi = offset.saturating_add(part.end).min(*limit);
                if lo < hi {
                    edge(scope, Projection::whole(*arg), Some(lo..hi), 0);
                }
            }
            Op::BitSlice { arg, start, width } => {
                let range = bits.unwrap_or(0..*width);
                edge(
                    scope,
                    Projection::whole(*arg),
                    Some(start + range.start..start + range.end),
                    0,
                );
            }
            Op::Nary(ir::NaryOp::Concat, args) if bits.is_some() => {
                let range = bits.unwrap();
                let mut lo = 0;
                for &arg in args.iter().rev() {
                    let Type::Bits(width) = graph.get_node_ty(arg) else {
                        unreachable!()
                    };
                    let hi = lo + width;
                    if range.start < hi && range.end > lo {
                        let part = range.start.saturating_sub(lo)..range.end.min(hi) - lo;
                        edge(scope, Projection::whole(arg), Some(part), 0);
                    }
                    lo = hi;
                }
            }
            _ => {
                // Only transparent wiring preserves the selected bit range.
                let slice = matches!(
                    op,
                    Op::Tuple(_) | Op::TupleIndex { .. } | Op::Unop(ir::Unop::Identity, _)
                );
                for dependency in functions
                    .dependencies(value.index, fields, op)
                    .map_err(|e| e.to_string())?
                {
                    edge(
                        scope,
                        dependency,
                        if slice { bits.clone() } else { None },
                        0,
                    );
                }
            }
        }
    }
    propagate(starts, end, users, &scopes)
}

/// Only the launch can introduce a stage number. Keep one representative
/// register chain so a diagnostic can identify the actual delay elements.
fn propagate(
    starts: Vec<Signal>,
    end: Signal,
    mut users: HashMap<Signal, Vec<(Signal, u64)>>,
    scopes: &Scopes<'_>,
) -> Result<(u64, String), String> {
    let mut stages = HashMap::new();
    let mut chain = Vec::new();
    let mut work: Vec<_> = starts
        .into_iter()
        .map(|signal| (signal, 0u64, None))
        .collect();
    while let Some((signal, stage, cursor)) = work.pop() {
        if let Some(&(prior, _)) = stages.get(&signal) {
            if prior != stage {
                return Err(format!(
                    "paths disagree: {prior} and {stage} cycles (skew or feedback)"
                ));
            }
            continue;
        }
        if let Some(next) = users.remove(&signal) {
            work.extend(next.into_iter().map(|(user, delay)| {
                let path = if delay != 0 {
                    chain.push((cursor, user.clone()));
                    Some(chain.len() - 1)
                } else {
                    cursor
                };
                (user, stage + delay, path)
            }));
        }
        stages.insert(signal, (stage, cursor));
    }
    let &(stage, mut cursor) = stages.get(&end).ok_or("no path from source to output")?;
    let mut registers = Vec::<(String, u64)>::new();
    while let Some(i) = cursor {
        let (prev, reg) = &chain[i];
        cursor = *prev;
        let mut scope = reg.scope;
        let Op::RegisterRead { register } =
            &scopes.nodes[scope].graph().nodes[reg.value.index].payload
        else {
            unreachable!("only registers increase a stage")
        };
        let mut parts = vec![register.as_str()];
        while let Scope::Block(_, Some((parent, instance))) = scopes.nodes[scope] {
            parts.push(instance);
            scope = parent;
        }
        parts.reverse();
        let name = parts.join(".");
        if let Some((last, count)) = registers.last_mut()
            && *last == name
        {
            *count += 1;
        } else {
            registers.push((name, 1));
        }
    }
    let mut route = String::new();
    for (name, count) in registers.into_iter().rev() {
        route.push_str(&format!(" -> {name}(+{count})"));
    }
    Ok((stage, route))
}
