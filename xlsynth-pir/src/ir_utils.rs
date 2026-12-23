// SPDX-License-Identifier: Apache-2.0

//! Helpers for inspecting and editing XLS IR graphs.

use crate::IrValue;
use crate::ir::{self, Binop, Fn, NaryOp, Node, NodeGraph, NodePayload, NodeRef, Package, Type};
use sha2::{Digest, Sha256};
use smallvec::SmallVec;
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// Content address used by the cone and MFFC manifests. Hash the final text
/// because each output format can produce a different graph.
pub fn ir_text_sha256(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

/// Bitwise operations recognized when classifying trivial function bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolGateOp {
    Not,
    And,
    Or,
    Xor,
}

/// Simple return cone shapes used when filtering functions for mining.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrivialFnBody {
    /// The return cone contains only structural nodes and no parameters.
    Constant,
    /// The return cone contains only structural nodes and one distinct
    /// parameter.
    SingleParamStructural { param_name: String },
    /// The return cone contains one `not`, `and`, `or`, or `xor` node and
    /// otherwise structural nodes. Counts distinct parameters in the cone.
    SingleBoolGate { op: BoolGateOp, param_count: usize },
}

/// Returns whether this node kind is structural for function classification.
///
/// Classification depends only on the node kind: even an `array_slice` with
/// a dynamic start is included. `dynamic_bit_slice` and `bit_slice_update`
/// are excluded because they can introduce substantial logic.
pub fn is_structural_payload(payload: &NodePayload) -> bool {
    match payload {
        NodePayload::Nil => true,
        NodePayload::Param => true,
        NodePayload::Literal(_) => true,
        NodePayload::Tuple(_) => true,
        NodePayload::Array(_) => true,
        NodePayload::ArrayConcat(_) => true,
        NodePayload::ArraySlice { .. } => true,
        NodePayload::TupleIndex { .. } => true,
        NodePayload::Unop(op, _) => {
            matches!(op, crate::ir::Unop::Identity | crate::ir::Unop::Reverse)
        }
        NodePayload::SignExt { .. } => true,
        NodePayload::ZeroExt { .. } => true,
        NodePayload::BitSlice { .. } => true,
        NodePayload::Nary(crate::ir::NaryOp::Concat, _) => true,
        // Everything else is potentially semantically interesting (boolean
        // logic, arithmetic, selects, asserts/traces, invokes, etc.).
        _ => false,
    }
}

/// Returns a supported bitwise gate operation, if any.
fn bool_gate_op(payload: &NodePayload) -> Option<BoolGateOp> {
    match payload {
        NodePayload::Unop(crate::ir::Unop::Not, _) => Some(BoolGateOp::Not),
        NodePayload::Nary(op, _nodes) => match op {
            crate::ir::NaryOp::And => Some(BoolGateOp::And),
            crate::ir::NaryOp::Or => Some(BoolGateOp::Or),
            crate::ir::NaryOp::Xor => Some(BoolGateOp::Xor),
            _ => None,
        },
        _ => None,
    }
}

/// Classifies simple shapes in the graph feeding the function's return.
///
/// Cones containing only structural nodes qualify with zero parameters
/// (`Constant`) or one distinct parameter (`SingleParamStructural`). One `not`,
/// `and`, `or`, or `xor` node with otherwise structural nodes qualifies as
/// `SingleBoolGate`, regardless of its parameter count.
///
/// Only return ancestry is inspected; unused nodes are ignored and shared
/// nodes are counted once. This routine does not simplify or evaluate nodes.
pub fn classify_trivial_fn_body(f: &Fn) -> Option<TrivialFnBody> {
    let ret = f.ret_node_ref?;

    let mut stack: Vec<NodeRef> = vec![ret];
    let mut visited: HashSet<NodeRef> = HashSet::new();
    let mut used_param_node_refs: HashSet<NodeRef> = HashSet::new();
    let mut gate_ops: Vec<BoolGateOp> = Vec::new();

    while let Some(nr) = stack.pop() {
        if !visited.insert(nr) {
            continue;
        }
        let node = f.get_node(nr);
        if let Some(op) = bool_gate_op(&node.payload) {
            gate_ops.push(op);
        } else if !is_structural_payload(&node.payload) {
            return None;
        }
        if matches!(node.payload, NodePayload::Param) {
            used_param_node_refs.insert(nr);
        }
        for dep in operands(&node.payload) {
            stack.push(dep);
        }
    }

    // Allow either:
    // - purely structural (gate_ops empty), or
    // - exactly one boolean gate op node in the body.
    if gate_ops.len() > 1 {
        return None;
    }

    if gate_ops.len() == 1 {
        let param_count = used_param_node_refs.len();
        return Some(TrivialFnBody::SingleBoolGate {
            op: gate_ops[0],
            param_count,
        });
    }

    // Purely structural (no boolean gate ops).
    if used_param_node_refs.is_empty() {
        return Some(TrivialFnBody::Constant);
    }
    if used_param_node_refs.len() == 1 {
        let nr = *used_param_node_refs.iter().next().unwrap();
        let param_name = f
            .get_node(nr)
            .name
            .clone()
            .unwrap_or_else(|| "param".to_string());
        return Some(TrivialFnBody::SingleParamStructural { param_name });
    }

    None
}

/// Counts stored node slots, excluding the reserved `Nil` slot.
///
/// Includes parameters, unreachable nodes, and any other `Nil` slots.
pub fn fn_node_count(f: &Fn) -> usize {
    f.nodes.len().saturating_sub(1)
}

/// Returns a deterministically ordered set of function names referenced by
/// `invoke`, `map`, or `counted_for` nodes in `f`, excluding self-references.
///
/// Scans all stored nodes, including unreachable ones, without traversing the
/// referenced functions. Each referenced function name appears once.
pub fn external_function_references(f: &Fn) -> BTreeSet<String> {
    direct_function_references(f)
        .into_iter()
        .filter(|&name| name != f.name)
        .map(str::to_owned)
        .collect()
}

/// Names referenced by call, map, and loop nodes in this function or block.
/// Includes all stored nodes and keeps self-references for cycle validation.
pub fn direct_function_references(graph: &NodeGraph) -> BTreeSet<&str> {
    callees_in_node_order(graph).collect()
}

/// Enumerates call sites in storage order, independent of linker renaming.
pub(crate) fn callees_in_node_order(graph: &NodeGraph) -> impl DoubleEndedIterator<Item = &str> {
    graph
        .nodes
        .iter()
        .filter_map(|node| node.payload.callee_name())
}

/// Returns true when `f` references another function via `invoke`, `map`, or
/// `counted_for`.
pub fn has_external_function_references(f: &Fn) -> bool {
    !external_function_references(f).is_empty()
}

/// Returns a deterministically ordered histogram of stored operation nodes.
///
/// Excludes all `nil` and `param` nodes but includes unreachable operations.
/// Each node is counted once regardless of its number of uses.
pub fn op_histogram(f: &Fn) -> BTreeMap<String, usize> {
    op_histogram_impl(f, false)
}

/// Returns a deterministic histogram mapping operation signatures to count.
///
/// Signatures include the operator, operand types, result type, and supported
/// operation attributes, for example:
/// `bit_slice(bits[8], start=2, width=4) -> bits[4]`.
///
/// Like [`op_histogram`], counts all stored operation nodes except `nil` and
/// `param`.
pub fn op_histogram_with_types(f: &Fn) -> BTreeMap<String, usize> {
    op_histogram_impl(f, true)
}

/// Counts stored operations, optionally distinguishing their signatures.
fn op_histogram_impl(f: &Fn, include_types: bool) -> BTreeMap<String, usize> {
    let mut hist = BTreeMap::new();
    for node in f.nodes.iter() {
        match &node.payload {
            NodePayload::Nil | NodePayload::Param => continue,
            _ => {
                let key = if include_types {
                    node.to_signature_string(f)
                } else {
                    node.payload.get_operator().to_string()
                };
                *hist.entry(key).or_insert(0) += 1;
            }
        }
    }
    hist
}

/// Returns immediate operand references in payload order, retaining duplicates.
///
/// Static attributes, such as slice bounds, are not operand references.
pub fn operands(payload: &NodePayload) -> Vec<NodeRef> {
    use NodePayload::*;

    match payload {
        Nil => vec![],
        Param => vec![],
        InputPort { .. }
        | ExtInoutPort { .. }
        | ExtInoutRead { .. }
        | ExtInstantiationInout { .. } => vec![],
        ExtInoutDrive {
            drive,
            output_enable,
            ..
        } => vec![*drive, *output_enable],
        OutputPort { arg, .. } => vec![*arg],
        Tuple(elems) => elems.clone(),
        Array(elems) => elems.clone(),
        ArrayConcat(elems) => elems.clone(),
        ArraySlice {
            array,
            start,
            width: _,
        } => vec![*array, *start],
        TupleIndex { tuple, index: _ } => vec![*tuple],
        Binop(_, a, b) => vec![*a, *b],
        Unop(_, a) => vec![*a],
        Literal(_) => vec![],
        SignExt {
            arg,
            new_bit_count: _,
        } => vec![*arg],
        ZeroExt {
            arg,
            new_bit_count: _,
        } => vec![*arg],
        ArrayUpdate {
            array,
            value,
            indices,
            assumed_in_bounds: _,
        } => {
            let mut deps = vec![*array, *value];
            deps.extend(indices.iter().cloned());
            deps
        }
        ArrayIndex {
            array,
            indices,
            assumed_in_bounds: _,
        } => {
            let mut deps = vec![*array];
            deps.extend(indices.iter().cloned());
            deps
        }
        DynamicBitSlice {
            arg,
            start,
            width: _,
        } => vec![*arg, *start],
        BitSlice {
            arg,
            start: _,
            width: _,
        } => vec![*arg],
        BitSliceUpdate {
            arg,
            start,
            update_value,
        } => vec![*arg, *start, *update_value],
        ExtCarryOut { lhs, rhs, c_in } => vec![*lhs, *rhs, *c_in],
        ExtPrioEncode { arg, lsb_prio: _ } => vec![*arg],
        ExtClz { arg, .. } => vec![*arg],
        ExtNormalizeLeft { arg, .. } => vec![*arg],
        ExtMaskLow { count } => vec![*count],
        ExtNaryAdd { terms, arch: _ } => terms.iter().map(|term| term.operand).collect(),
        Assert {
            token,
            activate,
            message: _,
            label: _,
        } => vec![*token, *activate],
        InstantiationInput { arg, .. } => vec![*arg],
        InstantiationOutput { .. } => vec![],
        RegisterRead { .. } => vec![],
        RegisterWrite {
            arg,
            load_enable,
            reset,
            ..
        } => {
            let mut deps = vec![*arg];
            if let Some(le) = load_enable {
                deps.push(*le);
            }
            if let Some(rst) = reset {
                deps.push(*rst);
            }
            deps
        }
        Trace {
            token,
            activated,
            format: _,
            verbosity: _,
            operands,
        } => {
            let mut deps = vec![*token, *activated];
            deps.extend(operands.iter().cloned());
            deps
        }
        AfterAll(elems) => elems.clone(),
        Nary(_, elems) => elems.clone(),
        Map { array, .. } => vec![*array],
        Invoke {
            to_apply: _,
            operands,
        } => operands.clone(),
        PrioritySel {
            selector,
            cases,
            default,
        } => {
            let mut deps = vec![*selector];
            deps.extend(cases.iter().cloned());
            if let Some(d) = default {
                deps.push(*d);
            }
            deps
        }
        OneHotSel { selector, cases } => {
            let mut deps = vec![*selector];
            deps.extend(cases.iter().cloned());
            deps
        }
        OneHot { arg, lsb_prio: _ } => vec![*arg],
        Sel {
            selector,
            cases,
            default,
        } => {
            let mut deps = vec![*selector];
            deps.extend(cases.iter().cloned());
            if let Some(d) = default {
                deps.push(*d);
            }
            deps
        }
        Cover {
            predicate,
            label: _,
        } => vec![*predicate],
        Decode { arg, .. } | Encode { arg, .. } => vec![*arg],
        CountedFor {
            init,
            invariant_args,
            ..
        } => {
            let mut deps = vec![*init];
            deps.extend(invariant_args.iter().cloned());
            deps
        }
    }
}

/// Returns whether a function node must be retained even when it does not feed
/// the returned value.
///
/// Calls and loops are conservatively considered observable because deciding
/// whether their referenced body emits events requires package-level analysis.
/// Block state and instantiation nodes are intentionally excluded:
/// reachability of those nodes is determined by block-to-function conversion.
pub fn is_observable_effect_root(payload: &NodePayload) -> bool {
    payload.is_side_effecting() || payload.callee_name().is_some()
}

/// Orders every stored node after its operands using iterative DFS.
fn topo_from_nodes(nodes: &[Node]) -> Vec<NodeRef> {
    // Non-recursive DFS that preserves prior postorder semantics.
    let n = nodes.len();
    let mut visited: Vec<bool> = vec![false; n];
    let mut in_stack: Vec<bool> = vec![false; n];
    let mut order: Vec<NodeRef> = Vec::with_capacity(n);

    // Precompute dependency indices per node to avoid repeated operand walks
    let mut deps: Vec<Vec<usize>> = Vec::with_capacity(n);
    for node in nodes.iter() {
        deps.push(
            operands(&node.payload)
                .into_iter()
                .map(|r| r.index)
                .collect(),
        );
    }

    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = Vec::new(); // (node_idx, next_child_pos)
        stack.push((start, 0));
        in_stack[start] = true;

        while let Some((node_idx, child_pos)) = stack.pop() {
            if visited[node_idx] {
                in_stack[node_idx] = false;
                continue;
            }
            if child_pos < deps[node_idx].len() {
                let next_child = deps[node_idx][child_pos];
                stack.push((node_idx, child_pos + 1));
                if !visited[next_child] {
                    assert!(
                        !in_stack[next_child],
                        "Cycle detected in IR graph; topological order impossible"
                    );
                    stack.push((next_child, 0));
                    in_stack[next_child] = true;
                }
                continue;
            }
            visited[node_idx] = true;
            in_stack[node_idx] = false;
            order.push(NodeRef { index: node_idx });
        }
    }
    assert!(
        order.len() == n,
        "Topological sort did not include all nodes"
    );
    order
}

/// Returns every stored node once, with operands before their users.
///
/// Includes `Nil` and unreachable nodes. Panics if the graph contains a cycle
/// or an invalid operand reference.
pub fn get_topological(f: &NodeGraph) -> Vec<NodeRef> {
    topo_from_nodes(&f.nodes)
}

/// A strongly connected group of IR nodes. Members have no dependency order
/// within the group.
#[derive(Debug, PartialEq, Eq)]
pub struct Scc {
    /// The IR nodes in this component.
    pub nodes: Vec<NodeRef>,
    /// True for a multi-node cycle or a single node that depends on itself.
    pub cyclic: bool,
}

/// A graph dependency refers to a node outside the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidDependency {
    pub node: NodeRef,
    pub dependency: NodeRef,
}

impl std::fmt::Display for InvalidDependency {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "node {} references missing node {}",
            self.node.index, self.dependency.index
        )
    }
}

impl std::error::Error for InvalidDependency {}

/// Finds strongly connected components using IR operands and caller-supplied
/// dependencies. Components are returned in dependency order, including Nil
/// and unreachable nodes. The callback is called once for each stored node.
/// Cycles are valid; only an invalid dependency is an error.
pub fn get_sccs<I>(
    graph: &NodeGraph,
    mut extra_dependencies: impl FnMut(NodeRef) -> I,
) -> Result<Vec<Scc>, InvalidDependency>
where
    I: IntoIterator<Item = NodeRef>,
{
    let n = graph.nodes.len();
    let mut dependencies = vec![Vec::new(); n];
    for (index, node) in graph.nodes.iter().enumerate() {
        let node_ref = NodeRef { index };
        for dependency in operands(&node.payload)
            .into_iter()
            .chain(extra_dependencies(node_ref))
        {
            if dependency.index >= n {
                return Err(InvalidDependency {
                    node: node_ref,
                    dependency,
                });
            }
            dependencies[index].push(dependency.index);
        }
    }
    Ok(sccs_from_dependencies(&dependencies))
}

/// Kosaraju's algorithm on validated edges, including implicit block wiring.
pub(crate) fn sccs_from_dependencies(dependencies: &[Vec<usize>]) -> Vec<Scc> {
    let n = dependencies.len();
    let mut users = vec![Vec::new(); n];
    for (index, inputs) in dependencies.iter().enumerate() {
        for &input in inputs {
            users[input].push(index);
        }
    }

    // Compute DFS finishing order without using the Rust call stack.
    let mut visited = vec![false; n];
    let mut finished = Vec::with_capacity(n);
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![(start, 0)];
        while let Some((node, next)) = stack.last_mut() {
            if let Some(&dependency) = dependencies[*node].get(*next) {
                *next += 1;
                if !visited[dependency] {
                    visited[dependency] = true;
                    stack.push((dependency, 0));
                }
            } else {
                finished.push(*node);
                stack.pop();
            }
        }
    }

    // Reverse edges make each remaining DFS visit exactly one component.
    visited.fill(false);
    let mut components = Vec::new();
    for start in finished.into_iter().rev() {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        let mut stack = vec![start];
        let mut nodes = Vec::new();
        while let Some(node) = stack.pop() {
            nodes.push(NodeRef { index: node });
            for &user in &users[node] {
                if !visited[user] {
                    visited[user] = true;
                    stack.push(user);
                }
            }
        }
        let cyclic = nodes.len() > 1 || dependencies[start].contains(&start);
        components.push(Scc { nodes, cyclic });
    }

    // The reverse-graph walk discovers users before dependencies.
    components.reverse();
    components
}

/// Applies [`get_topological`]'s ordering to a standalone node list.
pub fn get_topological_nodes(nodes: &[Node]) -> Vec<NodeRef> {
    topo_from_nodes(nodes)
}

/// Allocate a fresh PIR text ID only when inserting a node. Keeping the last
/// assigned ID lets the final representable ID be used without overflow.
///
/// # Panics
///
/// Panics if no higher ID is representable.
pub fn allocate_node_id(last_id: &mut usize) -> usize {
    *last_id = last_id.checked_add(1).expect("IR node ID overflow");
    *last_id
}

/// Largest text ID in a graph, or zero for an empty graph.
pub fn max_node_text_id(nodes: &[Node]) -> usize {
    nodes.iter().map(|n| n.text_id).max().unwrap_or(0)
}

/// Returns one plus the package's largest text ID, or 1 if empty.
pub fn next_text_id(pkg: &Package) -> usize {
    let mut last_id = pkg
        .members
        .iter()
        .map(|member| max_node_text_id(&member.graph().nodes))
        .max()
        .unwrap_or(0);
    allocate_node_id(&mut last_id)
}

/// Looks up a parameter node by its position, starting at zero.
pub fn param_node_ref_by_index(f: &Fn, param_index: usize) -> Option<NodeRef> {
    f.params.get(param_index).copied()
}

/// Returns the `NodeRef` corresponding to the parameter named `param_name` in
/// `f`, if any.
pub fn param_node_ref_by_name(f: &Fn, param_name: &str) -> Option<NodeRef> {
    let (index, _) = f
        .param_nodes()
        .enumerate()
        .find(|(_, param)| param.param_name() == param_name)?;
    param_node_ref_by_index(f, index)
}

/// Looks up a parameter type by its position, starting at zero.
pub fn param_type_by_index(f: &Fn, param_index: usize) -> Option<Type> {
    f.params
        .get(param_index)
        .map(|param| f.get_node_ty(*param).clone())
}

/// Returns the `Type` of the parameter named `param_name` in `f`, if any.
pub fn param_type_by_name(f: &Fn, param_name: &str) -> Option<Type> {
    f.param_nodes()
        .find(|param| param.param_name() == param_name)
        .map(|param| param.ty.clone())
}

/// A failed schedule can be retried with finer dependencies only for a cycle.
#[derive(Debug, PartialEq, Eq)]
pub enum ScheduleError {
    /// The chosen operand dependencies contain a cycle. More precise wiring
    /// may still admit a schedule.
    Cycle(String),
    /// An invalid graph, unsupported hierarchy, or other preparation failure.
    Other(String),
}

impl ScheduleError {
    /// Whether the scheduler encountered a cycle in the operand graph.
    pub fn is_cycle(&self) -> bool {
        matches!(self, Self::Cycle(_))
    }

    /// Preserve the failure kind when adding context at a scheduling boundary.
    pub(crate) fn with_context(self, context: impl std::fmt::Display) -> Self {
        match self {
            Self::Cycle(message) => Self::Cycle(format!("{context}: {message}")),
            Self::Other(message) => Self::Other(format!("{context}: {message}")),
        }
    }
}

impl std::fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cycle(message) | Self::Other(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for ScheduleError {}

impl From<String> for ScheduleError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl From<&str> for ScheduleError {
    fn from(message: &str) -> Self {
        Self::Other(message.to_owned())
    }
}

/// Checks operand references for cycles and out-of-range node indices.
pub fn verify_no_cycle(f: &NodeGraph) -> Result<(), String> {
    check_operand_dependencies(f).map_err(|e| e.to_string())
}

/// Distinguish DFS back edges from invalid operand references.
fn check_operand_dependencies(f: &NodeGraph) -> Result<(), ScheduleError> {
    let n = f.nodes.len();
    if n == 0 {
        return Ok(());
    }

    let mut state: Vec<u8> = vec![0; n]; // 0=unvisited,1=visiting,2=done
    let mut parent: Vec<Option<usize>> = vec![None; n];
    // Build each operand list once, including for high-fan-in nodes.
    let dependencies: Vec<Vec<NodeRef>> =
        f.nodes.iter().map(|node| operands(&node.payload)).collect();

    for start in 0..n {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;

        while let Some((node_idx, next_child)) = stack.pop() {
            let deps = &dependencies[node_idx];
            if next_child < deps.len() {
                let child = deps[next_child].index;
                if child >= n {
                    return Err(format!("node {node_idx} references missing node {child}").into());
                }
                stack.push((node_idx, next_child + 1));
                if state[child] == 0 {
                    state[child] = 1;
                    parent[child] = Some(node_idx);
                    stack.push((child, 0));
                } else if state[child] == 1 {
                    let mut cycle: Vec<NodeRef> = Vec::new();
                    cycle.push(NodeRef { index: child });
                    let mut cur = node_idx;
                    while cur != child {
                        cycle.push(NodeRef { index: cur });
                        cur = parent[cur].unwrap_or(child);
                    }
                    cycle.push(NodeRef { index: child });
                    cycle.reverse();
                    let cycle_desc = cycle
                        .iter()
                        .map(|nr| ir::node_textual_id(f, *nr))
                        .collect::<Vec<String>>()
                        .join(" -> ");
                    return Err(ScheduleError::Cycle(format!(
                        "cycle detected: {cycle_desc}"
                    )));
                }
                continue;
            }
            state[node_idx] = 2;
        }
    }
    Ok(())
}

/// Returns the `NodeRef` corresponding to the node named `name` in `f`, if any.
pub fn find_node_by_name(f: &NodeGraph, name: &str) -> Option<NodeRef> {
    f.nodes.iter().enumerate().find_map(|(idx, node)| {
        if node.name.as_deref() == Some(name) {
            Some(NodeRef { index: idx })
        } else {
            None
        }
    })
}

/// Compacts and reorders the nodes of a function in place.
///
/// Keeps the reserved `Nil` sentinel at index zero and places parameters next,
/// in signature order (their original storage positions may differ), while:
/// - Removing any other nodes whose payload is `Nil`.
/// - Reordering non-parameter body nodes into a topological order (dependencies
///   before users).
/// - Remapping all operands, signature parameter references, and the return
///   reference to the new indices.
///
/// All non-`Nil` nodes are retained, including unused ones.
///
/// Invalid references and cycles return `Err` without modifying the function.
pub fn compact_and_toposort_in_place(f: &mut Fn) -> Result<(), String> {
    compact_and_toposort_with_mapping_in_place(f).map(|_| ())
}

/// Prepared graph storage and the mapping for owner-held references.
struct GraphCompaction {
    nodes: Vec<Node>,
    mapping: Vec<Option<NodeRef>>,
}

/// Prepares compacted nodes without mutation; parameter order is validated by
/// the function wrapper, and is empty for an interface-independent graph.
fn prepare_graph_compaction(
    graph: &NodeGraph,
    parameter_order: &[NodeRef],
) -> Result<GraphCompaction, ScheduleError> {
    if graph
        .nodes
        .first()
        .is_some_and(|node| !matches!(node.payload, NodePayload::Nil))
    {
        return Err("graph node zero must be the reserved Nil sentinel".into());
    }
    // Validate bounds and cycles before the infallible topological traversal.
    check_operand_dependencies(graph)?;
    let mut order = Vec::with_capacity(graph.nodes.len());
    let mut mapping = vec![None; graph.nodes.len()];
    if !graph.nodes.is_empty() {
        order.push(NodeRef { index: 0 });
        mapping[0] = Some(NodeRef { index: 0 });
    }
    // Function parameters are leaves and stay first in signature order.
    for &parameter in parameter_order {
        mapping[parameter.index] = Some(NodeRef { index: order.len() });
        order.push(parameter);
    }
    for node_ref in get_topological(graph) {
        if mapping[node_ref.index].is_none()
            && !matches!(graph.get_node(node_ref).payload, NodePayload::Nil)
        {
            mapping[node_ref.index] = Some(NodeRef { index: order.len() });
            order.push(node_ref);
        }
    }

    let mut nodes = Vec::with_capacity(order.len());
    for node_ref in order {
        let node = graph.get_node(node_ref);
        for operand in operands(&node.payload) {
            if mapping[operand.index].is_none() {
                return Err(format!(
                    "node {} refers to removed node {}",
                    node_ref.index, operand.index
                )
                .into());
            }
        }
        nodes.push(Node {
            text_id: node.text_id,
            name: node.name.clone(),
            ty: node.ty.clone(),
            payload: remap_payload_with(&node.payload, |(_, operand)| {
                mapping[operand.index].expect("operand mapping was checked")
            }),
            pos: node.pos.clone(),
        });
    }
    Ok(GraphCompaction { nodes, mapping })
}

/// Compacts an interface-independent graph, returning a mapping for its owner's
/// external references (such as ordered block ports and reset).
///
/// Missing/deleted operands, cycles, and a non-Nil sentinel return an error
/// without modifying the graph. An empty graph is left empty.
pub fn compact_graph_and_toposort_with_mapping_in_place(
    graph: &mut NodeGraph,
) -> Result<Vec<Option<NodeRef>>, String> {
    schedule_graph(graph).map_err(|e| e.to_string())
}

/// Compact a graph while keeping scheduling cycles distinguishable.
pub(crate) fn schedule_graph(graph: &mut NodeGraph) -> Result<Vec<Option<NodeRef>>, ScheduleError> {
    let compacted = prepare_graph_compaction(graph, &[])?;
    graph.nodes = compacted.nodes;
    Ok(compacted.mapping)
}

/// Compacts away non-reserved `Nil` nodes, topologically reorders the body,
/// and returns the old-to-new node mapping for callers that need to remap
/// references after compaction.
///
/// `mapping[old.index]` is `Some(new)` for a retained node and `None` for a
/// removed `Nil` slot. Names, text IDs, and node sharing are preserved.
///
/// Parameters remain first in signature order. Invalid signature, operand, or
/// return references and cycles return an error without modifying the function.
pub fn compact_and_toposort_with_mapping_in_place(
    f: &mut Fn,
) -> Result<Vec<Option<NodeRef>>, String> {
    schedule_function(f).map_err(|e| e.to_string())
}

/// Schedule an interpreter body with its parameters first in signature order.
pub(crate) fn schedule_function(f: &mut Fn) -> Result<Vec<Option<NodeRef>>, ScheduleError> {
    f.check_pir_layout_invariants()?;
    if let Some(return_ref) = f.ret_node_ref {
        if f.nodes
            .get(return_ref.index)
            .is_none_or(|node| matches!(node.payload, NodePayload::Nil))
        {
            return Err(format!(
                "function '{}' return node {} is missing or deleted",
                f.name, return_ref.index
            )
            .into());
        }
    }
    let compacted = prepare_graph_compaction(&f.graph, &f.params)?;
    // The signature and return were validated above, and all non-Nil nodes
    // are retained, so interface remapping cannot fail after graph preparation.
    let return_ref = f
        .ret_node_ref
        .map(|node| compacted.mapping[node.index].expect("return node is retained"));
    for parameter in &mut f.params {
        *parameter = compacted.mapping[parameter.index].expect("parameter node is retained");
    }
    f.ret_node_ref = return_ref;
    f.nodes = compacted.nodes;
    Ok(compacted.mapping)
}

/// A compact list of nodes that directly consume one IR value.
pub type UserList = SmallVec<[NodeRef; 2]>;

/// Maps each IR node to its distinct direct consumers for sharing analyses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Users {
    users: Vec<UserList>,
}

impl Users {
    /// Returns the user list for `nr`, or `None` when `nr` is out of bounds.
    pub fn get(&self, nr: &NodeRef) -> Option<&[NodeRef]> {
        self.users.get(nr.index).map(|v| v.as_slice())
    }

    /// Returns the number of node entries in this users map.
    pub fn len(&self) -> usize {
        self.users.len()
    }

    /// Returns true when there are no node entries.
    pub fn is_empty(&self) -> bool {
        self.users.is_empty()
    }

    /// Iterates over all node refs and their direct users in node-index order.
    pub fn iter(&self) -> impl Iterator<Item = (NodeRef, &[NodeRef])> {
        self.users
            .iter()
            .enumerate()
            .map(|(index, users)| (NodeRef { index }, users.as_slice()))
    }
}

/// Computes the immediate users of each node in the function.
///
/// Returns dense indexed user lists for each `NodeRef`.
///
/// Each list is sorted and deduplicated, so a node that references the same
/// operand multiple times is still recorded as one direct user of that operand.
/// Nodes with no users map to an empty list.
///
/// Only direct operand edges count; the function's return reference adds no
/// extra user.
pub fn compute_users(f: &NodeGraph) -> Users {
    let n = f.nodes.len();
    let mut users: Vec<UserList> = (0..n).map(|_| UserList::new()).collect();

    // For each node, add it as a user of each of its operands.
    for (i, node) in f.nodes.iter().enumerate() {
        let this_ref = NodeRef { index: i };
        for dep in operands(&node.payload) {
            users
                .get_mut(dep.index)
                .expect("operand NodeRef must exist in users map")
                .push(this_ref);
        }
    }

    for user_list in &mut users {
        user_list.sort_by_key(|nr| nr.index);
        user_list.dedup();
    }

    Users { users }
}

/// Returns the next function-local text ID. Panics on ID overflow.
pub fn next_node_text_id(nodes: &[Node]) -> usize {
    let mut last_id = max_node_text_id(nodes);
    allocate_node_id(&mut last_id)
}

/// Appends an unnamed IR node with a fresh function-local text ID.
///
/// The node has no source location. Existing node references remain valid;
/// callers update the function's parameter list or return value when needed.
pub fn push_node(f: &mut ir::Fn, ty: Type, payload: NodePayload) -> NodeRef {
    let text_id = next_node_text_id(&f.nodes);
    let index = f.nodes.len();
    f.nodes.push(ir::Node {
        text_id,
        name: None,
        ty,
        payload,
        pos: None,
    });
    NodeRef { index }
}

/// Reuses or appends an unsigned literal of the requested width and value.
///
/// For example, `bit_count = 5` and `value = 0` request `u5:0`.
fn get_or_insert_ubits_literal(f: &mut ir::Fn, bit_count: usize, value: u64) -> NodeRef {
    for (index, node) in f.nodes.iter().enumerate() {
        if let NodePayload::Literal(literal) = &node.payload {
            if node.ty.bit_count() == bit_count && literal.bits_equals_u64_value(value) {
                return NodeRef { index };
            }
        }
    }
    let literal = IrValue::make_ubits(bit_count, value).expect("ubits literal");
    push_node(f, Type::Bits(bit_count), NodePayload::Literal(literal))
}

/// Builds a logical constant shift using slices, zero padding, and
/// concatenation.
///
/// For `arg: u8` and `shift = 3`, the equivalent DSLX expressions are:
///
/// ```text
/// arg[0:5] ++ u3:0 // Shll: arg << u32:3
/// u3:0 ++ arg[3:8] // Shrl: arg >> u32:3
/// ```
///
/// `op` must be `Shll` or `Shrl`, and `arg` must be a bits value. The result
/// retains its width; shifts at least that wide produce zero. A zero shift
/// returns `arg` directly.
pub fn make_constant_shift_expr(f: &mut ir::Fn, op: Binop, arg: NodeRef, shift: usize) -> NodeRef {
    let arg_width = f.get_node(arg).ty.bit_count();
    if shift == 0 {
        return arg;
    }
    if arg_width == 0 || shift >= arg_width {
        return get_or_insert_ubits_literal(f, arg_width, 0);
    }

    let shifted_width = arg_width - shift;
    let shifted_slice = push_node(
        f,
        Type::Bits(shifted_width),
        NodePayload::BitSlice {
            arg,
            start: if op == Binop::Shrl { shift } else { 0 },
            width: shifted_width,
        },
    );
    let zero_padding = get_or_insert_ubits_literal(f, shift, 0);
    let operands = match op {
        Binop::Shrl => vec![zero_padding, shifted_slice],
        Binop::Shll => vec![shifted_slice, zero_padding],
        _ => unreachable!("constant-shift projection requires a logical shift"),
    };
    push_node(
        f,
        Type::Bits(arg_width),
        NodePayload::Nary(NaryOp::Concat, operands),
    )
}

/// Builds a slice of a logical right shift using only source bits and zeros.
///
/// `arg` must be a bits value. The result has `width` bits, starting at bit
/// `start` of `arg >> shift`, with bits beyond `arg` filled with zeros. This
/// avoids constructing the full shifted value when only a slice is needed.
///
/// For `arg: u8`, `shift = 3`, `start = 2`, and `width = 4`:
///
/// ```text
/// u1:0 ++ arg[5:8] // (arg >> u32:3)[2:6]
/// ```
pub fn make_constant_shrl_bit_slice_expr(
    f: &mut ir::Fn,
    arg: NodeRef,
    shift: usize,
    start: usize,
    width: usize,
) -> NodeRef {
    let arg_width = f.get_node(arg).ty.bit_count();
    if width == 0 {
        return get_or_insert_ubits_literal(f, 0, 0);
    }
    let Some(source_start) = start.checked_add(shift) else {
        return get_or_insert_ubits_literal(f, width, 0);
    };
    if source_start >= arg_width {
        return get_or_insert_ubits_literal(f, width, 0);
    }

    let valid_width = std::cmp::min(width, arg_width - source_start);
    if valid_width == 0 {
        return get_or_insert_ubits_literal(f, width, 0);
    }
    if valid_width == width {
        if source_start == 0 && width == arg_width {
            return arg;
        }
        return push_node(
            f,
            Type::Bits(width),
            NodePayload::BitSlice {
                arg,
                start: source_start,
                width,
            },
        );
    }

    let payload_bits = push_node(
        f,
        Type::Bits(valid_width),
        NodePayload::BitSlice {
            arg,
            start: source_start,
            width: valid_width,
        },
    );
    let zero_prefix = get_or_insert_ubits_literal(f, width - valid_width, 0);
    push_node(
        f,
        Type::Bits(width),
        NodePayload::Nary(NaryOp::Concat, vec![zero_prefix, payload_bits]),
    )
}

/// Replaces the payload (and optionally the type) of `target` in `f`.
///
/// The node index and references from its users are unchanged. To redirect
/// users to another node, use [`replace_node_with_ref`].
pub fn replace_node_payload(
    f: &mut NodeGraph,
    target: NodeRef,
    new_payload: NodePayload,
    new_type: Option<Type>,
) -> Result<(), String> {
    if target.index >= f.nodes.len() {
        return Err(format!(
            "replace_node_payload: target index {} out of bounds (len={})",
            target.index,
            f.nodes.len()
        ));
    }
    for dep in operands(&new_payload) {
        if dep.index >= f.nodes.len() {
            return Err(format!(
                "replace_node_payload: operand index {} out of bounds (len={})",
                dep.index,
                f.nodes.len()
            ));
        }
    }
    new_payload
        .validate(f)
        .map_err(|e| format!("replace_node_payload: {e}"))?;
    f.nodes[target.index].payload = new_payload;
    if let Some(ty) = new_type {
        f.nodes[target.index].ty = ty;
    }
    Ok(())
}

/// Redirects all users of `target` (including `ret_node_ref`, if any) to
/// `replacement`.
///
/// The nodes must have the same type. Unless the references are identical,
/// the replaced node is marked [`NodePayload::Nil`] for later removal by
/// [`compact_and_toposort_in_place`]. Other interface references, such as
/// `params`, remain the caller's responsibility.
pub fn replace_node_with_ref(
    f: &mut Fn,
    target: NodeRef,
    replacement: NodeRef,
) -> Result<(), String> {
    replace_graph_node_with_ref(&mut f.graph, target, replacement)?;
    if f.ret_node_ref == Some(target) {
        f.ret_node_ref = Some(replacement);
    }
    Ok(())
}

/// Redirects graph operands and marks `target` as [`NodePayload::Nil`].
///
/// Performs the operand redirection of [`replace_node_with_ref`] while leaving
/// interface references, such as function returns or block ports, to the owner.
/// Node indices remain unchanged; identical references have no effect.
pub fn replace_graph_node_with_ref(
    f: &mut NodeGraph,
    target: NodeRef,
    replacement: NodeRef,
) -> Result<(), String> {
    if target.index >= f.nodes.len() {
        return Err(format!(
            "replace_node_with_ref: target index {} out of bounds (len={})",
            target.index,
            f.nodes.len()
        ));
    }
    if replacement.index >= f.nodes.len() {
        return Err(format!(
            "replace_node_with_ref: replacement index {} out of bounds (len={})",
            replacement.index,
            f.nodes.len()
        ));
    }
    if target == replacement {
        return Ok(());
    }
    let target_ty = f.get_node_ty(target);
    let replacement_ty = f.get_node_ty(replacement);
    if target_ty != replacement_ty {
        return Err(format!(
            "replace_node_with_ref: type mismatch (target {} vs replacement {})",
            target_ty, replacement_ty
        ));
    }

    for (idx, node) in f.nodes.iter_mut().enumerate() {
        if idx == target.index {
            continue;
        }
        node.payload =
            remap_payload_with(
                &node.payload,
                |(_, nr)| {
                    if nr == target { replacement } else { nr }
                },
            );
    }
    f.nodes[target.index].payload = NodePayload::Nil;
    Ok(())
}

/// Replaces one operand occurrence of `target`, indexed as in [`operands`].
///
/// Other occurrences of the original operand are unchanged. All consumers
/// of `target` still reference the same node, with its updated payload.
///
/// The replacement must have the original operand's type. Callers should run
/// compaction/toposorting after batching edits.
pub fn replace_operand_with_ref(
    f: &mut NodeGraph,
    target: NodeRef,
    operand_slot: usize,
    replacement: NodeRef,
) -> Result<(), String> {
    if target.index >= f.nodes.len() {
        return Err(format!(
            "replace_operand_with_ref: target index {} out of bounds (len={})",
            target.index,
            f.nodes.len()
        ));
    }
    if replacement.index >= f.nodes.len() {
        return Err(format!(
            "replace_operand_with_ref: replacement index {} out of bounds (len={})",
            replacement.index,
            f.nodes.len()
        ));
    }

    let target_payload = f.get_node(target).payload.clone();
    let operand_refs = operands(&target_payload);
    let Some(old_operand) = operand_refs.get(operand_slot).copied() else {
        return Err(format!(
            "replace_operand_with_ref: operand slot {} out of bounds (operand count={})",
            operand_slot,
            operand_refs.len()
        ));
    };

    let old_operand_ty = f.get_node_ty(old_operand);
    let replacement_ty = f.get_node_ty(replacement);
    if old_operand_ty != replacement_ty {
        return Err(format!(
            "replace_operand_with_ref: type mismatch (target operand {} vs replacement {})",
            old_operand_ty, replacement_ty
        ));
    }

    let new_payload = remap_payload_with(&target_payload, |(slot, nr)| {
        if slot == operand_slot {
            replacement
        } else {
            nr
        }
    });
    new_payload
        .validate(f)
        .map_err(|e| format!("replace_operand_with_ref: {e}"))?;
    f.nodes[target.index].payload = new_payload;
    Ok(())
}

/// Returns a payload with each immediate operand slot mapped independently.
///
/// The callback receives `(slot, old_ref)` for each operand occurrence.
/// Slot numbers match [`operands`]; callback invocation order is unspecified.
/// Operation attributes are preserved, and the input payload is unchanged.
/// Only immediate references are mapped, without traversing their subgraphs
/// or validating the replacement references.
pub fn remap_payload_with<FMap>(payload: &NodePayload, mut map: FMap) -> NodePayload
where
    // Map function takes the operand slot and the existing operand and returns the new operand.
    FMap: FnMut((usize, NodeRef)) -> NodeRef,
{
    match payload {
        NodePayload::Nil => NodePayload::Nil,
        NodePayload::Param => NodePayload::Param,
        NodePayload::InputPort { name, sv_type } => NodePayload::InputPort {
            name: name.clone(),
            sv_type: sv_type.clone(),
        },
        NodePayload::ExtInoutDrive {
            net,
            drive,
            output_enable,
        } => NodePayload::ExtInoutDrive {
            net: net.clone(),
            drive: map((0, *drive)),
            output_enable: map((1, *output_enable)),
        },
        NodePayload::ExtInoutPort { .. }
        | NodePayload::ExtInoutRead { .. }
        | NodePayload::ExtInstantiationInout { .. } => payload.clone(),
        NodePayload::OutputPort { name, arg, sv_type } => NodePayload::OutputPort {
            name: name.clone(),
            arg: map((0, *arg)),
            sv_type: sv_type.clone(),
        },
        NodePayload::Tuple(elems) => NodePayload::Tuple(
            elems
                .iter()
                .enumerate()
                .map(|(i, r)| map((i, *r)))
                .collect(),
        ),
        NodePayload::Array(elems) => NodePayload::Array(
            elems
                .iter()
                .enumerate()
                .map(|(i, r)| map((i, *r)))
                .collect(),
        ),
        NodePayload::ArrayConcat(elems) => NodePayload::ArrayConcat(
            elems
                .iter()
                .enumerate()
                .map(|(i, r)| map((i, *r)))
                .collect(),
        ),
        NodePayload::TupleIndex { tuple, index } => NodePayload::TupleIndex {
            tuple: map((0, *tuple)),
            index: *index,
        },
        NodePayload::Binop(op, a, b) => NodePayload::Binop(*op, map((0, *a)), map((1, *b))),
        NodePayload::Unop(op, a) => NodePayload::Unop(*op, map((0, *a))),
        NodePayload::Literal(v) => NodePayload::Literal(v.clone()),
        NodePayload::SignExt { arg, new_bit_count } => NodePayload::SignExt {
            arg: map((0, *arg)),
            new_bit_count: *new_bit_count,
        },
        NodePayload::ZeroExt { arg, new_bit_count } => NodePayload::ZeroExt {
            arg: map((0, *arg)),
            new_bit_count: *new_bit_count,
        },
        NodePayload::ArrayUpdate {
            array,
            value,
            indices,
            assumed_in_bounds,
        } => NodePayload::ArrayUpdate {
            array: map((0, *array)),
            value: map((1, *value)),
            indices: indices
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 2, *r)))
                .collect(),
            assumed_in_bounds: *assumed_in_bounds,
        },
        NodePayload::ArrayIndex {
            array,
            indices,
            assumed_in_bounds,
        } => NodePayload::ArrayIndex {
            array: map((0, *array)),
            indices: indices
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 1, *r)))
                .collect(),
            assumed_in_bounds: *assumed_in_bounds,
        },
        NodePayload::ArraySlice {
            array,
            start,
            width,
        } => NodePayload::ArraySlice {
            array: map((0, *array)),
            start: map((1, *start)),
            width: *width,
        },
        NodePayload::DynamicBitSlice { arg, start, width } => NodePayload::DynamicBitSlice {
            arg: map((0, *arg)),
            start: map((1, *start)),
            width: *width,
        },
        NodePayload::BitSlice { arg, start, width } => NodePayload::BitSlice {
            arg: map((0, *arg)),
            start: *start,
            width: *width,
        },
        NodePayload::BitSliceUpdate {
            arg,
            start,
            update_value,
        } => NodePayload::BitSliceUpdate {
            arg: map((0, *arg)),
            start: map((1, *start)),
            update_value: map((2, *update_value)),
        },
        NodePayload::ExtCarryOut { lhs, rhs, c_in } => NodePayload::ExtCarryOut {
            lhs: map((0, *lhs)),
            rhs: map((1, *rhs)),
            c_in: map((2, *c_in)),
        },
        NodePayload::ExtPrioEncode { arg, lsb_prio } => NodePayload::ExtPrioEncode {
            arg: map((0, *arg)),
            lsb_prio: *lsb_prio,
        },
        NodePayload::ExtClz {
            arg,
            offset,
            new_bit_count,
        } => NodePayload::ExtClz {
            arg: map((0, *arg)),
            offset: *offset,
            new_bit_count: *new_bit_count,
        },
        NodePayload::ExtNormalizeLeft {
            arg,
            shift_offset,
            normalized_bit_count,
            clz_bit_count,
        } => NodePayload::ExtNormalizeLeft {
            arg: map((0, *arg)),
            shift_offset: *shift_offset,
            normalized_bit_count: *normalized_bit_count,
            clz_bit_count: *clz_bit_count,
        },
        NodePayload::ExtMaskLow { count } => NodePayload::ExtMaskLow {
            count: map((0, *count)),
        },
        NodePayload::ExtNaryAdd { terms, arch } => NodePayload::ExtNaryAdd {
            terms: terms
                .iter()
                .enumerate()
                .map(|(i, term)| crate::ir::ExtNaryAddTerm {
                    operand: map((i, term.operand)),
                    signed: term.signed,
                    negated: term.negated,
                })
                .collect(),
            arch: *arch,
        },
        NodePayload::Assert {
            token,
            activate,
            message,
            label,
        } => NodePayload::Assert {
            token: map((0, *token)),
            activate: map((1, *activate)),
            message: message.clone(),
            label: label.clone(),
        },
        NodePayload::Trace {
            token,
            activated,
            format,
            verbosity,
            operands,
        } => NodePayload::Trace {
            token: map((0, *token)),
            activated: map((1, *activated)),
            format: format.clone(),
            verbosity: *verbosity,
            operands: operands
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 2, *r)))
                .collect(),
        },
        NodePayload::InstantiationInput {
            instantiation,
            port_name,
            arg,
        } => NodePayload::InstantiationInput {
            instantiation: instantiation.clone(),
            port_name: port_name.clone(),
            arg: map((0, *arg)),
        },
        NodePayload::InstantiationOutput {
            instantiation,
            port_name,
        } => NodePayload::InstantiationOutput {
            instantiation: instantiation.clone(),
            port_name: port_name.clone(),
        },
        NodePayload::RegisterRead { register } => NodePayload::RegisterRead {
            register: register.clone(),
        },
        NodePayload::RegisterWrite {
            arg,
            register,
            load_enable,
            reset,
        } => {
            let mut next_index = 1;
            let mapped_load_enable = load_enable.map(|nr| {
                let mapped = map((next_index, nr));
                next_index += 1;
                mapped
            });
            let mapped_reset = reset.map(|nr| {
                let mapped = map((next_index, nr));
                next_index += 1;
                mapped
            });
            NodePayload::RegisterWrite {
                arg: map((0, *arg)),
                register: register.clone(),
                load_enable: mapped_load_enable,
                reset: mapped_reset,
            }
        }
        NodePayload::AfterAll(elems) => NodePayload::AfterAll(
            elems
                .iter()
                .enumerate()
                .map(|(i, r)| map((i, *r)))
                .collect(),
        ),
        NodePayload::Nary(op, elems) => NodePayload::Nary(
            *op,
            elems
                .iter()
                .enumerate()
                .map(|(i, r)| map((i, *r)))
                .collect(),
        ),
        NodePayload::Map { array, to_apply } => NodePayload::Map {
            array: map((0, *array)),
            to_apply: to_apply.clone(),
        },
        NodePayload::Invoke { to_apply, operands } => NodePayload::Invoke {
            to_apply: to_apply.clone(),
            operands: operands
                .iter()
                .enumerate()
                .map(|(i, r)| map((i, *r)))
                .collect(),
        },
        NodePayload::PrioritySel {
            selector,
            cases,
            default,
        } => NodePayload::PrioritySel {
            selector: map((0, *selector)),
            cases: cases
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 1, *r)))
                .collect(),
            default: default.map(|d| map((cases.len() + 1, d))),
        },
        NodePayload::OneHotSel { selector, cases } => NodePayload::OneHotSel {
            selector: map((0, *selector)),
            cases: cases
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 1, *r)))
                .collect(),
        },
        NodePayload::OneHot { arg, lsb_prio } => NodePayload::OneHot {
            arg: map((0, *arg)),
            lsb_prio: *lsb_prio,
        },
        NodePayload::Sel {
            selector,
            cases,
            default,
        } => NodePayload::Sel {
            selector: map((0, *selector)),
            cases: cases
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 1, *r)))
                .collect(),
            default: default.map(|d| map((cases.len() + 1, d))),
        },
        NodePayload::Cover { predicate, label } => NodePayload::Cover {
            predicate: map((0, *predicate)),
            label: label.clone(),
        },
        NodePayload::Decode { arg, width } => NodePayload::Decode {
            arg: map((0, *arg)),
            width: *width,
        },
        NodePayload::Encode { arg } => NodePayload::Encode {
            arg: map((0, *arg)),
        },
        NodePayload::CountedFor {
            init,
            trip_count,
            stride,
            body,
            invariant_args,
        } => NodePayload::CountedFor {
            init: map((0, *init)),
            trip_count: *trip_count,
            stride: *stride,
            body: body.clone(),
            invariant_args: invariant_args
                .iter()
                .enumerate()
                .map(|(i, r)| map((i + 1, *r)))
                .collect(),
        },
    }
}

/// Returns true if `s` is a valid IR identifier `([_A-Za-z][_A-Za-z0-9]*)`;
/// i.e. can be used as a node name or parameter name.
pub fn is_valid_identifier_name(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c == '_' || c.is_ascii_alphabetic() => {}
        _ => return false,
    };
    for c in chars {
        if !(c == '_' || c.is_ascii_alphanumeric()) {
            return false;
        }
    }
    true
}

/// XLS package names may contain dots after the first character and may be
/// keywords. The bare boolean literals are separate tokens.
pub fn is_valid_package_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars
        .next()
        .is_some_and(|c| c == '_' || c.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c == '.' || c.is_ascii_alphanumeric())
        && !matches!(name, "true" | "false")
}

/// Replaces dots in an IR text ID with underscores: `add.7` becomes `add_7`.
///
/// Accepts only ASCII letters, digits, `_`, and `.`; panics otherwise.
/// Use [`is_valid_identifier_name`] to check whether the result is a valid
/// identifier, since empty inputs and leading digits are preserved.
pub fn sanitize_text_id_to_identifier_name(s: &str) -> String {
    assert!(
        s.chars()
            .all(|c| c == '_' || c == '.' || c.is_ascii_alphanumeric())
    );
    // Replace dots with underscores.
    s.replace('.', "_")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{FileTable, NaryOp, PackageMember, Unop};
    use crate::ir_parser::Parser;

    #[test]
    fn block_graph_compaction_remaps_ports_reset_and_output_dependencies() {
        let mut block = ir::Block::new("b");
        block.nodes.push(Node {
            text_id: 1,
            name: None,
            ty: Type::nil(),
            payload: NodePayload::Nil,
            pos: None,
        });
        let reset = block.add_input_port("rst", Type::Bits(1)).unwrap();
        let input = block.add_input_port("x", Type::Bits(8)).unwrap();
        let output = block.add_output_port("y", input).unwrap();
        block.ports = vec![
            ir::BlockPort::Output(output),
            ir::BlockPort::Clock("clk".to_string()),
            ir::BlockPort::Input(input),
            ir::BlockPort::Input(reset),
        ];
        block.reset = Some(ir::BlockReset {
            port: reset,
            asynchronous: false,
            active_low: true,
        });
        assert_eq!(compute_users(&block).get(&input).unwrap(), &[output]);

        block.compact_and_toposort().unwrap();
        let reset = block.get_input_port("rst").unwrap();
        let input = block.get_input_port("x").unwrap();
        let output = block.get_output_port("y").unwrap();
        assert_eq!(reset.index, 1);
        assert_eq!(block.reset.as_ref().unwrap().port, reset);
        assert_eq!(block.output_value(output), input);
        assert_eq!(block.get_node(output).text_id, 4);
        assert_eq!(
            block.ports,
            vec![
                ir::BlockPort::Output(output),
                ir::BlockPort::Clock("clk".to_string()),
                ir::BlockPort::Input(input),
                ir::BlockPort::Input(reset)
            ]
        );
        assert_eq!(compute_users(&block).get(&input).unwrap(), &[output]);
        let package = Package {
            name: "p".to_string(),
            file_table: FileTable::new(),
            members: vec![PackageMember::Block(block)],
            top: None,
        };
        crate::ir_verify::verify_package(&package).unwrap();
    }

    #[test]
    fn graph_compaction_rejects_invalid_operands_without_mutating() {
        let mut graph = NodeGraph::new("invalid");
        graph.nodes.push(Node {
            text_id: 1,
            name: None,
            ty: Type::Bits(8),
            payload: NodePayload::Unop(Unop::Identity, NodeRef { index: 2 }),
            pos: None,
        });
        let before = format!("{graph:?}");
        assert_eq!(
            compact_graph_and_toposort_with_mapping_in_place(&mut graph).unwrap_err(),
            "node 1 references missing node 2"
        );
        assert_eq!(format!("{graph:?}"), before);
    }

    #[test]
    fn block_compaction_graph_errors_leave_the_interface_unchanged() {
        for (index, is_cycle, expected) in [
            (3, false, "node 2 refers to removed node 3"),
            (99, false, "node 2 references missing node 99"),
            (2, true, "cycle detected: y -> y"),
        ] {
            let mut block = ir::Block::new("b");
            let input = block.add_input_port("x", Type::Bits(1)).unwrap();
            let output = block.add_output_port("y", input).unwrap();
            block.add_clock_port("clk").unwrap();
            block.reset = Some(ir::BlockReset {
                port: input,
                asynchronous: false,
                active_low: true,
            });
            let deleted = Node {
                text_id: 3,
                ..block.nodes[0].clone()
            };
            block.nodes.push(deleted);
            let NodePayload::OutputPort { arg, .. } = &mut block.get_node_mut(output).payload
            else {
                unreachable!("add_output_port constructs an output port");
            };
            *arg = NodeRef { index };
            let before = format!("{block:?}");
            let error = block.schedule().unwrap_err();
            assert_eq!(error.is_cycle(), is_cycle);
            assert_eq!(error.to_string(), expected);
            assert_eq!(block.compact_and_toposort().unwrap_err(), expected);
            assert_eq!(format!("{block:?}"), before);
        }
    }

    fn parse_fn(ir: &str) -> Fn {
        let pkg_text = format!("package test\n\n{}\n", ir);
        let mut p = Parser::new(&pkg_text);
        let pkg = p.parse_and_validate_package().unwrap();
        pkg.members
            .iter()
            .filter_map(|m| match m {
                PackageMember::Function(f) => Some(f.clone()),
                _ => None,
            })
            .next()
            .unwrap()
    }

    fn parse_fn_named(pkg_body: &str, fn_name: &str) -> Fn {
        let pkg_text = format!("package test\n\n{}\n", pkg_body);
        let mut p = Parser::new(&pkg_text);
        let pkg = p.parse_and_validate_package().unwrap();
        pkg.get_fn(fn_name).unwrap().clone()
    }

    fn parse_fn_named_without_validation(pkg_body: &str, fn_name: &str) -> Fn {
        let pkg_text = format!("package test\n\n{}\n", pkg_body);
        let mut p = Parser::new(&pkg_text);
        let pkg = p.parse_package().unwrap();
        pkg.get_fn(fn_name).unwrap().clone()
    }

    fn verify_topo_property(f: &Fn, order: &[NodeRef]) {
        // Build position map
        let mut pos: Vec<usize> = vec![0; f.nodes.len()];
        for (i, nr) in order.iter().enumerate() {
            pos[nr.index] = i;
        }
        for nr in order {
            let node = &f.nodes[nr.index];
            for dep in operands(&node.payload) {
                assert!(
                    pos[dep.index] < pos[nr.index],
                    "dependency must precede user"
                );
            }
        }
    }

    #[test]
    fn external_function_references_detects_invoke_and_counted_for() {
        let f = parse_fn_named(
            r#"fn callee(x: bits[8] id=10) -> bits[8] {
  ret y: bits[8] = identity(x, id=11)
}

fn loop_body(i: bits[8] id=20, acc: bits[8] id=21) -> bits[8] {
  ret y: bits[8] = add(i, acc, id=22)
}

fn main(x: bits[8] id=1) -> bits[8] {
  i: bits[8] = invoke(x, to_apply=callee, id=2)
  ret loop: bits[8] = counted_for(i, trip_count=4, stride=1, body=loop_body, id=3)
}"#,
            "main",
        );
        let refs = external_function_references(&f);
        assert_eq!(
            refs.into_iter().collect::<Vec<_>>(),
            vec!["callee", "loop_body"]
        );
        assert!(has_external_function_references(&f));
    }

    #[test]
    fn external_function_references_ignores_self_references() {
        let f = parse_fn_named_without_validation(
            r#"fn main(index: bits[8] id=1, x: bits[8] id=2) -> bits[8] {
  invoked: bits[8] = invoke(index, x, to_apply=main, id=3)
  ret loop: bits[8] = counted_for(invoked, trip_count=2, stride=1, body=main, id=4)
}"#,
            "main",
        );
        let refs = external_function_references(&f);
        assert!(refs.is_empty());
        assert!(!has_external_function_references(&f));
    }

    #[test]
    fn topo_linear_chain() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  lit: bits[1] = literal(value=1, id=1)
  ret identity.2: bits[1] = identity(lit, id=2)
}"#,
        );
        let order = get_topological(&f);
        assert_eq!(order.len(), f.nodes.len());
        verify_topo_property(&f, &order);
    }

    #[test]
    fn sccs_group_feedback_in_dependency_order() {
        let f = parse_fn(
            r#"fn f(x: bits[8] id=1) -> bits[8] {
  sum: bits[8] = add(x, x, id=2)
  ret result: bits[8] = identity(sum, id=3)
}"#,
        );
        let sum = NodeRef { index: 2 };
        let result = NodeRef { index: 3 };
        let mut calls = 0;
        let groups = get_sccs(&f, |node| {
            calls += 1;
            (node == sum).then_some(result)
        })
        .unwrap();

        assert_eq!(calls, f.nodes.len());
        assert_eq!(
            groups,
            vec![
                Scc {
                    nodes: vec![NodeRef { index: 0 }],
                    cyclic: false,
                },
                Scc {
                    nodes: vec![NodeRef { index: 1 }],
                    cyclic: false,
                },
                Scc {
                    nodes: vec![sum, result],
                    cyclic: true,
                },
            ]
        );
    }

    #[test]
    fn sccs_distinguish_self_loops_and_invalid_dependencies() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  ret x: bits[1] = literal(value=0, id=1)
}"#,
        );
        let x = NodeRef { index: 1 };
        let groups = get_sccs(&f, |node| (node == x).then_some(x)).unwrap();
        assert_eq!(
            groups.last(),
            Some(&Scc {
                nodes: vec![x],
                cyclic: true,
            })
        );

        let missing = NodeRef {
            index: f.nodes.len(),
        };
        assert_eq!(
            get_sccs(&f, |node| (node == x).then_some(missing)),
            Err(InvalidDependency {
                node: x,
                dependency: missing,
            })
        );
    }

    #[test]
    fn op_histogram_excludes_nil_and_param() {
        let f = parse_fn(
            r#"fn f(x: bits[1] id=1, y: bits[1] id=2) -> bits[1] {
  both: bits[1] = and(x, y, id=3)
  ret out: bits[1] = or(both, x, id=4)
}"#,
        );
        let hist = op_histogram(&f);
        let mut expected = BTreeMap::new();
        expected.insert("and".to_string(), 1);
        expected.insert("or".to_string(), 1);
        assert_eq!(hist, expected);
    }

    #[test]
    fn op_histogram_with_types_keys_by_signature() {
        let f = parse_fn(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2, c: bits[2] id=3, d: bits[2] id=4) -> (bits[1], bits[2]) {
  and1: bits[1] = and(a, b, id=5)
  and2: bits[2] = and(c, d, id=6)
  ret out: (bits[1], bits[2]) = tuple(and1, and2, id=7)
}"#,
        );
        let hist = op_histogram_with_types(&f);
        let mut expected = BTreeMap::new();
        expected.insert("and(bits[1], bits[1]) -> bits[1]".to_string(), 1);
        expected.insert("and(bits[2], bits[2]) -> bits[2]".to_string(), 1);
        expected.insert(
            "tuple(bits[1], bits[2]) -> (bits[1], bits[2])".to_string(),
            1,
        );
        assert_eq!(hist, expected);
    }

    #[test]
    fn topo_with_unreachable_node() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  u: bits[1] = literal(value=0, id=1)
  lit: bits[1] = literal(value=1, id=2)
  ret identity.3: bits[1] = identity(lit, id=3)
}"#,
        );
        let order = get_topological(&f);
        assert_eq!(order.len(), f.nodes.len());
        verify_topo_property(&f, &order);
    }

    #[test]
    fn topo_large_chain_non_recursive() {
        // Build a long identity chain to stress recursion; here we expect
        // non-recursive handling.
        let mut ir = String::from("fn g(x: bits[1] id=1) -> bits[1] {\n");
        ir.push_str("  n2: bits[1] = identity(x, id=2)\n");
        let chain_len = 1024;
        for i in 3..(2 + chain_len) {
            let prev = i - 1;
            ir.push_str(&format!(
                "  n{}: bits[1] = identity(n{}, id={})\n",
                i, prev, i
            ));
        }
        let last = 1 + chain_len;
        ir.push_str(&format!(
            "  ret n{}: bits[1] = identity(n{}, id={})\n",
            last + 1,
            last,
            last + 1
        ));
        ir.push_str("}\n");
        let f = parse_fn(&ir);
        let order = get_topological(&f);
        assert_eq!(order.len(), f.nodes.len());
        verify_topo_property(&f, &order);
    }

    #[test]
    fn topo_two_independent_chains_depth_first_contiguous() {
        // Two independent chains A and B. DFS-based topo should list all A
        // nodes before all B nodes (no interleaving), then ret.
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  a1: bits[1] = literal(value=1, id=1)
  a2: bits[1] = identity(a1, id=2)
  a3: bits[1] = identity(a2, id=3)
  b1: bits[1] = literal(value=0, id=4)
  b2: bits[1] = identity(b1, id=5)
  b3: bits[1] = identity(b2, id=6)
  ret r: bits[1] = identity(a3, id=7)
}"#,
        );
        let order = get_topological(&f);
        // Collect positions of nodes; indices 0..=2 are chain A, 3..=5 are
        // chain B.
        let mut pos: Vec<usize> = vec![0; f.nodes.len()];
        for (i, nr) in order.iter().enumerate() {
            pos[nr.index] = i;
        }
        let a_indices = [0usize, 1, 2];
        let b_indices = [3usize, 4, 5];
        let max_a_pos = a_indices.iter().map(|i| pos[*i]).max().unwrap();
        let min_b_pos = b_indices.iter().map(|i| pos[*i]).min().unwrap();
        assert!(
            max_a_pos < min_b_pos,
            "DFS topo should not interleave independent chains"
        );
        // And ret should be last in topo (since it depends on a3 only).
        assert_eq!(order.last().unwrap().index, f.nodes.len() - 1);
    }

    #[test]
    #[should_panic(expected = "IR node ID overflow")]
    fn allocating_after_the_last_node_id_panics() {
        let mut last_id = usize::MAX - 1;
        assert_eq!(allocate_node_id(&mut last_id), usize::MAX);
        allocate_node_id(&mut last_id);
    }

    #[test]
    #[should_panic(expected = "IR node ID overflow")]
    fn pushing_a_node_never_reuses_an_exhausted_id() {
        let mut f = parse_fn("fn f(x: bits[1] id=1) -> bits[1] { ret y: bits[1] = not(x, id=2) }");
        f.nodes.last_mut().unwrap().text_id = usize::MAX;
        let x = f.params[0];
        push_node(&mut f, Type::Bits(1), NodePayload::Unop(ir::Unop::Not, x));
    }

    #[test]
    fn next_text_id_advances() {
        let f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  ret identity.2: bits[1] = identity(x, id=2)
}"#,
        );
        let pkg = Package {
            name: "test".to_string(),
            file_table: FileTable::new(),
            members: vec![PackageMember::Function(f.clone())],
            top: None,
        };
        let max_id = f
            .nodes
            .iter()
            .map(|n| n.text_id)
            .max()
            .expect("function has nodes");
        assert_eq!(next_text_id(&pkg), max_id + 1);
    }

    #[test]
    fn next_text_id_handles_zero_ids() {
        let mut f = parse_fn(
            r#"fn f() -> bits[1] {
  lit: bits[1] = literal(value=0, id=1)
  ret identity.2: bits[1] = identity(lit, id=2)
}"#,
        );
        for node in f.nodes.iter_mut() {
            node.text_id = 0;
        }
        let pkg = Package {
            name: "test".to_string(),
            file_table: FileTable::new(),
            members: vec![PackageMember::Function(f)],
            top: None,
        };
        assert_eq!(next_text_id(&pkg), 1);
    }

    #[test]
    fn param_node_lookups() {
        let f = parse_fn(
            r#"fn g(a: bits[8] id=1, b: bits[1] id=2) -> bits[8] {
  ret identity.3: bits[8] = identity(a, id=3)
}"#,
        );

        let a_ref = param_node_ref_by_index(&f, 0).expect("param 0 node");
        match &f.nodes[a_ref.index].payload {
            NodePayload::Param => assert_eq!(a_ref, f.params[0]),
            other => panic!("expected param, found {other:?}"),
        }

        let b_ref = param_node_ref_by_name(&f, "b").expect("param b node");
        match &f.nodes[b_ref.index].payload {
            NodePayload::Param => assert_eq!(b_ref, f.params[1]),
            other => panic!("expected param, found {other:?}"),
        }

        assert!(matches!(param_type_by_index(&f, 0), Some(Type::Bits(8))));
        assert!(matches!(param_type_by_name(&f, "b"), Some(Type::Bits(1))));
        assert!(param_node_ref_by_index(&f, 2).is_none());
        assert!(param_node_ref_by_name(&f, "missing").is_none());
        assert!(param_type_by_index(&f, 2).is_none());
        assert!(param_type_by_name(&f, "missing").is_none());
    }

    #[test]
    fn classify_trivial_fn_body_constant() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  ret literal.1: bits[1] = literal(value=1, id=1)
}"#,
        );
        assert_eq!(classify_trivial_fn_body(&f), Some(TrivialFnBody::Constant));
    }

    #[test]
    fn classify_trivial_fn_body_single_param_bit_slice_is_trivial() {
        let f = parse_fn(
            r#"fn f(x: bits[8] id=1) -> bits[1] {
  ret bit_slice.2: bits[1] = bit_slice(x, start=0, width=1, id=2)
}"#,
        );
        assert_eq!(
            classify_trivial_fn_body(&f),
            Some(TrivialFnBody::SingleParamStructural {
                param_name: "x".to_string()
            })
        );
    }

    #[test]
    fn classify_trivial_fn_body_not_is_not_trivial() {
        let f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  ret not.2: bits[1] = not(x, id=2)
}"#,
        );
        assert_eq!(
            classify_trivial_fn_body(&f),
            Some(TrivialFnBody::SingleBoolGate {
                op: BoolGateOp::Not,
                param_count: 1
            })
        );
    }

    #[test]
    fn classify_trivial_fn_body_and_is_trivial_single_gate() {
        let f = parse_fn(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  ret and.3: bits[1] = and(a, b, id=3)
}"#,
        );
        assert_eq!(
            classify_trivial_fn_body(&f),
            Some(TrivialFnBody::SingleBoolGate {
                op: BoolGateOp::And,
                param_count: 2
            })
        );
    }

    #[test]
    fn classify_trivial_fn_body_or_is_trivial_single_gate() {
        let f = parse_fn(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  ret or.3: bits[1] = or(a, b, id=3)
}"#,
        );
        assert_eq!(
            classify_trivial_fn_body(&f),
            Some(TrivialFnBody::SingleBoolGate {
                op: BoolGateOp::Or,
                param_count: 2
            })
        );
    }

    #[test]
    fn classify_trivial_fn_body_xor_is_trivial_single_gate() {
        let f = parse_fn(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2) -> bits[1] {
  ret xor.3: bits[1] = xor(a, b, id=3)
}"#,
        );
        assert_eq!(
            classify_trivial_fn_body(&f),
            Some(TrivialFnBody::SingleBoolGate {
                op: BoolGateOp::Xor,
                param_count: 2
            })
        );
    }

    #[test]
    fn replace_node_with_ref_redirects_users_and_nils_target() {
        let mut f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  a: bits[1] = not(x, id=2)
  ret and_node: bits[1] = and(a, x, id=3)
}"#,
        );
        let a_ref = find_node_by_name(&f, "a").unwrap();
        let param_ref = find_node_by_name(&f, "x").unwrap();
        let ret_ref = find_node_by_name(&f, "and_node").unwrap();

        replace_node_with_ref(&mut f, a_ref, param_ref).expect("replace should succeed");

        let NodePayload::Nary(NaryOp::And, operands) = &f.nodes[ret_ref.index].payload else {
            panic!("unexpected payload {:?}", f.nodes[ret_ref.index].payload);
        };
        assert_eq!(
            operands,
            &vec![param_ref, param_ref],
            "all users should point to the replacement"
        );
        assert!(matches!(f.nodes[a_ref.index].payload, NodePayload::Nil));
        assert_eq!(f.ret_node_ref, Some(ret_ref));
    }

    #[test]
    fn replace_node_with_ref_updates_ret() {
        let mut f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  tmp: bits[1] = identity(x, id=2)
  ret out: bits[1] = identity(tmp, id=3)
}"#,
        );
        let param_ref = find_node_by_name(&f, "x").unwrap();
        let ret_ref = f.ret_node_ref.expect("ret node ref");

        replace_node_with_ref(&mut f, ret_ref, param_ref).expect("replace should succeed");

        assert_eq!(f.ret_node_ref, Some(param_ref));
        assert!(matches!(f.nodes[ret_ref.index].payload, NodePayload::Nil));
    }

    #[test]
    fn replace_node_with_ref_rejects_type_mismatch() {
        let mut f = parse_fn(
            r#"fn f(a: bits[1] id=1, b: bits[2] id=2) -> bits[1] {
  wide: bits[2] = identity(b, id=3)
  ret out: bits[1] = identity(a, id=4)
}"#,
        );
        let wide_ref = find_node_by_name(&f, "wide").unwrap();
        let out_ref = find_node_by_name(&f, "out").unwrap();
        let result = replace_node_with_ref(&mut f, out_ref, wide_ref);
        assert!(result.is_err());
    }

    #[test]
    fn replace_node_payload_updates_payload_and_type() {
        let mut f = parse_fn(
            r#"fn f(x: bits[2] id=1) -> bits[2] {
  dead: bits[1] = bit_slice(x, start=0, width=1, id=2)
  ret out: bits[2] = identity(x, id=3)
}"#,
        );
        let dead_ref = find_node_by_name(&f, "dead").unwrap();
        let new_payload = NodePayload::Param;
        replace_node_payload(&mut f, dead_ref, new_payload.clone(), Some(Type::Bits(2)))
            .expect("payload replacement should succeed");

        assert_eq!(f.nodes[dead_ref.index].payload, new_payload);
        assert_eq!(f.nodes[dead_ref.index].ty, Type::Bits(2));
    }

    #[test]
    fn replace_node_payload_rejects_invalid_operand() {
        let mut f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  ret out: bits[1] = identity(x, id=2)
}"#,
        );
        let out_ref = find_node_by_name(&f, "out").unwrap();
        let bogus_payload = NodePayload::Unop(
            Unop::Identity,
            NodeRef {
                index: f.nodes.len() + 5,
            },
        );
        let result = replace_node_payload(&mut f, out_ref, bogus_payload, None);
        assert!(result.is_err());
    }
}

#[cfg(test)]
mod remap_tests {
    use super::*;
    use crate::ir::{NodePayload, NodeRef};

    fn add(delta: usize) -> impl FnMut((usize, NodeRef)) -> NodeRef {
        move |(_i, nr): (usize, NodeRef)| NodeRef {
            index: nr.index + delta,
        }
    }

    #[test]
    fn remap_tuple_and_array_and_tuple_index() {
        let p_tuple = NodePayload::Tuple(vec![NodeRef { index: 1 }, NodeRef { index: 2 }]);
        let p_array = NodePayload::Array(vec![NodeRef { index: 3 }, NodeRef { index: 4 }]);
        let p_tidx = NodePayload::TupleIndex {
            tuple: NodeRef { index: 5 },
            index: 7,
        };

        let r_tuple = remap_payload_with(&p_tuple, add(10));
        let r_array = remap_payload_with(&p_array, add(10));
        let r_tidx = remap_payload_with(&p_tidx, add(10));

        match r_tuple {
            NodePayload::Tuple(v) => {
                assert_eq!(v, vec![NodeRef { index: 11 }, NodeRef { index: 12 }]);
            }
            _ => panic!("expected Tuple"),
        }
        match r_array {
            NodePayload::Array(v) => {
                assert_eq!(v, vec![NodeRef { index: 13 }, NodeRef { index: 14 }]);
            }
            _ => panic!("expected Array"),
        }
        match r_tidx {
            NodePayload::TupleIndex { tuple, index } => {
                assert_eq!(tuple, NodeRef { index: 15 });
                assert_eq!(index, 7);
            }
            _ => panic!("expected TupleIndex"),
        }
    }

    #[test]
    fn remap_sel_and_priority_sel_and_onehot_sel() {
        let p_sel = NodePayload::Sel {
            selector: NodeRef { index: 1 },
            cases: vec![NodeRef { index: 2 }, NodeRef { index: 3 }],
            default: Some(NodeRef { index: 4 }),
        };
        let p_psel = NodePayload::PrioritySel {
            selector: NodeRef { index: 5 },
            cases: vec![NodeRef { index: 6 }],
            default: None,
        };
        let p_ohsel = NodePayload::OneHotSel {
            selector: NodeRef { index: 7 },
            cases: vec![NodeRef { index: 8 }, NodeRef { index: 9 }],
        };

        let r_sel = remap_payload_with(&p_sel, add(100));
        let r_psel = remap_payload_with(&p_psel, add(100));
        let r_ohsel = remap_payload_with(&p_ohsel, add(100));

        match r_sel {
            NodePayload::Sel {
                selector,
                cases,
                default,
            } => {
                assert_eq!(selector, NodeRef { index: 101 });
                assert_eq!(cases, vec![NodeRef { index: 102 }, NodeRef { index: 103 }]);
                assert_eq!(default, Some(NodeRef { index: 104 }));
            }
            _ => panic!("expected Sel"),
        }
        match r_psel {
            NodePayload::PrioritySel {
                selector,
                cases,
                default,
            } => {
                assert_eq!(selector, NodeRef { index: 105 });
                assert_eq!(cases, vec![NodeRef { index: 106 }]);
                assert_eq!(default, None);
            }
            _ => panic!("expected PrioritySel"),
        }
        match r_ohsel {
            NodePayload::OneHotSel { selector, cases } => {
                assert_eq!(selector, NodeRef { index: 107 });
                assert_eq!(cases, vec![NodeRef { index: 108 }, NodeRef { index: 109 }]);
            }
            _ => panic!("expected OneHotSel"),
        }
    }

    #[test]
    fn remap_dynamic_and_update_bit_slice_and_after_all() {
        let p_dyn = NodePayload::DynamicBitSlice {
            arg: NodeRef { index: 1 },
            start: NodeRef { index: 2 },
            width: 3,
        };
        let p_upd = NodePayload::BitSliceUpdate {
            arg: NodeRef { index: 4 },
            start: NodeRef { index: 5 },
            update_value: NodeRef { index: 6 },
        };
        let p_after = NodePayload::AfterAll(vec![NodeRef { index: 7 }, NodeRef { index: 8 }]);

        let r_dyn = remap_payload_with(&p_dyn, add(2));
        let r_upd = remap_payload_with(&p_upd, add(2));
        let r_after = remap_payload_with(&p_after, add(2));

        match r_dyn {
            NodePayload::DynamicBitSlice { arg, start, width } => {
                assert_eq!(arg, NodeRef { index: 3 });
                assert_eq!(start, NodeRef { index: 4 });
                assert_eq!(width, 3);
            }
            _ => panic!("expected DynamicBitSlice"),
        }
        match r_upd {
            NodePayload::BitSliceUpdate {
                arg,
                start,
                update_value,
            } => {
                assert_eq!(arg, NodeRef { index: 6 });
                assert_eq!(start, NodeRef { index: 7 });
                assert_eq!(update_value, NodeRef { index: 8 });
            }
            _ => panic!("expected BitSliceUpdate"),
        }
        match r_after {
            NodePayload::AfterAll(v) => {
                assert_eq!(v, vec![NodeRef { index: 9 }, NodeRef { index: 10 }]);
            }
            _ => panic!("expected AfterAll"),
        }
    }
}

#[cfg(test)]
mod users_tests {
    use super::*;
    use crate::ir::{NaryOp, PackageMember};
    use crate::ir_parser::Parser;

    fn parse_fn(ir: &str) -> Fn {
        let pkg_text = format!("package test\n\n{}\n", ir);
        let mut p = Parser::new(&pkg_text);
        let pkg = p.parse_and_validate_package().unwrap();
        pkg.members
            .iter()
            .filter_map(|m| match m {
                PackageMember::Function(f) => Some(f.clone()),
                _ => None,
            })
            .next()
            .unwrap()
    }
    #[test]
    fn users_linear_chain() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  literal.1: bits[1] = literal(value=1, id=1)
  ret identity.2: bits[1] = identity(lit.1, id=2)
}"#,
        );
        let users = compute_users(&f);
        assert_eq!(users.len(), f.nodes.len());

        // Find literal and its sole user (the identity node) by payload
        // relationships.
        let mut lit_ref: Option<NodeRef> = None;
        let mut idn_ref: Option<NodeRef> = None;
        for (i, node) in f.nodes.iter().enumerate() {
            match &node.payload {
                NodePayload::Literal(_) => lit_ref = Some(NodeRef { index: i }),
                NodePayload::Unop(_, arg) => {
                    // Identity will be the Unop consuming the literal.
                    if let Some(lr) = lit_ref {
                        if *arg == lr {
                            idn_ref = Some(NodeRef { index: i });
                        }
                    }
                }
                _ => {}
            }
        }
        let lit = lit_ref.expect("expected a literal node");
        let idn = idn_ref.expect("expected an identity node using the literal");
        assert!(users.get(&lit).unwrap().contains(&idn));
        assert!(users.get(&idn).unwrap().is_empty());
    }

    #[test]
    fn users_fanout_and_unreachable() {
        let f = parse_fn(
            r#"fn f() -> bits[1] {
  u: bits[1] = literal(value=0, id=1)
  a: bits[1] = literal(value=1, id=2)
  b: bits[1] = literal(value=0, id=3)
  and.4: bits[1] = and(a, b, id=4)
  ret identity.5: bits[1] = identity(and.4, id=5)
}"#,
        );
        let users = compute_users(&f);
        assert_eq!(users.len(), f.nodes.len());

        // Locate the key nodes via payload structure, not assumed indices.
        let mut u_ref: Option<NodeRef> = None;
        let mut a_ref: Option<NodeRef> = None;
        let mut b_ref: Option<NodeRef> = None;
        let mut and_ref: Option<NodeRef> = None;
        let mut ret_ref: Option<NodeRef> = None;

        // First, find the 'and' node and its two literal operands.
        for (i, node) in f.nodes.iter().enumerate() {
            if let NodePayload::Nary(NaryOp::And, elems) = &node.payload {
                assert_eq!(elems.len(), 2);
                and_ref = Some(NodeRef { index: i });
                a_ref = Some(elems[0]);
                b_ref = Some(elems[1]);
            }
        }
        let and = and_ref.expect("expected and node");
        let a = a_ref.expect("expected lhs operand");
        let b = b_ref.expect("expected rhs operand");

        // Find unreachable literal as the literal that is not an operand of
        // 'and'.
        for (i, node) in f.nodes.iter().enumerate() {
            if let NodePayload::Literal(_) = &node.payload {
                let nr = NodeRef { index: i };
                if nr != a && nr != b {
                    u_ref = Some(nr);
                }
            }
        }
        let u = u_ref.expect("expected unreachable literal");

        // Find the ret identity node that consumes the 'and'.
        for (i, node) in f.nodes.iter().enumerate() {
            if let NodePayload::Unop(_, arg) = &node.payload {
                if *arg == and {
                    ret_ref = Some(NodeRef { index: i });
                }
            }
        }
        let ret = ret_ref.expect("expected ret identity using and");

        assert!(users.get(&u).unwrap().is_empty());
        assert!(users.get(&a).unwrap().contains(&and));
        assert!(users.get(&b).unwrap().contains(&and));
        assert!(users.get(&and).unwrap().contains(&ret));
        assert!(users.get(&ret).unwrap().is_empty());
    }

    #[test]
    fn users_deduplicates_repeated_operand_uses() {
        let f = parse_fn(
            r#"fn f(x: bits[1] id=1) -> bits[1] {
  ret add.2: bits[1] = add(x, x, id=2)
}"#,
        );
        let users = compute_users(&f);

        let mut x_ref: Option<NodeRef> = None;
        let mut add_ref: Option<NodeRef> = None;
        for (i, node) in f.nodes.iter().enumerate() {
            match &node.payload {
                NodePayload::Param => x_ref = Some(NodeRef { index: i }),
                NodePayload::Binop(_, lhs, rhs) if lhs == rhs => {
                    add_ref = Some(NodeRef { index: i })
                }
                _ => {}
            }
        }

        let x = x_ref.expect("expected param node");
        let add = add_ref.expect("expected repeated-operand add");
        assert_eq!(users.get(&x).unwrap(), &[add]);
    }
}
