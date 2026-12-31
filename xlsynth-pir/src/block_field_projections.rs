// SPDX-License-Identifier: Apache-2.0

//! Make tuple-field dependencies explicit when scheduling hierarchy wiring.

use std::collections::{BTreeSet, HashMap};
use std::ops::DerefMut;

use crate::block_cycles::field_dependencies::has_call_cycle;
use crate::block_invoke_inline::append_callee_body_with_ids;
use crate::ir::{self, Node, NodeGraph, NodePayload, NodeRef, Type, Unop};
use crate::ir_utils::{CYCLE_ERROR_PREFIX, get_sccs, remap_payload_with};

/// Allocates one graph node per demanded (producer, field path). A reference is
/// available before following its operands, including on real feedback paths.
struct FieldNodes {
    base: usize,
    refs: HashMap<(NodeRef, Vec<usize>), NodeRef>,
    pending: Vec<(NodeRef, Vec<usize>)>,
}

impl FieldNodes {
    /// Stores the outermost index last so tuple construction can consume it.
    fn demand(&mut self, source: NodeRef, fields: &[usize]) -> NodeRef {
        if fields.is_empty() {
            return source;
        }
        let key = (source, fields.to_vec());
        *self.refs.entry(key.clone()).or_insert_with(|| {
            let index = self.base + self.pending.len();
            self.pending.push(key);
            NodeRef { index }
        })
    }
}

/// Schedules a verified graph after hierarchy wiring is connected. If its
/// whole values cannot be scheduled, expose the independently computable
/// fields and check the resulting graph for actual cycles.
pub(crate) fn schedule_with_tuple_fields<G: DerefMut<Target = NodeGraph>, T>(
    graph: &mut G,
    schedule: impl Fn(&mut G) -> Result<T, String>,
    fresh_id: impl FnMut() -> usize,
) -> Result<T, String> {
    schedule(graph).or_else(|error| {
        if error.starts_with(CYCLE_ERROR_PREFIX)
            && materialize_selected_tuple_fields(graph, |_| true, fresh_id)?
        {
            schedule(graph)
        } else {
            Err(error)
        }
    })
}

/// Bound the tree of copies a small DAG of helpers can produce on feedback
/// paths. A flat transition can reuse the same expanded definition many
/// times, so account for each instance that the interpreter will elaborate.
pub(crate) struct FeedbackBudget {
    remaining: usize,
    pub(crate) copies: usize,
}

impl FeedbackBudget {
    const LIMIT: usize = 100_000;

    pub(crate) fn new() -> Self {
        Self {
            remaining: Self::LIMIT,
            copies: 1,
        }
    }

    fn charge_node(&mut self) -> Result<(), String> {
        self.remaining = self.remaining.checked_sub(self.copies).ok_or_else(|| {
            format!(
                "feedback helper expansion exceeds {} additional nodes",
                Self::LIMIT
            )
        })?;
        Ok(())
    }
}

/// Schedule the connected graph used by evaluation and proof transitions.
/// Retained block calls on feedback paths need re-elaboration by the caller
/// (`None`). Expose ordinary helper bodies only on remaining cycles.
pub(crate) fn schedule_with_helpers<'p, G: DerefMut<Target = NodeGraph>, T>(
    graph: &mut G,
    schedule: impl Fn(&mut G) -> Result<T, String>,
    mut fresh_id: impl FnMut() -> usize,
    get_fn: &dyn Fn(&str) -> Option<&'p ir::Fn>,
    budget: &mut FeedbackBudget,
    expand_blocks: impl FnOnce(&BTreeSet<usize>) -> bool,
) -> Result<Option<T>, String> {
    let mut expand_blocks = Some(expand_blocks);
    let mut project_fields = true;
    loop {
        let error = match schedule(graph) {
            Ok(mapping) => return Ok(Some(mapping)),
            Err(error) if error.starts_with(CYCLE_ERROR_PREFIX) => error,
            Err(error) => return Err(error),
        };
        let mut cyclic: BTreeSet<_> = get_sccs(graph, |_| [])
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter(|scc| scc.cyclic)
            .flat_map(|scc| scc.nodes)
            .map(|node| node.index)
            .collect();
        // Only reads on feedback paths can unblock scheduling. Project
        // them once per helper expansion, then recompute the components
        // before deciding which calls still participate in a cycle.
        if project_fields
            && materialize_selected_tuple_fields(
                graph,
                |node| cyclic.contains(&node.index),
                &mut fresh_id,
            )?
        {
            project_fields = false;
            continue;
        }
        cyclic.retain(|&i| matches!(graph.nodes[i].payload, NodePayload::Invoke { .. }));
        let calls = cyclic;
        if calls.is_empty() {
            return Err(error);
        }
        if let Some(expand) = expand_blocks.take() {
            if expand(&calls) {
                return Ok(None);
            }
            // Reject actual feedback before expanding a potentially large
            // call tree. Replacing invokes can only remove dependencies
            // between existing nodes, so one check suffices.
            if has_call_cycle(graph, &calls, get_fn).map_err(|e| e.to_string())? {
                return Err(error);
            }
        }
        if !expose_helpers(get_fn, graph, calls, budget, &mut fresh_id)? {
            return Err(error);
        }
        project_fields = true;
    }
}

/// Expose one level of ordinary calls on feedback paths. Keep events at
/// their original function sites. Copy complete bodies so eager nested
/// calls still run even when their results are discarded.
fn expose_helpers<'p>(
    get_fn: &dyn Fn(&str) -> Option<&'p ir::Fn>,
    graph: &mut NodeGraph,
    calls: BTreeSet<usize>,
    budget: &mut FeedbackBudget,
    fresh_id: &mut impl FnMut() -> usize,
) -> Result<bool, String> {
    let mut expanded = false;
    for index in calls {
        let NodePayload::Invoke { to_apply, operands } = &graph.nodes[index].payload else {
            unreachable!("selected an invoke");
        };
        let callee = get_fn(to_apply).ok_or_else(|| format!("missing helper '{to_apply}'"))?;
        if callee.ffi_proto().is_some()
            || callee.nodes.iter().any(|n| n.payload.is_side_effecting())
        {
            continue;
        }
        let operands = operands.clone();
        let result = append_callee_body_with_ids(
            callee,
            &operands,
            &mut graph.nodes,
            &mut *fresh_id,
            |_, _| budget.charge_node(),
        )?;
        graph.nodes[index].replace_payload(NodePayload::Unop(Unop::Identity, result));
        expanded = true;
    }
    Ok(expanded)
}

/// Project only the requested reads, sharing producers across those paths.
/// Returns whether any field could bypass a whole-value dependency.
pub(crate) fn materialize_selected_tuple_fields(
    graph: &mut NodeGraph,
    selected: impl Fn(NodeRef) -> bool,
    mut fresh_id: impl FnMut() -> usize,
) -> Result<bool, String> {
    let mut fields = FieldNodes {
        base: graph.nodes.len(),
        refs: HashMap::new(),
        pending: Vec::new(),
    };
    let mut replacements = Vec::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if let NodePayload::TupleIndex {
            tuple,
            index: field,
        } = node.payload
            && selected(NodeRef { index })
            && matches!(
                graph
                    .nodes
                    .get(tuple.index)
                    .ok_or("tuple projection references a missing node")?
                    .payload,
                NodePayload::Tuple(_)
                    | NodePayload::TupleIndex { .. }
                    | NodePayload::Unop(Unop::Identity, _)
                    | NodePayload::Sel { .. }
                    | NodePayload::PrioritySel { .. }
                    | NodePayload::OneHotSel { .. }
            )
        {
            replacements.push((index, fields.demand(tuple, &[field])));
        }
    }
    if replacements.is_empty() {
        return Ok(false);
    }
    // Keep original payloads intact until every demand has been resolved.
    // This also allows nested reads to traverse their entire field path.
    let mut next = 0;
    while next < fields.pending.len() {
        let (source, path) = fields.pending[next].clone();
        let producer = graph.nodes[..fields.base]
            .get(source.index)
            .ok_or("tuple projection references a missing node")?;
        let (&outer, rest) = path.split_last().expect("a field has a nonempty path");
        let mut ty = &producer.ty;
        for index in path.iter().rev() {
            let Type::Tuple(members) = ty else {
                return Err("tuple projection traverses a non-tuple".to_string());
            };
            ty = members
                .get(*index)
                .ok_or("tuple projection out of bounds")?;
        }
        let payload = match &producer.payload {
            NodePayload::Tuple(members) => {
                let member = members
                    .get(outer)
                    .ok_or("missing projected tuple operand")?;
                NodePayload::Unop(Unop::Identity, fields.demand(*member, rest))
            }
            NodePayload::Unop(Unop::Identity, arg) => {
                NodePayload::Unop(Unop::Identity, fields.demand(*arg, &path))
            }
            NodePayload::TupleIndex { tuple, index } => {
                let mut nested = path;
                nested.push(*index);
                NodePayload::Unop(Unop::Identity, fields.demand(*tuple, &nested))
            }
            NodePayload::Sel { .. }
            | NodePayload::PrioritySel { .. }
            | NodePayload::OneHotSel { .. } => {
                // Slot zero is the selector. Project every case and default,
                // retaining the original select semantics for this field.
                remap_payload_with(&producer.payload, |(slot, arg)| {
                    if slot == 0 {
                        arg
                    } else {
                        fields.demand(arg, &path)
                    }
                })
            }
            _ => NodePayload::TupleIndex {
                tuple: fields.demand(source, &path[1..]),
                index: path[0],
            },
        };
        graph.nodes.push(Node {
            ty: ty.clone(),
            payload,
            text_id: fresh_id(),
            name: None,
            pos: None,
        });
        next += 1;
    }
    for (index, field) in replacements {
        graph.nodes[index].replace_payload(NodePayload::Unop(Unop::Identity, field));
    }
    Ok(true)
}
