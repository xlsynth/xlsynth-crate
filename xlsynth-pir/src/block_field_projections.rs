// SPDX-License-Identifier: Apache-2.0

//! Make tuple-field dependencies explicit when scheduling hierarchy wiring.

use std::collections::HashMap;
use std::ops::DerefMut;

use crate::ir::{Node, NodeGraph, NodePayload, NodeRef, Type, Unop};
use crate::ir_utils::{CYCLE_ERROR_PREFIX, remap_payload_with};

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
    fresh_id: impl FnMut() -> Result<usize, &'static str>,
) -> Result<T, String> {
    schedule(graph).or_else(|error| {
        if error.starts_with(CYCLE_ERROR_PREFIX) && materialize_tuple_fields(graph, fresh_id)? {
            schedule(graph)
        } else {
            Err(error)
        }
    })
}

/// Rewrites tuple reads in a verified, connected graph before retrying its
/// schedule. Original whole values remain available to observers and users.
/// Returns whether any field could bypass a whole-value dependency.
pub(crate) fn materialize_tuple_fields(
    graph: &mut NodeGraph,
    fresh_id: impl FnMut() -> Result<usize, &'static str>,
) -> Result<bool, String> {
    materialize_selected_tuple_fields(graph, |_| true, fresh_id)
}

/// Project only the requested reads, sharing producers across those paths.
pub(crate) fn materialize_selected_tuple_fields(
    graph: &mut NodeGraph,
    selected: impl Fn(NodeRef) -> bool,
    mut fresh_id: impl FnMut() -> Result<usize, &'static str>,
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
            text_id: fresh_id()?,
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
