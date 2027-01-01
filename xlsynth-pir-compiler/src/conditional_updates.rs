// SPDX-License-Identifier: Apache-2.0

//! Recognize conditional writes without changing PIR. The scheduler, lifetime
//! analysis and lowering see a write with an extra predicate operand.

use xlsynth_pir::ir::{Node, NodeGraph, NodePayload, NodeRef, Type};

use crate::literal_bits_as_usize;

/// A write at the original result node. Only the store is conditional.
/// The predicate and replacement producers still run unconditionally.
#[derive(Debug)]
pub(super) struct ConditionalUpdate {
    pub node: Node,
    pub predicate: NodeRef,
    pub when_true: bool,
}

/// Return the source and replacement of a write to part of a buffer.
/// Empty-index updates replace the whole array, and scalar slices use SSA.
pub(super) fn update_operands(node: &Node) -> Option<(NodeRef, NodeRef)> {
    match &node.payload {
        NodePayload::ArrayUpdate {
            array,
            value,
            indices,
            ..
        } if !indices.is_empty() => Some((*array, *value)),
        NodePayload::BitSliceUpdate {
            arg, update_value, ..
        } if matches!(node.ty, Type::Bits(65..)) => Some((*arg, *update_value)),
        _ => None,
    }
}

/// Change only the replacement, even when the same node supplies an index.
fn with_replacement(node: &Node, replacement: NodeRef) -> Node {
    let mut write = node.clone();
    match &mut write.payload {
        NodePayload::ArrayUpdate { value, .. }
        | NodePayload::BitSliceUpdate {
            update_value: value,
            ..
        } => *value = replacement,
        _ => unreachable!("matched update"),
    }
    write
}

/// Interpret one select arm as a write and the other as a hold.
struct WriteArm {
    predicate: NodeRef,
    when_true: bool,
    changed: NodeRef,
    held: NodeRef,
}

/// Try either polarity of a two-way select.
fn select_arms(node: &Node) -> Option<[WriteArm; 2]> {
    let NodePayload::Sel {
        selector,
        cases,
        default: None,
    } = &node.payload
    else {
        return None;
    };
    let [lo, hi] = cases.as_slice() else {
        return None;
    };
    Some([
        WriteArm {
            predicate: *selector,
            when_true: true,
            changed: *hi,
            held: *lo,
        },
        WriteArm {
            predicate: *selector,
            when_true: false,
            changed: *lo,
            held: *hi,
        },
    ])
}

/// Require the identical base and address. The select's type already
/// guarantees that the read and the replacement have the same width.
fn reads_written_part(graph: &NodeGraph, write: &NodePayload, read: NodeRef) -> bool {
    match (write, &graph.get_node(read).payload) {
        (
            NodePayload::ArrayUpdate { array, indices, .. },
            NodePayload::ArrayIndex {
                array: src,
                indices: addr,
                ..
            },
        ) => array == src && indices == addr,
        (
            NodePayload::BitSliceUpdate { arg, start, .. },
            NodePayload::DynamicBitSlice {
                arg: src,
                start: addr,
                ..
            },
        ) => arg == src && start == addr,
        (
            NodePayload::BitSliceUpdate { arg, start, .. },
            NodePayload::BitSlice {
                arg: src,
                start: addr,
                ..
            },
        ) => {
            let NodePayload::Literal(v) = &graph.get_node(*start).payload else {
                return false;
            };
            arg == src && literal_bits_as_usize(v) == Some(*addr)
        }
        _ => false,
    }
}

impl ConditionalUpdate {
    /// Recognize a select around the whole update or just its replacement.
    pub fn find(graph: &NodeGraph, node: &Node, shared: &[bool]) -> Option<Self> {
        // p ? update(old, i, x) : old. A separately observed update
        // must still execute even when its guard is false.
        if let Some(arms) = select_arms(node) {
            for arm in arms {
                let update = graph.get_node(arm.changed);
                if !shared[arm.changed.index]
                    && let Some((source, _)) = update_operands(update)
                    && source == arm.held
                {
                    let mut write = node.clone();
                    write.replace_payload(update.payload.clone());
                    return Some(Self {
                        node: write,
                        predicate: arm.predicate,
                        when_true: arm.when_true,
                    });
                }
            }
            return None;
        }
        // update(old, i, p ? x : old[i]). The original read and select
        // remain available to any other users in the graph.
        let (_, replacement) = update_operands(node)?;
        for arm in select_arms(graph.get_node(replacement))? {
            if reads_written_part(graph, &node.payload, arm.held) {
                return Some(Self {
                    node: with_replacement(node, arm.changed),
                    predicate: arm.predicate,
                    when_true: arm.when_true,
                });
            }
        }
        None
    }
}
