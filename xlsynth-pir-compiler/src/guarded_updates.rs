// SPDX-License-Identifier: Apache-2.0

//! Recognize conditional writes without changing PIR. The scheduler, lifetime
//! analysis and lowering see a write with an extra predicate operand.

use xlsynth_pir::ir::{Node, NodeGraph, NodePayload, NodeRef};
use xlsynth_pir::ir_utils::operands;

use crate::in_place_analysis::update_source;
use crate::literal_bits_as_usize;

/// A write at the original result node. Only the store is conditional.
/// The predicate and replacement producers still run unconditionally.
#[derive(Debug)]
pub(super) struct GuardedUpdate {
    write: Node,
    pub predicate: NodeRef,
    pub when_true: bool,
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

impl GuardedUpdate {
    /// Recognize a select around the whole update or just its replacement.
    fn find(graph: &NodeGraph, node: &Node, shared: &[bool]) -> Option<Self> {
        // p ? update(old, i, x) : old. A separately observed update
        // must still execute even when its guard is false.
        if let Some(arms) = select_arms(node) {
            for arm in arms {
                let update = graph.get_node(arm.changed);
                if !shared[arm.changed.index] && update_source(update) == Some(arm.held) {
                    let mut write = node.clone();
                    write.replace_payload(update.payload.clone());
                    return Some(Self {
                        write,
                        predicate: arm.predicate,
                        when_true: arm.when_true,
                    });
                }
            }
            return None;
        }
        // update(old, i, p ? x : old[i]). The original read and select
        // remain available to any other users in the graph.
        update_source(node)?;
        let replacement = match &node.payload {
            NodePayload::ArrayUpdate { value, .. } => *value,
            NodePayload::BitSliceUpdate { update_value, .. } => *update_value,
            _ => return None,
        };
        for arm in select_arms(graph.get_node(replacement))? {
            if reads_written_part(graph, &node.payload, arm.held) {
                let mut write = node.clone();
                match &mut write.payload {
                    NodePayload::ArrayUpdate { value, .. } => *value = arm.changed,
                    NodePayload::BitSliceUpdate { update_value, .. } => *update_value = arm.changed,
                    _ => unreachable!("matched update"),
                }
                return Some(Self {
                    write,
                    predicate: arm.predicate,
                    when_true: arm.when_true,
                });
            }
        }
        None
    }
}

/// Sparse overrides indexed by the node producing the final value.
/// Graphs without guarded writes need no table.
#[derive(Default, Debug)]
pub(super) struct GuardedUpdates {
    writes: Vec<Option<Box<GuardedUpdate>>>,
}

impl GuardedUpdates {
    /// Build overrides once for the original live graph, before scheduling.
    pub fn find(graph: &NodeGraph, reachable: &[bool], shared: &[bool]) -> Self {
        let mut guards = Self::default();
        for (i, node) in graph.nodes.iter().enumerate() {
            if reachable[i]
                && let Some(write) = GuardedUpdate::find(graph, node, shared)
            {
                if guards.writes.is_empty() {
                    guards.writes.resize_with(graph.nodes.len(), || None);
                }
                guards.writes[i] = Some(Box::new(write));
            }
        }
        guards
    }

    pub fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    pub fn get(&self, n: NodeRef) -> Option<&GuardedUpdate> {
        self.writes.get(n.index)?.as_deref()
    }

    /// Return the operation that will actually execute at this position.
    pub fn node<'a>(&'a self, graph: &'a NodeGraph, n: NodeRef) -> &'a Node {
        self.get(n)
            .map_or_else(|| graph.get_node(n), |guard| &guard.write)
    }

    /// Include the predicate in both scheduling and last-read analysis.
    pub fn operands(&self, n: NodeRef, node: &Node) -> Vec<NodeRef> {
        let mut args = operands(&node.payload);
        if let Some(guard) = self.get(n) {
            args.push(guard.predicate);
        }
        args
    }
}
