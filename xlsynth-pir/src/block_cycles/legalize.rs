// SPDX-License-Identifier: Apache-2.0

//! Make independent bit ranges schedulable as ordinary PIR values.

use std::collections::HashMap;

use super::bit_ranges::{BitRange, Piece, Routing, Wiring};
use super::verify_block_wiring_cycles;
use crate::block_field_projections::materialize_selected_tuple_fields;
use crate::block_inline::{
    HierarchySchedule, collect_block_hierarchy, inline_all_blocks_with_scheduling,
};
use crate::block_invoke_inline::inline_block_invokes_in_package;
use crate::ir::{Block, NaryOp, Node, NodeGraph, NodePayload, NodeRef, Package, Type, Unop};
use crate::ir_utils::{ScheduleError, get_sccs};
use crate::ir_verify::verify_package;
use crate::{IrBits, IrValue};

/// Return a flattened copy of `top` for consumers that schedule whole nodes.
///
/// Expands ordinary invokes and modeled block instances, retaining registers.
/// When connecting an instance creates a whole-node cycle, expose just the
/// tuple fields and bit ranges needed to schedule its wiring. Opaque external
/// blocks and inouts cannot be flattened. The source package is unchanged.
pub fn legalize_block_wiring(package: &Package, top: &str) -> Result<Package, String> {
    let hierarchy = collect_block_hierarchy(package, top)?;
    // Invoke expansion verifies the structure before and after copying calls.
    let mut hierarchy = inline_block_invokes_in_package(hierarchy)?;
    verify_block_wiring_cycles(hierarchy.get_top_block().unwrap(), &hierarchy)
        .map_err(|error| error.to_string())?;
    inline_all_blocks_with_scheduling(&mut hierarchy, HierarchySchedule::BitRanges)?;
    verify_package(&hierarchy).map_err(|error| error.to_string())?;
    Ok(hierarchy)
}

/// Only a failed whole-node sort requires projections. Expose fields first
/// so bit slices can follow the selected producers through tuple boundaries.
pub(crate) fn schedule_wiring(block: &mut Block, mut last_id: usize) -> Result<(), ScheduleError> {
    match block.schedule() {
        Err(ScheduleError::Cycle(_)) => {
            // Finer dependencies may break a whole-node cycle.
        }
        result => return result,
    }
    let mut fresh_id = || {
        last_id = last_id
            .checked_add(1)
            .ok_or("block wiring legalization exhausted node IDs")?;
        Ok(last_id)
    };
    let mut cyclic = cyclic_nodes(block)?;
    if materialize_selected_tuple_fields(block, |node| cyclic[node.index], &mut fresh_id)? {
        cyclic = cyclic_nodes(block)?;
    }

    let mut routing = Routing::default();
    let mut ranges = RangeNodes {
        base: block.nodes.len(),
        ..RangeNodes::default()
    };
    let mut edits = Vec::new();
    // Most full-width projections retain every operand. Slices can request
    // a partial value, and even a whole concat can ignore zero-width inputs.
    for (index, node) in block.nodes.iter().enumerate() {
        if cyclic[index]
            && let Type::Bits(width) = node.ty
        {
            let piece = Piece {
                node: NodeRef { index },
                range: BitRange { start: 0, width },
            };
            if let Some(wiring) = routing.project(block, piece) {
                let payload = ranges.payload(block, piece, wiring)?;
                if payload != node.payload {
                    edits.push((index, payload));
                }
            }
        }
    }
    // Keep original slices intact while projecting through other slices.
    let mut next = 0;
    while next < ranges.pending.len() {
        let piece = ranges.pending[next];
        let payload = if cyclic[piece.node.index]
            && let Some(wiring) = routing.project(block, piece)
        {
            ranges.payload(block, piece, wiring)?
        } else {
            // Stop at ordinary logic or outside the cyclic region.
            NodePayload::BitSlice {
                arg: piece.node,
                start: piece.range.start,
                width: piece.range.width,
            }
        };
        block.nodes.push(Node {
            text_id: fresh_id()?,
            name: None,
            ty: Type::Bits(piece.range.width),
            payload,
            pos: None,
        });
        next += 1;
    }
    for (index, payload) in edits {
        block.nodes[index].replace_payload(payload);
    }
    block.schedule()
}

/// After substitution the feedback edges are explicit IR operands.
fn cyclic_nodes(graph: &NodeGraph) -> Result<Vec<bool>, String> {
    let mut cyclic = vec![false; graph.nodes.len()];
    for component in get_sccs(graph, |_| []).map_err(|error| error.to_string())? {
        if component.cyclic {
            for node in component.nodes {
                cyclic[node.index] = true;
            }
        }
    }
    Ok(cyclic)
}

const MAX_RANGE_NODES: usize = 100_000;

/// Allocate each distinct partial value before following its operands. A
/// feedback chain can then be as deep as the bus without using the call stack.
#[derive(Default)]
struct RangeNodes {
    base: usize,
    refs: HashMap<Piece, NodeRef>,
    pending: Vec<Piece>,
}

impl RangeNodes {
    /// Reuse whole producers and share identical partial values. Bound the
    /// number of distinct helper nodes, independent of the routed bus width.
    fn demand(&mut self, graph: &NodeGraph, piece: Piece) -> Result<NodeRef, String> {
        if piece.range.start == 0 && graph.get_node_ty(piece.node) == &Type::Bits(piece.range.width)
        {
            return Ok(piece.node);
        }
        if let Some(&node) = self.refs.get(&piece) {
            return Ok(node);
        }
        if self.pending.len() >= MAX_RANGE_NODES {
            return Err("block wiring legalization exceeds its range expansion budget".into());
        }
        let node = NodeRef {
            index: self.base + self.pending.len(),
        };
        self.refs.insert(piece, node);
        self.pending.push(piece);
        Ok(node)
    }

    /// Reconstruct a projected value using references to the requested pieces.
    fn payload(
        &mut self,
        graph: &NodeGraph,
        piece: Piece,
        wiring: Wiring,
    ) -> Result<NodePayload, String> {
        Ok(match wiring {
            Wiring::Forward(arg) => NodePayload::Unop(Unop::Identity, self.demand(graph, arg)?),
            Wiring::Concat(args) => NodePayload::Nary(
                NaryOp::Concat,
                args.into_iter()
                    .map(|arg| self.demand(graph, arg))
                    .collect::<Result<_, _>>()?,
            ),
            Wiring::Reverse(arg) => NodePayload::Unop(Unop::Reverse, self.demand(graph, arg)?),
            Wiring::Extend { arg, signed, width } => {
                let arg = self.demand(graph, arg)?;
                if signed {
                    NodePayload::SignExt {
                        arg,
                        new_bit_count: width,
                    }
                } else {
                    NodePayload::ZeroExt {
                        arg,
                        new_bit_count: width,
                    }
                }
            }
            Wiring::Zero(width) if width <= 1 => {
                NodePayload::Literal(IrValue::Bits(IrBits::zero(width)))
            }
            Wiring::Zero(width) => {
                // Extend one known-zero bit instead of allocating a bus-sized
                // literal.
                let mut bit = piece;
                bit.range.width = 1;
                NodePayload::ZeroExt {
                    arg: self.demand(graph, bit)?,
                    new_bit_count: width,
                }
            }
        })
    }
}
