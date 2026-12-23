// SPDX-License-Identifier: Apache-2.0

//! Make independent bit ranges schedulable as ordinary PIR values.

use std::collections::HashMap;

use super::bit_ranges::{BitRange, Piece, Routing, Wiring};
use super::false_cycle_elimination::inline_call_sites;
use super::verify_block_wiring_cycles;
use crate::block_field_projections::materialize_selected_tuple_fields;
use crate::block_inline::{
    HierarchySchedule, collect_block_hierarchy, inline_all_blocks_with_scheduling,
};
use crate::block_invoke_inline::inline_block_invokes_in_package;
use crate::call_graph::reachable_functions_in_dependency_order;
use crate::ir::{
    Block, NaryOp, Node, NodeGraph, NodePayload, NodeRef, Package, PackageMember, Type, Unop,
};
use crate::ir_utils::{ScheduleError, allocate_node_id, callees_in_node_order, get_sccs};
use crate::ir_verify::{verify_package, verify_package_structure};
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

/// Function definitions and their member indices stay fixed while the
/// inliner replaces blocks. Index pure callees only on a feedback retry.
#[derive(Default)]
pub(crate) struct WiringSchedule {
    pure: Option<HashMap<String, usize>>,
    source_positions: usize,
    copied_nodes: usize,
}

impl WiringSchedule {
    /// Project wiring before expanding any calls. A slice can bypass a
    /// helper entirely, even if the whole vector depends on its result.
    pub(crate) fn schedule(
        &mut self,
        package: &Package,
        block: &mut Block,
        mut last_id: usize,
    ) -> Result<(), ScheduleError> {
        match block.schedule() {
            Err(ScheduleError::Cycle(_)) => {
                // Finer dependencies may break a whole-node cycle.
            }
            result => return result,
        }
        let mut remaining_ranges = MAX_RANGE_NODES;
        loop {
            project_wiring(block, &mut last_id, &mut remaining_ranges)?;
            let cycle = match block.schedule() {
                Err(cycle @ ScheduleError::Cycle(_)) => cycle,
                result => return result,
            };
            if !self.expand_feedback(package, block, &mut last_id)? {
                return Err(cycle);
            }
        }
    }

    /// Each batch invalidates the components. Project the exposed wiring
    /// before considering any nested calls.
    fn expand_feedback(
        &mut self,
        package: &Package,
        block: &mut Block,
        last_id: &mut usize,
    ) -> Result<bool, String> {
        let cyclic = cyclic_nodes(block)?;
        let mut sites = Vec::new();
        for (index, node) in block.nodes.iter().enumerate() {
            let NodePayload::Invoke { to_apply, .. } = &node.payload else {
                continue;
            };
            if !cyclic[index] {
                continue;
            }
            let pure = match &self.pure {
                Some(pure) => pure,
                None => self.pure.insert(pure_callees(package)?),
            };
            let Some(&member) = pure.get(to_apply) else {
                continue;
            };
            let PackageMember::Function(function) = &package.members[member] else {
                unreachable!("the inliner replaces only blocks");
            };
            // Bound even positionless IR with an exponentially branching
            // call graph. Parameters and the nil sentinel are never copied.
            self.copied_nodes += function.nodes.len() - function.params.len() - 1;
            if self.copied_nodes > MAX_FEEDBACK_CALL_NODES {
                return Err("block wiring legalization exceeds its call expansion budget".into());
            }
            sites.push((index, function));
        }
        if sites.is_empty() {
            return Ok(false);
        }
        inline_call_sites(block, sites, last_id, &mut self.source_positions)?;
        Ok(true)
    }
}

const MAX_FEEDBACK_CALL_NODES: usize = 1 << 20;

/// Keep foreign functions and calls that can emit events at their original
/// sites. Visit callees before callers so this also covers nested effects.
fn pure_callees(package: &Package) -> Result<HashMap<String, usize>, String> {
    // Copying assumes well-formed calls and an acyclic function graph.
    verify_package_structure(package).map_err(|error| error.to_string())?;
    let mut pure = HashMap::new();
    let mut roots = Vec::new();
    for (index, member) in package.members.iter().enumerate() {
        match member {
            PackageMember::Function(f) => {
                pure.insert(f.name.clone(), index);
            }
            PackageMember::Block(block) => roots.extend(callees_in_node_order(block)),
        }
    }
    for function in reachable_functions_in_dependency_order(package, &roots)? {
        if function.ffi_proto().is_some()
            || function.nodes.iter().any(|node| match &node.payload {
                NodePayload::CountedFor { trip_count: 0, .. } => false,
                NodePayload::Map { .. } if matches!(&node.ty, Type::Array(a) if a.element_count == 0) => false,
                payload => payload.is_side_effecting()
                    || payload.callee_name().is_some_and(|name| !pure.contains_key(name)),
            })
        {
            pure.remove(&function.name);
        }
    }
    Ok(pure)
}

/// Expose fields first so bit slices can follow the selected producers
/// through tuple boundaries.
fn project_wiring(
    block: &mut Block,
    last_id: &mut usize,
    remaining_ranges: &mut usize,
) -> Result<(), String> {
    let mut fresh_id = || allocate_node_id(last_id);
    let mut cyclic = cyclic_nodes(block)?;
    if materialize_selected_tuple_fields(block, |node| cyclic[node.index], &mut fresh_id)? {
        cyclic = cyclic_nodes(block)?;
    }

    let mut routing = Routing::default();
    let mut ranges = RangeNodes {
        base: block.nodes.len(),
        limit: *remaining_ranges,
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
            text_id: fresh_id(),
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
    *remaining_ranges -= ranges.pending.len();
    Ok(())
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
    limit: usize,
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
        if self.pending.len() >= self.limit {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_transition::lower_block_transition;
    use crate::ir_eval::{FnEvalResult, eval_fn_in_package};
    use crate::ir_parser::Parser;

    // The child and its parent call wrap. Only the child feeds its high bit
    // back into its low input. The checked argument is ignored by pack.
    const FEEDBACK: &str = r#"package lanes
fn seen(x: bits[1] id=1) -> bits[1] {
  event: () = cover(x, label="was_seen", id=2)
  ret x: bits[1] = param(name=x, id=1)
}
fn monitor(x: bits[1] id=3) -> bits[1] {
  ret checked: bits[1] = invoke(x, to_apply=seen, id=4)
}
fn pack(a: bits[1] id=5, b: bits[1] id=6, unused: bits[1] id=7) -> bits[2] {
  ret word: bits[2] = concat(a, b, id=8)
}
fn wrap(a: bits[1] id=9, b: bits[1] id=10, c: bits[1] id=11) -> bits[2] {
  ret word: bits[2] = invoke(a, b, c, to_apply=pack, id=12)
}
block child(hi: bits[1], lo: bits[1], out: bits[2]) {
  hi: bits[1] = input_port(name=hi, id=13)
  lo: bits[1] = input_port(name=lo, id=14)
  checked: bits[1] = invoke(lo, to_apply=monitor, id=15)
  word: bits[2] = invoke(hi, lo, checked, to_apply=wrap, id=16)
  out: () = output_port(word, name=out, id=17)
}
top block parent(seed: bits[1], out: bits[2]) {
  instantiation u(block=child, kind=block)
  seed: bits[1] = input_port(name=seed, id=18)
  word: bits[2] = instantiation_output(instantiation=u, port_name=out, id=19)
  upper: bits[1] = bit_slice(word, start=1, width=1, id=20)
  hi: () = instantiation_input(seed, instantiation=u, port_name=hi, id=21)
  lo: () = instantiation_input(upper, instantiation=u, port_name=lo, id=22)
  other: bits[2] = invoke(upper, seed, seed, to_apply=wrap, id=23)
  out: () = output_port(other, name=out, id=24)
}
"#;

    #[test]
    fn expands_only_the_feedback_call_and_keeps_nested_events() -> Result<(), String> {
        let mut package = Parser::new(FEEDBACK).parse_and_verify_package().unwrap();
        // Generated names must follow the copied ID and the rewritten op.
        let child = package.get_block_mut("child").unwrap();
        let call = child.nodes.iter_mut().find(|n| n.text_id == 16).unwrap();
        call.name = Some("invoke.16".into());
        verify_package(&package).unwrap();

        HierarchySchedule::BitRanges
            .inline_all(&mut package)
            .map_err(|e| e.to_string())?;
        verify_package(&package).unwrap();
        let mut calls: Vec<_> = callees_in_node_order(package.get_top_block().unwrap()).collect();
        calls.sort_unstable();
        assert_eq!(calls, ["monitor", "wrap"]);
        let transition = lower_block_transition(&package, "parent")?;
        let FnEvalResult::Success(result) =
            eval_fn_in_package(&package, &transition.function, &[IrValue::bool(true)])
        else {
            panic!("feedback evaluation failed");
        };
        assert_eq!(
            result.value,
            IrValue::make_tuple(&[IrValue::make_ubits(2, 3).unwrap()])
        );
        assert!(matches!(
            result.cover_counts.as_slice(),
            [hit] if hit.label == "was_seen" && hit.count == 1
        ));
        Ok(())
    }
}
