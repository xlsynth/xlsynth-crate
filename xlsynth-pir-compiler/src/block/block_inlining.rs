// SPDX-License-Identifier: Apache-2.0

//! Choose which block definitions to keep as calls in the Cranelift JIT.
//! Keep array updates visible to the top-level indexed-write optimization.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::ir::{Block, NodePayload as P, Package, PackageMember, Type, Unop};

/// Estimate work local to a definition, excluding wiring and tuple packing.
fn local_cost(block: &Block) -> usize {
    block
        .nodes
        .iter()
        .filter(|node| {
            !matches!(
                node.payload,
                P::Nil
                    | P::InputPort { .. }
                    | P::OutputPort { .. }
                    | P::RegisterRead { .. }
                    | P::RegisterWrite { .. }
                    | P::InstantiationInput { .. }
                    | P::InstantiationOutput { .. }
                    | P::Tuple(_)
                    | P::TupleIndex { .. }
                    | P::Unop(Unop::Identity, _)
                    | P::Literal(_)
            )
        })
        .count()
}

/// Return the names of blocks worth compiling once and calling from their
/// parents. The reachable hierarchy is in dependency order, so an inlined
/// child contributes its full cost and a retained child costs one call.
pub(super) fn plan_block_inlining(package: &Package) -> HashSet<&str> {
    const SMALL_BLOCK: usize = 8;
    const SINGLE_USE_BLOCK: usize = 128;
    let mut uses = HashMap::new();
    for member in &package.members {
        if let PackageMember::Block(b) = member {
            for inst in &b.instantiations {
                *uses
                    .entry(inst.referenced_block().expect("modeled hierarchy"))
                    .or_insert(0) += 1;
            }
        }
    }
    let mut retained = HashSet::new();
    let mut costs = HashMap::new();
    // A combinational child may also compute a row update on behalf of
    // a parent register. Preserve array-valued paths in that case.
    let has_array_registers = package.members.iter().any(|member| {
        matches!(member, PackageMember::Block(b) if b.registers.iter().any(|r| matches!(r.ty, Type::Array(_))))
    });
    let mut array_state = HashSet::new();
    for member in &package.members {
        let PackageMember::Block(block) = member else {
            continue;
        };
        let name = block.name.as_str();
        let Some(&use_count) = uses.get(name) else {
            // Only the top has no callers in the reachable hierarchy.
            continue;
        };
        let mut cost = local_cost(block);
        let mut has_array = block
            .registers
            .iter()
            .any(|r| matches!(r.ty, Type::Array(_)));
        for inst in &block.instantiations {
            let child = inst.referenced_block().expect("modeled hierarchy");
            has_array |= array_state.contains(child);
            cost = cost.saturating_add(costs[child]);
        }
        if has_array {
            array_state.insert(name);
        }
        let array_path = has_array
            || (has_array_registers
                && block
                    .output_ports()
                    .any(|r| matches!(block.port_type(r), Type::Array(_))));
        let limit = if use_count == 1 {
            SINGLE_USE_BLOCK
        } else {
            SMALL_BLOCK
        };
        if !array_path && cost > limit {
            retained.insert(name);
            cost = 1;
        }
        costs.insert(name, cost);
    }
    retained
}
