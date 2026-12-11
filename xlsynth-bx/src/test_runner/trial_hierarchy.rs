// SPDX-License-Identifier: Apache-2.0

//! Schedule clocked properties while preserving eager sampled calls.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::block_inline::{
    HierarchySchedule, extract_modeled_block_hierarchy, inline_all_blocks_with_scheduling,
};
use xlsynth_pir::block_invoke_inline::inline_block_invokes_in_blocks;
use xlsynth_pir::ir::{Node, NodePayload, NodeRef, Package, PackageMember};
use xlsynth_pir::ir_inline::reachable_functions_in_dependency_order;
use xlsynth_pir::ir_utils::operands;

use super::proof_bounds::{executed_callee, marked};

/// Preserve eager bounds checks in concrete property trials.
pub(super) fn flatten_for_trials(package: &Package, top: &str) -> Result<Package, String> {
    flatten(package, top, true)
}

/// A proof checks the influence of marked accesses on observed values.
/// Discarded fields may be dropped, even if they contain a marked access.
pub(super) fn flatten_for_proof(package: &Package, top: &str) -> Result<Package, String> {
    flatten(package, top, false)
}

/// Flatten with the original eager operand dependencies first. A ready/valid
/// chain may need to expose independently computable helper return fields.
fn flatten(package: &Package, top: &str, eager_bounds: bool) -> Result<Package, String> {
    let mut flat = extract_modeled_block_hierarchy(package, top)?;
    match inline_all_blocks_with_scheduling(&mut flat, HierarchySchedule::WholeValues) {
        Ok(()) => return Ok(flat),
        Err(error) if error.starts_with("block_inline: compaction failed: cycle detected:") => {
            // Retry only a wiring cycle. Other diagnostics belong to the input.
        }
        Err(error) => return Err(error),
    }
    let hierarchy = extract_modeled_block_hierarchy(package, top)?;
    let (blocks, schedule) = blocks_for_inlining(&hierarchy, eager_bounds)?;
    let mut flat = inline_block_invokes_in_blocks(hierarchy, &blocks)?;
    inline_all_blocks_with_scheduling(&mut flat, schedule).map_err(|error| {
        if schedule == HierarchySchedule::WholeValues {
            format!("{error} while preserving eager evaluation of sampled contracts")
        } else {
            error
        }
    })?;
    Ok(flat)
}

/// Identifies checks and events that may be observable even outside a
/// function's return cone, including those in callees evaluated eagerly.
fn eager_effect(node: &Node, effectful: &HashSet<&str>, eager_bounds: bool) -> bool {
    (eager_bounds && marked(&node.payload))
        || matches!(
            node.payload,
            NodePayload::Assert { .. } | NodePayload::Cover { .. } | NodePayload::Trace { .. }
        )
        || executed_callee(node).is_some_and(|name| effectful.contains(name))
}

/// Only inline a block's calls if neither their bodies nor their actuals can
/// contribute an eager effect. Shared definitions combine the inputs of all
/// instances. Whole-value scheduling preserves any remaining tuple operands.
fn blocks_for_inlining(
    package: &Package,
    eager_bounds: bool,
) -> Result<(Vec<String>, HierarchySchedule), String> {
    let blocks: Vec<_> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some(block),
            PackageMember::Function(_) => None,
        })
        .collect();
    let roots: Vec<_> = blocks
        .iter()
        .flat_map(|b| b.nodes.iter().filter_map(executed_callee))
        .collect();
    let mut effectful = HashSet::new();
    for function in reachable_functions_in_dependency_order(package, &roots)? {
        if function.ffi_proto().is_some()
            || function
                .nodes
                .iter()
                .any(|n| eager_effect(n, &effectful, eager_bounds))
        {
            effectful.insert(function.name.as_str());
        }
    }
    let mut pending: Vec<_> = blocks
        .iter()
        .flat_map(|b| {
            b.nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| eager_effect(n, &effectful, eager_bounds))
                .map(|(index, _)| (b.name.as_str(), NodeRef { index }))
        })
        .collect();
    if pending.is_empty() {
        return Ok((
            blocks.iter().map(|b| b.name.clone()).collect(),
            HierarchySchedule::TupleFields,
        ));
    }
    // Connect dependencies on the verified block definitions. Propagating
    // through explicit users and both directions of port wiring also catches
    // a pure helper discarding a checked actual produced by a sibling.
    let ports: HashMap<_, _> = blocks
        .iter()
        .flat_map(|b| {
            b.input_ports()
                .chain(b.output_ports())
                .map(|port| ((b.name.as_str(), b.port_name(port)), port))
        })
        .collect();
    let mut users = HashMap::<_, Vec<_>>::new();
    for block in &blocks {
        let name = block.name.as_str();
        let instances: HashMap<_, _> = block
            .instantiations
            .iter()
            .filter_map(|instance| {
                instance
                    .referenced_block()
                    .map(|child| (instance.name.as_str(), child))
            })
            .collect();
        for (index, node) in block.nodes.iter().enumerate() {
            let site = (name, NodeRef { index });
            for operand in operands(&node.payload) {
                users.entry((name, operand)).or_default().push(site);
            }
            match &node.payload {
                NodePayload::InstantiationInput {
                    instantiation,
                    port_name,
                    ..
                } => {
                    let child = instances[instantiation.as_str()];
                    users
                        .entry(site)
                        .or_default()
                        .push((child, ports[&(child, port_name.as_str())]));
                }
                NodePayload::InstantiationOutput {
                    instantiation,
                    port_name,
                } => {
                    let child = instances[instantiation.as_str()];
                    users
                        .entry((child, ports[&(child, port_name.as_str())]))
                        .or_default()
                        .push(site);
                }
                _ => {
                    // All other dependencies are explicit operands.
                }
            }
        }
    }
    let mut affected = HashSet::new();
    let mut visited = HashSet::new();
    while let Some(site) = pending.pop() {
        if visited.insert(site) {
            affected.insert(site.0);
            if let Some(next) = users.get(&site) {
                pending.extend(next);
            }
        }
    }
    Ok((
        blocks
            .iter()
            .filter(|b| !affected.contains(b.name.as_str()))
            .map(|b| b.name.clone())
            .collect(),
        HierarchySchedule::WholeValues,
    ))
}
