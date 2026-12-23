// SPDX-License-Identifier: Apache-2.0

//! Schedule clocked properties while preserving eager sampled calls.

use std::collections::HashSet;

use xlsynth_pir::block_inline::{HierarchySchedule, extract_modeled_block_hierarchy};
use xlsynth_pir::block_invoke_inline::inline_block_invokes_where;
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{Package, PackageMember};
use xlsynth_pir::ir_utils::ScheduleError;

use super::proof_bounds::executed_callee;

/// Retry with independent wiring only if whole values form a cycle.
pub(super) fn flatten_for_trials(package: &Package, top: &str) -> Result<Package, String> {
    let mut flat = extract_modeled_block_hierarchy(package, top)?;
    match HierarchySchedule::WholeValues.inline_all(&mut flat) {
        Ok(()) => return Ok(flat),
        Err(ScheduleError::Other(error)) => return Err(error),
        Err(ScheduleError::Cycle(_)) => {
            // Retry with finer dependencies on a fresh copy of the hierarchy.
        }
    }
    let hierarchy = extract_modeled_block_hierarchy(package, top)?;
    let retained = calls_to_retain(&hierarchy)?;
    // PIR and Cranelift keep calls and events as roots even when an inlined
    // helper ignores a checked argument or a projection bypasses its result.
    let mut flat = inline_block_invokes_where(hierarchy, |name| !retained.contains(name))?;
    HierarchySchedule::BitRanges
        .inline_all(&mut flat)
        .map_err(|error| error.to_string())?;
    Ok(flat)
}

/// Keep foreign calls and functions that can emit events at their original
/// call sites. Classifying callees first also covers nested checks.
fn calls_to_retain(package: &Package) -> Result<HashSet<String>, String> {
    let roots: Vec<_> = package
        .members
        .iter()
        .filter_map(|member| match member {
            PackageMember::Block(block) => Some(block),
            PackageMember::Function(_) => None,
        })
        .flat_map(|block| block.nodes.iter().filter_map(executed_callee))
        .collect();
    let mut retained = HashSet::new();
    for function in reachable_functions_in_dependency_order(package, &roots)? {
        if function.ffi_proto().is_some()
            || function.nodes.iter().any(|node| {
                node.payload.is_side_effecting()
                    || executed_callee(node).is_some_and(|name| retained.contains(name))
            })
        {
            retained.insert(function.name.clone());
        }
    }
    Ok(retained)
}
