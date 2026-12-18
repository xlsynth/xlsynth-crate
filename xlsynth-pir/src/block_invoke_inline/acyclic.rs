// SPDX-License-Identifier: Apache-2.0

//! Expose only dependencies needed by whole-node block schedulers.

use std::collections::{BTreeSet, HashMap};

use super::copy_callee;
use crate::block_field_projections::materialize_selected_tuple_fields;
use crate::ir::{NodePayload, Package, PackageMember, Unop};
use crate::ir_builder::block_cycles::{BlockNodeSites, whole_node_cycle_sites};
use crate::ir_rebase_ids::package_max_emitted_node_id;
use crate::ir_verify::{
    verify_cycles_in_hierarchies_with_inouts, verify_package, verify_package_structure,
};

/// Preserve ordinary calls unless whole-node scheduling sees feedback across
/// an instance. Expose selected tuple fields first, then expand calls on
/// remaining cycles one level at a time. Multiple sites can be necessary,
/// and a batch may include more than the minimum needed to break a cycle.
pub fn inline_block_invokes_for_acyclicity(mut package: Package) -> Result<Package, String> {
    verify_package_structure(&package).map_err(|error| error.to_string())?;
    let mut last_id = package_max_emitted_node_id(&package);
    let mut changed = BTreeSet::new();
    let mut source_positions = HashMap::new();
    let mut try_fields = true;

    // Original indices remain valid until the final sort. Recompute the
    // hierarchy after each batch: an exposed field can break feedback that
    // would otherwise cause further (possibly nested) inlining.
    while let Some(sites) = whole_node_cycle_sites(&package).map_err(|e| e.to_string())? {
        if try_fields {
            let mut projected = false;
            for (index, reads) in sites.projections {
                if materialize_selected_tuple_fields(
                    package.members[index].graph_mut(),
                    |node| reads.contains(&node.index),
                    || {
                        last_id = last_id
                            .checked_add(1)
                            .ok_or("node IDs overflow while projecting tuple fields")?;
                        Ok(last_id)
                    },
                )? {
                    changed.insert(index);
                    projected = true;
                }
            }
            if projected {
                // Projecting through a select can leave a read of an opaque
                // value. Only retry after exposing another callee.
                try_fields = false;
                continue;
            }
        }

        let calls = if sites.partial_arguments.is_empty() {
            sites.tuple_results
        } else {
            sites.partial_arguments
        };
        if calls.is_empty() {
            return Err(
                "cannot expose dependencies to break whole-node combinational cycle".into(),
            );
        }
        changed.extend(calls.keys().copied());
        inline_selected_calls(&mut package, &calls, &mut last_id, &mut source_positions)?;
        try_fields = true;
    }
    if changed.is_empty() {
        verify_cycles_in_hierarchies_with_inouts(&package).map_err(|error| error.to_string())?;
    } else {
        for index in changed {
            let PackageMember::Block(block) = &mut package.members[index] else {
                unreachable!("rewrote a block");
            };
            block.compact_and_toposort()?;
        }
        verify_package(&package).map_err(|error| error.to_string())?;
    }
    Ok(package)
}

/// Copy a single level of each selected call, retaining all effects and
/// sharing the source-position budget across rounds for each block.
fn inline_selected_calls(
    package: &mut Package,
    calls: &BlockNodeSites,
    last_id: &mut usize,
    source_positions: &mut HashMap<usize, usize>,
) -> Result<(), String> {
    let mut functions = HashMap::new();
    let mut targets = Vec::new();
    for (index, member) in package.members.iter_mut().enumerate() {
        match member {
            PackageMember::Function(function) => {
                functions.insert(function.name.as_str(), &*function);
            }
            PackageMember::Block(block) => {
                if calls.contains_key(&index) {
                    targets.push((index, block));
                }
            }
        }
    }
    for (index, block) in targets {
        let mut names = block.occupied_names();
        for &node in &calls[&index] {
            let call = block.nodes[node].clone();
            let NodePayload::Invoke { to_apply, operands } = &call.payload else {
                unreachable!("selected an invoke");
            };
            let result = copy_callee(
                functions[to_apply.as_str()],
                operands,
                &call,
                &mut block.nodes,
                &mut names,
                last_id,
                source_positions.entry(index).or_default(),
            )?;
            block.nodes[node].replace_payload(NodePayload::Unop(Unop::Identity, result));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
