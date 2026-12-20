// SPDX-License-Identifier: Apache-2.0

//! Coordinate PIR optimizations for function and block JIT compilation.
//! CLIF capture uses the function pipeline. AOT uses the original functions.

use xlsynth_pir::block_eval::BlockEvalGraph;
use xlsynth_pir::call_graph::reachable_functions_in_dependency_order;
use xlsynth_pir::ir::{Fn, MemberType, NodePayload, Package, PackageMember};
use xlsynth_pir_opt::passes::ir_form_maps::form_maps_in_graph;
use xlsynth_pir_opt::passes::wiring::{simplify_graph_wiring, simplify_wiring};

use crate::{CompilerError, batch, function_inlining};

/// Form maps in the entry function, then inline calls in reachable functions
/// in callee-first order. Return `None` to use the original package directly.
pub(super) fn optimize_package_for_jit(
    package: Option<&Package>,
    top: &Fn,
) -> Result<Option<Package>, CompilerError> {
    let Some(pkg) = package else {
        return Ok(None);
    };
    let mapped = batch::form_maps(package, top)?;
    let pkg = mapped.as_ref().unwrap_or(pkg);
    let functions = reachable_functions_in_dependency_order(pkg, &[&top.name])
        .map_err(CompilerError::InvalidFunction)?;
    if !functions.iter().any(|f| {
        f.nodes
            .iter()
            .any(|n| matches!(n.payload, NodePayload::Invoke { .. }))
    }) {
        return Ok(mapped);
    }
    let mut prepared = Package {
        name: pkg.name.clone(),
        file_table: pkg.file_table.clone(),
        members: functions
            .into_iter()
            .map(|f| PackageMember::Function(f.clone()))
            .collect(),
        top: Some((top.name.clone(), MemberType::Function)),
    };
    function_inlining::inline_calls(&mut prepared, &mut [], None)?;
    Ok(Some(prepared))
}

/// Simplify wiring and inline ordinary calls across the block hierarchy.
/// Form maps only in the top graph, before inlining obscures repeated calls.
pub(super) fn optimize_block_graphs_for_jit(
    package: &mut Package,
    top: &mut BlockEvalGraph,
    retained: &mut [BlockEvalGraph],
) -> Result<(), CompilerError> {
    package.for_each_fn_mut(simplify_wiring);
    simplify_graph_wiring(&mut top.graph, &mut top.results);
    if batch::SUPPORTED
        && let Some(mapping) = form_maps_in_graph(
            package,
            &mut top.graph,
            retained.iter().map(|child| &child.graph),
            batch::LANES,
            batch::eligible,
        )
        .map_err(CompilerError::InvalidFunction)?
    {
        for r in top.params.iter_mut().chain(&mut top.results) {
            *r = mapping[r.index];
        }
    }
    for child in retained.iter_mut() {
        simplify_graph_wiring(&mut child.graph, &mut child.results);
    }
    function_inlining::inline_calls(package, retained, Some(top))
}
