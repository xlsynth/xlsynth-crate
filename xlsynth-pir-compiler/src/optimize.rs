// SPDX-License-Identifier: Apache-2.0

//! The function JIT and CLIF capture share these PIR optimizations.
//! AOT compilation uses the original functions.

use xlsynth_pir::ir::{Fn, MemberType, NodePayload, Package, PackageMember};
use xlsynth_pir::ir_inline::reachable_functions_in_dependency_order;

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
