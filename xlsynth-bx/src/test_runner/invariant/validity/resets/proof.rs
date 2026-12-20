// SPDX-License-Identifier: Apache-2.0

//! Compare a reset candidate with the original block. In-memory trials
//! and the rewritten BX use the same induction proof.

use std::sync::Arc;

use xlsynth_pir::block_transition::BlockTransition;
use xlsynth_pir::ir::{Fn, NodePayload, Package, PackageMember, Register, Type};
use xlsynth_pir::ir_inline::package_with_reachable_callees;
use xlsynth_pir::ir_rebase_ids::{package_max_emitted_node_id, rebase_fn_ids_in_place};
use xlsynth_prover::clocked_tactics::{
    InvariantMode, InvariantResult, check_invariant, solve_query,
};

use super::{Analysis, ValidityModel};
use crate::import_link::link_imported_functions;
use crate::test_runner::invariant::{BxInvariantProof, prepare_block_transition};
use crate::test_runner::proof::proof_function_name;
use crate::test_runner::proof_bounds::lift_assertions;

/// In-memory edits only change register resets. A recompiled block must
/// call its own helpers, even when their names match the originals.
enum Callees<'a> {
    Shared,
    Recompiled(&'a Package),
}

/// Traces and coverage events are not included in the output observations.
pub(super) fn check_effects(flat: &Package) -> Result<(), String> {
    let mut nodes = flat.members.iter().flat_map(|m| &m.graph().nodes);
    if nodes.any(|n| {
        matches!(
            n.payload,
            NodePayload::Trace { .. } | NodePayload::Cover { .. }
        )
    }) {
        return Err("reset analysis does not support traces or coverage events".into());
    }
    Ok(())
}

impl Analysis<'_> {
    /// Only an in-memory edit can reuse the original helper definitions.
    pub(super) fn check_trial(&self, step: BlockTransition) -> Result<InvariantResult, String> {
        self.check(step, Callees::Shared)
    }

    /// A trial and the final BX copy must meet the same unbounded proof.
    fn check(
        &self,
        step: BlockTransition,
        callees: Callees<'_>,
    ) -> Result<InvariantResult, String> {
        let proof = comparison(&self.reference, step, callees)?;
        check_invariant(&proof, InvariantMode::Induction, self.max_depth, |query| {
            solve_query(query, self.prover)
        })
    }

    /// The rebuilt block must still expose the reset protocol and the
    /// observation contract against which we chose the removals.
    pub(super) fn verify_rewrite(&self, package: &Package) -> Result<(), String> {
        let reference = &self.reference;
        let top = &reference.program.name;
        let (flat, step) = prepare_block_transition(package, top)?;
        check_effects(&flat)?;
        if step.reset != reference.step.reset {
            return Err(
                "removing the last initializer would change the block's reset port; \
                keep an explicit reset port before rewriting"
                    .into(),
            );
        }
        if flat.get_block(top).map(|b| &b.validity)
            != reference.flat.get_block(top).map(|b| &b.validity)
        {
            return Err("rewritten BX changed the block's validity contract".into());
        }
        match self.check(step, Callees::Recompiled(&flat))? {
            InvariantResult::Proved { .. } => Ok(()),
            InvariantResult::Disproved { trace } => {
                Err(format!("rewritten BX failed equivalence: {trace}"))
            }
            InvariantResult::Inconclusive { reason } => {
                Err(format!("rewritten BX equivalence inconclusive: {reason}"))
            }
            InvariantResult::Bounded { .. } => {
                Err("bounded evidence cannot justify a BX rewrite".into())
            }
        }
    }
}

/// Pair ports, register state and assertions by position. Only reset
/// values and update logic may change, not the identity of a signal.
fn comparison(
    reference: &ValidityModel<'_>,
    mut right: BlockTransition,
    callees: Callees<'_>,
) -> Result<BxInvariantProof, String> {
    fn layout(r: &Register) -> (&str, &Type) {
        (&r.name, &r.ty)
    }
    let left = &reference.step;
    if right.inputs != left.inputs
        || right.outputs != left.outputs
        || right.reset != left.reset
        || right
            .registers
            .iter()
            .map(layout)
            .ne(left.registers.iter().map(layout))
    {
        return Err("reset removal changed the transition interface".into());
    }
    if lift_assertions(&mut right.function)? != reference.assertions {
        return Err("reset removal changed the assertion interface".into());
    }
    let mut hardware = (*reference.hardware).clone();
    link(&mut hardware.package, &mut right.function, callees)?;
    reference.paired_proof(&right, Arc::new(hardware))
}

/// Link the right-hand transition beside the reference without colliding
/// with existing function names or node IDs.
fn link(package: &mut Package, function: &mut Fn, callees: Callees<'_>) -> Result<(), String> {
    match callees {
        Callees::Shared => {
            function.name = proof_function_name(package, "reset_candidate".into());
            rebase_fn_ids_in_place(function, package_max_emitted_node_id(package))
                .map_err(|e| e.to_string())?;
            package
                .members
                .push(PackageMember::Function(function.clone()));
        }
        Callees::Recompiled(rebuilt) => {
            let mut imported = package_with_reachable_callees(rebuilt, function)?;
            // The paired proof, not this imported function, sets the top.
            imported.top = None;
            let root = &function.name;
            let (_, names) =
                link_imported_functions(package, imported, std::slice::from_ref(root), &[])?;
            function.name = names[root].name.clone();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::reference_model;
    use super::*;
    use crate::{ResetBehavior, empty_package};
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
    use xlsynth_prover::clocked_tactics::InductionObligation;

    #[test]
    fn recompiled_transition_calls_its_own_helpers() -> Result<(), String> {
        let original = r#"fn observe(q: bool) -> bool { q }
pub block design(clk) -> bool {
    reg q: bool = false;
    q := false;
    observe(q)
}
"#;
        let model = reference_model(original)?;
        // If both transitions called the original helper, even the inverted
        // implementation would appear to preserve the output.
        for invert in [false, true] {
            let candidate = if invert {
                original.replace("{ q }", "{ !q }")
            } else {
                original.to_owned()
            };
            let package = crate::compile(
                &candidate,
                empty_package("design"),
                ResetBehavior::default(),
            )?;
            let (flat, step) = prepare_block_transition(&package, "design")?;
            let proof = comparison(&model, step, Callees::Recompiled(&flat))?;
            let query = proof.query(InductionObligation::Base, 1)?;
            let top = query.get_top_fn().ok_or("missing query")?;
            let inputs = vec![IrValue::bool(false); top.params.len()];
            let FnEvalResult::Success(result) = eval_fn_in_package(&query, top, &inputs) else {
                return Err("failed to evaluate reset comparison".into());
            };
            assert_eq!(result.value, IrValue::bool(!invert));
        }
        Ok(())
    }
}
