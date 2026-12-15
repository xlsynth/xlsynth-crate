// SPDX-License-Identifier: Apache-2.0

//! Supply the clocked prover with BX signal names, input domains, and
//! instrumented hardware observations for direct and scripted proofs.

use std::collections::BTreeMap;

use xlsynth_pir::block_transition::BlockTransition;
use xlsynth_pir::ir::{Fn, Package, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder, InvokeSignature};
use xlsynth_prover::clocked_tactics::{
    Bindings, ClockedModel, Frame, FrameBudget, InductionObligation, InvariantTactic,
    ProofEnvironment,
};

use super::{
    BxInvariantProof, MAX_PROOF_WORK, conjunction, expanded_node_visits, invoke_pair,
    legal_stimulus,
};
use crate::check::{MAX_ELABORATION_DEPTH, MAX_TYPE_SIZE};
use crate::lower::LoweredModule;

impl ProofEnvironment for LoweredModule {
    fn package(&self) -> &Package {
        &self.package
    }
    fn resolve_function(&self, name: &str) -> Option<&Fn> {
        LoweredModule::resolve_function(self, name)
    }
    fn max_depth(&self) -> usize {
        MAX_ELABORATION_DEPTH
    }
    fn max_size(&self) -> usize {
        MAX_TYPE_SIZE
    }
    fn check_materialization(&self, ty: &Type) -> Result<(), String> {
        crate::typed::check_value_materialization(ty)
    }
}

impl ClockedModel for BxInvariantProof {
    fn transition(&self) -> &BlockTransition {
        &self.harness.transition
    }
    fn input_indices(&self) -> &[usize] {
        &self.harness.input_indices
    }
    fn tactic(&self) -> Option<&InvariantTactic> {
        self.tactic.as_ref()
    }

    fn children(&self) -> &BTreeMap<String, Self> {
        &self.children
    }

    fn has_lemmas(&self) -> bool {
        BxInvariantProof::has_lemmas(self)
    }

    fn base_covers_all_states(&self) -> bool {
        self.harness.scope == super::ProofScope::UniversalTransition
            && self.harness.reset_index.is_none()
            && !self.has_lemmas()
    }

    fn query(&self, kind: InductionObligation, depth: usize) -> Result<Package, String> {
        BxInvariantProof::query(self, kind, depth)
    }

    fn induct_query(&self, kind: InductionObligation) -> Result<Package, String> {
        BxInvariantProof::induct_query(self, kind)
    }

    fn replay(&self, depth: usize, values: &[xlsynth_pir::IrValue]) -> Result<String, String> {
        BxInvariantProof::replay(self, depth, values)
    }

    fn check_work(&self, query: &Package) -> Result<(), String> {
        let entry = query.get_top_fn().ok_or("missing obligation entry")?;
        if expanded_node_visits(query, &entry.name)? > MAX_PROOF_WORK {
            return Err("exceeds symbolic unrolling limit".into());
        }
        Ok(())
    }
    fn transition_package(&self) -> &Package {
        &self.transition_package
    }
    fn hardware(&self) -> &dyn ProofEnvironment {
        self.replay_hardware.as_ref()
    }
    fn work_limit(&self) -> usize {
        MAX_PROOF_WORK
    }

    /// Evaluate the same instrumented transition used by direct induction.
    fn sample(
        &self,
        entry: &Fn,
        builder: &mut FnBuilder,
        state: &[BValue],
        data: &[BValue],
        reset: Option<BValue>,
        budget: &mut FrameBudget,
    ) -> Result<Frame, String> {
        let h = &self.harness;
        if !h.output_predicates || h.transition.outputs.is_empty() {
            return Err("scripted induction requires Boolean invariant observations".into());
        }
        budget.remaining = budget
            .remaining
            .checked_sub(self.frame_work)
            .ok_or("compositional query exceeds symbolic unrolling limit")?;
        if state.len() != h.transition.registers.len()
            || data.len() != h.input_indices.len()
            || reset.is_some() != h.reset_index.is_some()
        {
            return Err("sample does not match the invariant interface".into());
        }
        let legal = legal_stimulus(
            builder,
            &h.program.params,
            data,
            &h.domains,
            &mut budget.remaining,
        )?;
        let mut args = vec![None; h.transition.inputs.len()];
        let mut bindings = Bindings::new();
        for ((param, &slot), &value) in h.program.params.iter().zip(&h.input_indices).zip(data) {
            args[slot] = Some(value);
            bindings.insert(format!("input.{}", param.name), value);
        }
        if let (Some(slot), Some(value)) = (h.reset_index, reset) {
            args[slot] = Some(value);
            bindings.insert("reset".into(), value);
        }
        for (reg, &value) in h.transition.registers.iter().zip(state) {
            bindings.insert(format!("state.{}", reg.name), value);
        }
        let mut args: Vec<_> = args
            .into_iter()
            .collect::<Option<_>>()
            .ok_or("missing transition input")?;
        args.extend_from_slice(state);
        let signature = InvokeSignature::from_function(entry).map_err(build_error)?;
        let sampled = invoke_pair(
            builder,
            &signature,
            &args,
            &self.checks.choices,
            budget.next_sample(),
        )
        .map_err(build_error)?;
        let outputs = h.transition.outputs.len();
        let fields = outputs + state.len();
        let mut observations = Vec::with_capacity(outputs);
        let mut next_state = Vec::with_capacity(state.len());
        let mut edge_checks = Vec::new();
        for i in 0..fields {
            let value = builder
                .tuple_index(sampled.normal, i)
                .map_err(build_error)?;
            if i < outputs {
                let observed = match sampled.arbitrary {
                    Some(alternate) => {
                        let other = builder.tuple_index(alternate, i).map_err(build_error)?;
                        builder.and(value, other).map_err(build_error)?
                    }
                    None => value,
                };
                observations.push(observed);
            } else {
                next_state.push(value);
                if let Some(alternate) = sampled.arbitrary
                    && h.transition.registers[i - outputs].ty.checked_bit_count() != Some(0)
                {
                    let other = builder.tuple_index(alternate, i).map_err(build_error)?;
                    edge_checks.push(builder.eq(value, other).map_err(build_error)?);
                }
            }
        }
        if self.checks.assertion_index.is_some() {
            let asserted_reset = match (reset, &h.transition.reset) {
                (Some(level), Some(info)) if info.active_low => {
                    Some(builder.not(level).map_err(build_error)?)
                }
                _ => reset,
            };
            for result in std::iter::once(sampled.normal).chain(sampled.arbitrary) {
                edge_checks.extend(
                    self.checks
                        .edge_assertion(builder, result, asserted_reset)
                        .map_err(build_error)?,
                );
            }
        }
        let property = observations[0];
        bindings.insert("property".into(), property);
        for (lemma, &value) in h.program.lemmas.iter().zip(&observations[1..]) {
            bindings.insert(format!("lemma.{}", lemma.name), value);
        }
        Ok(Frame {
            bindings,
            next_state,
            legal,
            property,
            relation: conjunction(builder, &observations[1..]).map_err(build_error)?,
            edge_ok: conjunction(builder, &edge_checks).map_err(build_error)?,
        })
    }
}

fn build_error(error: BuilderError) -> String {
    error.to_string()
}
