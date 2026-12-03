// SPDX-License-Identifier: Apache-2.0

//! Construct and discharge compositional induction obligations on BX harnesses.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use xlsynth_pir::IrValue;
use xlsynth_pir::dce::remove_dead_nodes_in_package;
use xlsynth_pir::ir::{Fn, NodePayload, Package, PackageMember, Type};
use xlsynth_pir::ir_builder::{BValue, BuilderError, FnBuilder};
use xlsynth_pir::ir_inline::package_with_reachable_callees;
use xlsynth_pir::ir_rebase_ids::{package_max_emitted_node_id, rebase_fn_ids_in_place};

use super::rules::{self, Rule, RuleLeaf, Theorem};
use super::terms::Bindings;
use super::transfer::{self, Transfer};
use super::{
    BxInvariantObligation,
    BxInvariantObligation::{Base, LemmaStep, PropertyStep},
    BxInvariantProof, MAX_PROOF_WORK, conjunction, expanded_node_visits, legal_stimulus,
};
use crate::invariant_prover::{
    InvariantMode, InvariantQueryResult, InvariantResult, Solver, Subgoals, check_direct,
};

/// Values observed before the active edge and the state written by that edge.
pub(super) struct Sample {
    pub bindings: Bindings,
    pub next_state: Vec<BValue>,
    pub legal: BValue,
    pub edge_ok: BValue,
    pub property: BValue,
    pub relation: BValue,
}

/// Evaluate the same instrumented transition used by direct induction.
pub(super) fn sample(
    proof: &BxInvariantProof,
    entry: &Fn,
    builder: &mut FnBuilder,
    state: &[BValue],
    data: &[BValue],
    reset: Option<BValue>,
    budget: &mut usize,
) -> Result<Sample, String> {
    let h = &proof.harness;
    *budget = budget
        .checked_sub(proof.frame_work)
        .ok_or("compositional query exceeds symbolic unrolling limit")?;
    if state.len() != h.transition.registers.len()
        || data.len() != h.input_indices.len()
        || reset.is_some() != h.reset_index.is_some()
    {
        return Err("sample does not match the invariant interface".into());
    }
    let legal = legal_stimulus(builder, &h.program.params, data, &h.domains, budget)?;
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
    let result = builder.invoke(entry, &args).map_err(build_error)?;
    let outputs = h.transition.outputs.len();
    let fields = outputs + state.len();
    let mut observations = Vec::with_capacity(outputs);
    let mut next_state = Vec::with_capacity(state.len());
    let mut edge_checks = Vec::new();
    for i in 0..fields {
        let value = builder.tuple_index(result, i).map_err(build_error)?;
        let validity = proof
            .has_bounds
            .then(|| builder.tuple_index(result, fields + i))
            .transpose()
            .map_err(build_error)?;
        if i < outputs {
            let observed = match validity {
                Some(ok) => builder.and(value, ok).map_err(build_error)?,
                None => value,
            };
            observations.push(observed);
        } else {
            next_state.push(value);
            edge_checks.extend(validity);
        }
    }
    let property = observations[0];
    bindings.insert("property".into(), property);
    for (lemma, &value) in h.program.lemmas.iter().zip(&observations[1..]) {
        bindings.insert(format!("lemma.{}", lemma.name), value);
    }
    Ok(Sample {
        bindings,
        next_state,
        legal,
        property,
        relation: conjunction(builder, &observations[1..]).map_err(build_error)?,
        edge_ok: conjunction(builder, &edge_checks).map_err(build_error)?,
    })
}

fn build_error(e: BuilderError) -> String {
    e.to_string()
}

pub(super) fn query_name(package: &Package, base: &str) -> String {
    let mut name = base.to_owned();
    while package.get_fn(&name).is_some() || package.get_block(&name).is_some() {
        name.push('_');
    }
    name
}

/// Each harness has its own bounds-instrumented callees. Keep those separate
/// from the original functions that proof expressions can call.
fn append_transition(
    package: &mut Package,
    proof: &BxInvariantProof,
    prefix: &str,
) -> Result<String, String> {
    let transition = &proof.transition_package;
    let mut occupied: BTreeSet<_> = package
        .members
        .iter()
        .map(|m| m.graph().name.clone())
        .collect();
    let mut names = BTreeMap::new();
    for member in &transition.members {
        let old = &member.graph().name;
        let mut name = format!("{prefix}_{old}");
        while !occupied.insert(name.clone()) {
            name.push('_');
        }
        names.insert(old.clone(), name);
    }
    let base = package_max_emitted_node_id(package);
    for member in &transition.members {
        let PackageMember::Function(f) = member else {
            return Err("expected a functional transition".into());
        };
        let mut f = f.clone();
        f.name = names[&f.name].clone();
        for node in &mut f.nodes {
            let callee = match &mut node.payload {
                NodePayload::Invoke { to_apply, .. } | NodePayload::Map { to_apply, .. } => {
                    to_apply
                }
                NodePayload::CountedFor { body, .. } => body,
                _ => continue,
            };
            *callee = names
                .get(callee)
                .ok_or_else(|| format!("missing transition callee '{callee}'"))?
                .clone();
        }
        rebase_fn_ids_in_place(&mut f, base).map_err(|e| e.to_string())?;
        package.members.push(PackageMember::Function(f));
    }
    let top = transition.get_top_fn().ok_or("missing transition entry")?;
    Ok(names[&top.name].clone())
}

/// Generate a separate Boolean query for each leaf so an open obligation has
/// a stable name. The leaves share the same sampled signals and assumptions.
fn leaf_queries(
    package: &Package,
    mut builder: FnBuilder,
    leaves: Vec<RuleLeaf>,
) -> Result<impl Iterator<Item = Result<(String, Package), String>> + '_, String> {
    let fields: Vec<_> = leaves.iter().map(|leaf| leaf.predicate).collect();
    let tuple = builder.tuple(&fields).map_err(build_error)?;
    let mut function = builder
        .build_in_package(tuple, package)
        .map_err(build_error)?;
    let ret = function.ret_node_ref.ok_or("missing proof leaves")?;
    let NodePayload::Tuple(fields) = &function.get_node(ret).payload else {
        return Err("expected a tuple of proof leaves".into());
    };
    let fields = fields.clone();
    function.ret_ty = Type::Bits(1);
    Ok(leaves.into_iter().zip(fields).map(move |(leaf, field)| {
        function.ret_node_ref = Some(field);
        let projected = remove_dead_nodes_in_package(package, &function)?;
        Ok((
            leaf.label,
            package_with_reachable_callees(package, &projected)?,
        ))
    }))
}

/// Build the sequent for one induction obligation using fresh legal inputs at
/// each observation. Only an already certified transfer supplies a sample fact.
pub(super) fn induction_queries<'p>(
    parent: &BxInvariantProof,
    entry: &Fn,
    package: &'p Package,
    obligation: BxInvariantObligation,
    rule: &Rule,
    theorems: &BTreeMap<String, Theorem>,
    transfers: &BTreeMap<String, Transfer>,
) -> Result<impl Iterator<Item = Result<(String, Package), String>> + use<'p>, String> {
    let h = &parent.harness;
    let cold_reset = obligation == Base && h.reset_index.is_some();
    let two_samples = cold_reset || obligation == LemmaStep;
    let mut builder = FnBuilder::new(&query_name(package, "bx_induct_subgoal"));
    let state = h
        .transition
        .registers
        .iter()
        .enumerate()
        .map(|(i, r)| builder.param(&format!("state_{i}"), r.ty.clone()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(build_error)?;
    let mut frames = Vec::new();
    for t in 0..=usize::from(two_samples) {
        let data = h
            .input_indices
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                builder.param(
                    &format!("frame_{t}_input_{i}"),
                    h.transition.inputs[*slot].ty.clone(),
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(build_error)?;
        let reset = (h.reset_index.is_some() && !(t == 0 && cold_reset))
            .then(|| builder.param(&format!("frame_{t}_reset"), Type::Bits(1)))
            .transpose()
            .map_err(build_error)?;
        frames.push((data, reset));
    }
    if cold_reset {
        let reset = h.transition.reset.as_ref().ok_or("missing reset")?;
        frames[0].1 = Some(
            builder
                .literal(IrValue::bool(!reset.active_low))
                .map_err(build_error)?,
        );
    }
    let mut budget = MAX_PROOF_WORK;
    let first = sample(
        parent,
        entry,
        &mut builder,
        &state,
        &frames[0].0,
        frames[0].1,
        &mut budget,
    )?;
    let last = frames
        .get(1)
        .map(|(data, reset)| {
            sample(
                parent,
                entry,
                &mut builder,
                &first.next_state,
                data,
                *reset,
                &mut budget,
            )
        })
        .transpose()?;
    let conclusion = last.as_ref().unwrap_or(&first);
    let mut assumptions = vec![first.legal];
    assumptions.extend(last.as_ref().map(|s| s.legal));
    if obligation != Base {
        assumptions.push(first.relation);
    }
    let goal = if obligation == PropertyStep {
        builder
            .and(conclusion.property, conclusion.edge_ok)
            .map_err(build_error)?
    } else {
        conclusion.relation
    };
    let mut bindings = conclusion.bindings.clone();
    let mut facts = BTreeMap::new();
    let current = if cold_reset { conclusion } else { &first };
    let next = if obligation == LemmaStep {
        last.as_ref()
    } else {
        None
    };
    for (point, observed) in [("current", Some(current)), ("next", next)] {
        let Some(observed) = observed else {
            continue;
        };
        for (name, &value) in &observed.bindings {
            bindings.insert(format!("{point}.{name}"), value);
        }
        for (name, transfer) in transfers {
            let fact = transfer::consumer_fact(
                &mut builder,
                &parent.replay_hardware,
                &observed.bindings,
                transfer,
            )?;
            facts.insert((name.clone(), point.to_owned()), fact);
        }
    }
    let mut leaves = Vec::new();
    if cold_reset {
        // The first matched observation follows this edge. Its guarantee
        // cannot establish the validity of the edge that produced it.
        let skip = builder.not(first.legal).map_err(build_error)?;
        leaves.push(RuleLeaf {
            label: "initial reset edge".into(),
            predicate: builder.or(skip, first.edge_ok).map_err(build_error)?,
        });
    }
    leaves.extend(rules::compile_rule(
        rule,
        &mut builder,
        &parent.replay_hardware,
        &bindings,
        &assumptions,
        goal,
        theorems,
        &facts,
    )?);
    leaf_queries(package, builder, leaves)
}

/// Check every certificate before exposing its conclusion to a consumer.
pub(crate) fn check_plan(
    parent: &BxInvariantProof,
    subgoals: &Subgoals,
    theorems: &BTreeMap<String, Theorem>,
    transfers: &BTreeMap<String, Transfer>,
    max_depth: NonZeroUsize,
    solve: &mut Solver<'_>,
) -> Result<InvariantResult, String> {
    let hardware = &parent.replay_hardware;
    let mut package = Package {
        name: hardware.package.name.clone(),
        file_table: hardware.package.file_table.clone(),
        members: hardware
            .package
            .members
            .iter()
            .filter(|m| matches!(m, PackageMember::Function(_)))
            .cloned()
            .collect(),
        top: None,
    };
    let parent_entry = append_transition(&mut package, parent, "bx_induct_parent")?;
    let mut child_entries = BTreeMap::new();
    for (i, (name, child)) in parent.children.iter().enumerate() {
        let result = check_direct(child, InvariantMode::Induction, max_depth, solve)?;
        if !matches!(result, InvariantResult::Proved { .. }) {
            return Ok(InvariantResult::Inconclusive {
                reason: format!("child invariant '{name}': {result:?}"),
            });
        }
        child_entries.insert(
            name.clone(),
            append_transition(&mut package, child, &format!("bx_induct_child_{i}"))?,
        );
    }
    if let Some(open) = discharge("theorem", rules::theorem_queries(theorems, hardware), solve)? {
        return Ok(open);
    }
    for (name, transfer) in transfers {
        let child = parent
            .children
            .get(&transfer.child)
            .ok_or_else(|| format!("missing child '{}'", transfer.child))?;
        let queries = transfer::transfer_queries(
            parent,
            child,
            &package,
            &parent_entry,
            &child_entries[&transfer.child],
            transfer,
        )
        .map_err(|e| format!("transfer '{name}': {e}"))?;
        if let Some(open) = discharge(
            &format!("transfer '{name}'"),
            queries.into_iter().map(Ok),
            solve,
        )? {
            return Ok(open);
        }
    }
    let entry = package
        .get_fn(&parent_entry)
        .ok_or("missing parent transition")?;
    for (kind, label, rule) in [
        (
            BxInvariantObligation::Base,
            "Induct reset establishment",
            &subgoals.initialization,
        ),
        (
            BxInvariantObligation::LemmaStep,
            "Induct clock preservation",
            &subgoals.preservation,
        ),
        (
            BxInvariantObligation::PropertyStep,
            "Induct property implication",
            &subgoals.property,
        ),
    ] {
        let queries = induction_queries(parent, entry, &package, kind, rule, theorems, transfers)
            .map_err(|e| format!("{label}: {e}"))?;
        if let Some(open) = discharge(label, queries, solve)? {
            return Ok(open);
        }
    }
    Ok(InvariantResult::Proved { depth: 1 })
}

fn discharge(
    label: &str,
    queries: impl Iterator<Item = Result<(String, Package), String>>,
    solve: &mut Solver<'_>,
) -> Result<Option<InvariantResult>, String> {
    for query in queries {
        let (leaf, query) = query?;
        let entry = query.get_top_fn().ok_or("missing obligation entry")?;
        if expanded_node_visits(&query, &entry.name)? > MAX_PROOF_WORK {
            return Err(format!("{label} {leaf}: exceeds symbolic unrolling limit"));
        }
        let reason = match solve(&query).map_err(|e| format!("{label} {leaf}: {e}"))? {
            InvariantQueryResult::Proved => continue,
            InvariantQueryResult::Counterexample(_) => "obligation remains open".to_owned(),
            InvariantQueryResult::Inconclusive(reason) => reason,
        };
        return Ok(Some(InvariantResult::Inconclusive {
            reason: format!("{label} {leaf}: {reason}"),
        }));
    }
    Ok(None)
}
