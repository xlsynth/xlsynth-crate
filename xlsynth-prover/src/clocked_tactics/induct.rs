// SPDX-License-Identifier: Apache-2.0

//! Certify independent theorems and transfers before exposing their facts to
//! the initialization, preservation, and property goals of clocked induction.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Fn, NodePayload, Package, PackageMember, Type};
use xlsynth_pir::ir_builder::{BuilderError, FnBuilder};
use xlsynth_pir::ir_rebase_ids::{package_max_emitted_node_id, rebase_fn_ids_in_place};

use super::InductionObligation::{Base, LemmaStep, PropertyStep};
use super::check::{Solver, check_direct};
use super::rules::RuleContext;
use super::{
    ClockedModel, FrameBudget, InductionObligation, InvariantMode, InvariantQueryResult,
    InvariantResult, Rule, Subgoals, Theorem, Transfer, transfer,
};
use crate::ir_tactics::{CheckedTheorems, Obligations, discharge, implication};
use crate::prover::types::BoolPropertyResult;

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
    proof: &dyn ClockedModel,
    prefix: &str,
) -> Result<String, String> {
    let transition = proof.transition_package();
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

/// Build the sequent for one induction obligation using fresh legal inputs at
/// each observation. Only an already certified transfer supplies a sample fact.
fn induction_queries<'p>(
    parent: &dyn ClockedModel,
    entry: &Fn,
    obligation: InductionObligation,
    rule: &Rule,
    theorems: &CheckedTheorems<'p>,
    transfers: &BTreeMap<String, Transfer>,
) -> Result<impl IntoIterator<Item = Result<(String, Package), String>> + use<'p>, String> {
    let h = parent;
    let package = theorems.package();
    let cold_reset = obligation == Base && h.transition().reset.is_some();
    let two_samples = cold_reset || obligation == LemmaStep;
    let mut builder = FnBuilder::new(&query_name(package, "bx_induct_subgoal"));
    let state = h
        .transition()
        .registers
        .iter()
        .enumerate()
        .map(|(i, r)| builder.param(&format!("state_{i}"), r.ty.clone()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(build_error)?;
    let mut frames = Vec::new();
    for t in 0..=usize::from(two_samples) {
        let data = h
            .input_indices()
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                builder.param(
                    &format!("frame_{t}_input_{i}"),
                    h.transition().inputs[*slot].ty.clone(),
                )
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(build_error)?;
        let reset = (h.transition().reset.is_some() && !(t == 0 && cold_reset))
            .then(|| builder.param(&format!("frame_{t}_reset"), Type::Bits(1)))
            .transpose()
            .map_err(build_error)?;
        frames.push((data, reset));
    }
    if cold_reset {
        let reset = h.transition().reset.as_ref().ok_or("missing reset")?;
        frames[0].1 = Some(
            builder
                .literal(IrValue::bool(!reset.active_low))
                .map_err(build_error)?,
        );
    }
    let mut budget = FrameBudget::new(parent.work_limit());
    let first = parent.sample(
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
            parent.sample(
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
                parent.hardware(),
                &observed.bindings,
                transfer,
            )?;
            facts.insert((name.clone(), point.to_owned()), fact);
        }
    }
    let mut obligations = Obligations::new(theorems);
    if cold_reset {
        // The first matched observation follows this edge. Its guarantee
        // cannot establish the validity of the edge that produced it.
        let reset_ok = implication(&mut builder, &[first.legal], first.edge_ok)?;
        obligations.require("initial reset edge".into(), reset_ok);
    }
    let rule = rule.lower(
        &mut builder,
        parent.hardware(),
        &bindings,
        &mut RuleContext::Induct(&facts),
        "goal",
    )?;
    obligations.prove("", &rule, &mut builder, &assumptions, goal)?;
    obligations.queries(builder)
}

/// Check every certificate before exposing its conclusion to a consumer.
pub(super) fn check_plan<M: ClockedModel>(
    parent: &M,
    subgoals: &Subgoals,
    theorems: &BTreeMap<String, Theorem>,
    transfers: &BTreeMap<String, Transfer>,
    max_depth: NonZeroUsize,
    solve: &mut Solver<'_>,
) -> Result<InvariantResult, String> {
    let children = parent.children();
    let hardware = parent.hardware();
    let source = hardware.package();
    let mut package = Package {
        name: source.name.clone(),
        file_table: source.file_table.clone(),
        members: source
            .members
            .iter()
            .filter(|m| matches!(m, PackageMember::Function(_)))
            .cloned()
            .collect(),
        top: None,
    };
    let parent_entry = append_transition(&mut package, parent, "bx_induct_parent")?;
    let mut child_entries = BTreeMap::new();
    for (i, (name, child)) in children.iter().enumerate() {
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
    let mut definitions = Vec::new();
    for (i, (name, declaration)) in theorems.iter().enumerate() {
        let function = query_name(&package, &format!("bx_theorem_{i}"));
        let definition = declaration
            .lower(hardware, &mut package, function)
            .map_err(|e| format!("theorem '{name}': {e}"))?;
        definitions.push((name, definition));
    }
    let mut checked = CheckedTheorems::empty(&package);
    let mut solve_leaf = |query: &Package| {
        if let Err(error) = parent.check_work(query) {
            return BoolPropertyResult::Error(error);
        }
        match solve(query) {
            Ok(InvariantQueryResult::Proved) => BoolPropertyResult::Proved,
            Ok(InvariantQueryResult::Counterexample(_)) => {
                BoolPropertyResult::Inconclusive("obligation remains open".into())
            }
            Ok(InvariantQueryResult::Inconclusive(reason)) => {
                BoolPropertyResult::Inconclusive(reason)
            }
            Err(error) => BoolPropertyResult::Error(error),
        }
    };
    for (name, definition) in definitions {
        if let Some(reason) = checked.check(name, definition, &mut solve_leaf)? {
            return Ok(InvariantResult::Inconclusive { reason });
        }
    }
    for (name, transfer) in transfers {
        let child = children
            .get(&transfer.child)
            .ok_or_else(|| format!("missing child '{}'", transfer.child))?;
        let queries = transfer::transfer_queries(
            parent,
            child,
            &checked,
            &parent_entry,
            &child_entries[&transfer.child],
            transfer,
        )
        .map_err(|e| format!("transfer '{name}': {e}"))?;
        if let Some(reason) = discharge(&format!("transfer '{name}'"), queries, &mut solve_leaf)? {
            return Ok(InvariantResult::Inconclusive { reason });
        }
    }
    let entry = package
        .get_fn(&parent_entry)
        .ok_or("missing parent transition")?;
    for (kind, label, rule) in [
        (
            InductionObligation::Base,
            "Induct reset establishment",
            &subgoals.initialization,
        ),
        (
            InductionObligation::LemmaStep,
            "Induct clock preservation",
            &subgoals.preservation,
        ),
        (
            InductionObligation::PropertyStep,
            "Induct property implication",
            &subgoals.property,
        ),
    ] {
        let queries = induction_queries(parent, entry, kind, rule, &checked, transfers)
            .map_err(|e| format!("{label}: {e}"))?;
        if let Some(reason) = discharge(label, queries, &mut solve_leaf)? {
            return Ok(InvariantResult::Inconclusive { reason });
        }
    }
    Ok(InvariantResult::Proved { depth: 1 })
}
