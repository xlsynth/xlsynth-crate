// SPDX-License-Identifier: Apache-2.0

//! Discover named BX proof targets in one checked module.

use std::cell::LazyCell;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;
use xlsynth_pir::ir::{NodePayload, Package, PackageMember};

use super::{BxInvariantCase, assertion_case, block_program, invariant_cases, validity};
use crate::test_runner::proof_bounds::{executed_callee, marked};
use crate::test_runner::{BxProofCase, compile_tests, prove};
use crate::{BxWarning, ImportOptions, ResetBehavior};

/// The proof family of a named root-module target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BxProofKind {
    Invariant,
    Assertions,
    Validity,
    QuickCheck,
}

/// Proof obligations in the root module, sharing one checked and lowered
/// design.
pub struct BxProofTargets {
    pub warnings: Vec<BxWarning>,
    pub invariants: Vec<BxInvariantCase>,
    pub assertions: Vec<BxInvariantCase>,
    pub validity: Vec<BxInvariantCase>,
    pub quickchecks: Vec<BxProofCase>,
}

impl BxProofTargets {
    pub fn is_empty(&self) -> bool {
        self.invariants.is_empty()
            && self.assertions.is_empty()
            && self.validity.is_empty()
            && self.quickchecks.is_empty()
    }
}

/// Propagate potential checks through calls and instances before flattening.
/// The assertion harness subsequently filters unobservable marked operations.
fn assertion_candidates(package: &Package) -> BTreeSet<&str> {
    let mut callers: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut pending = Vec::new();
    for member in &package.members {
        let graph = member.graph();
        let name = graph.name.as_str();
        for node in &graph.nodes {
            if matches!(node.payload, NodePayload::Assert { .. }) || marked(&node.payload) {
                pending.push(name);
            }
            if let Some(child) = executed_callee(node) {
                callers.entry(child).or_default().push(name);
            }
        }
        if let PackageMember::Block(block) = member {
            for child in block
                .instantiations
                .iter()
                .filter_map(|i| i.referenced_block())
            {
                callers.entry(child).or_default().push(name);
            }
        }
    }
    let mut candidates = BTreeSet::new();
    while let Some(name) = pending.pop() {
        if candidates.insert(name) {
            pending.extend(callers.remove(name).unwrap_or_default());
        }
    }
    candidates
}

/// Select root-file proofs by kind and source name before building harnesses.
/// Treat each concrete block as an independent entry point, not just the
/// package top. Imports contribute through calls.
pub fn prepare_proof_targets(
    source: &str,
    path: &Path,
    package: Package,
    reset: ResetBehavior,
    options: &ImportOptions<'_>,
    warnings_as_errors: bool,
    select: impl Fn(BxProofKind, &str) -> bool,
) -> Result<BxProofTargets, String> {
    let mut compiled = compile_tests(source, path, package, reset, options, warnings_as_errors)?;
    let hardware = Arc::new(compiled.clocked_package.unwrap_or(compiled.package));
    let checked = &compiled.checked;
    compiled
        .suite
        .invariants
        .retain(|p| select(BxProofKind::Invariant, &p.name));
    compiled
        .suite
        .programs
        .retain(|p| p.quickcheck_params.is_some() && select(BxProofKind::QuickCheck, &p.name));
    let invariants = invariant_cases(&compiled.suite.invariants, checked, &hardware, path, None)?;
    let quickchecks = prove::quickcheck_cases(
        compiled.suite.programs,
        checked,
        &hardware,
        path,
        reset.active_low,
    );
    // Build each index at most once, and only for scopes that need it.
    let candidates = LazyCell::new(|| assertion_candidates(&hardware.package));
    let blocks = LazyCell::new(|| {
        checked
            .blocks()
            .iter()
            .map(|block| (block.name.as_str(), block))
            .collect::<HashMap<_, _>>()
    });
    let mut assertions = Vec::new();
    let mut validity = Vec::new();
    for block in compiled.blocks {
        let contract = !block.validity.is_empty() && select(BxProofKind::Validity, &block.name);
        let direct = !block.is_parametric()
            && select(BxProofKind::Assertions, &block.name)
            && candidates.contains(block.name.as_str());
        if !direct && !contract {
            continue;
        }

        let program = block_program(&block, blocks.get(block.name.as_str()).copied());
        let failed = |reason| BxInvariantCase {
            name: block.name.clone(),
            proof: Err(reason),
        };
        if direct {
            let case = program
                .as_ref()
                .map_err(Clone::clone)
                .and_then(|program| assertion_case(program, checked, &hardware, path, None));
            if let Some(result) = case.transpose() {
                assertions.push(result.unwrap_or_else(failed));
            }
        }
        if contract {
            let case = program.and_then(|program| {
                validity::validity_case(checked, &hardware, program, &block.validity, path)
            });
            validity.push(case.unwrap_or_else(failed));
        }
    }
    Ok(BxProofTargets {
        warnings: compiled.warnings,
        invariants,
        assertions,
        validity,
        quickchecks,
    })
}
