// SPDX-License-Identifier: Apache-2.0

//! Bounded checking and k-induction for clocked BX invariants.

use std::collections::BTreeMap;
use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

use serde::Deserialize;
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::Package;
use xlsynth_prover::prover::Prover;
use xlsynth_prover::prover::types::{BoolPropertyResult, ProverFn};

use crate::BxInvariantObligation::{Base, LemmaStep, PropertyStep};
use crate::test_runner::invariant::composition;
pub use crate::test_runner::invariant::{
    rules::{Rule, Sample, Theorem},
    terms::ProofExpr,
    transfer::{EdgeCorrespondence, FixedIndex, History, RegisterGroup, Transfer},
};
use crate::{
    BxInvariantProof, BxInvariantSuite, ImportOptions, ResetBehavior, empty_package,
    prepare_invariant_proofs,
};

/// Selects a bounded prefix from reset or an unbounded proof by induction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvariantMode {
    Bmc,
    Induction,
}

/// A proof strategy for the original Boolean result of one BX invariant.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(tag = "tactic", deny_unknown_fields)]
pub enum InvariantTactic {
    /// The conjunction of the named `#[lemma]` observations is inductive and
    /// implies the property. An empty conjunction is true.
    Induct {
        /// Optional license header for a checked-in tactic file.
        #[serde(rename = "_spdx", default)]
        spdx: Option<String>,
        lemmas: Vec<String>,
        #[serde(default)]
        subgoals: Subgoals,
        #[serde(default)]
        theorems: BTreeMap<String, Theorem>,
        #[serde(default)]
        transfers: BTreeMap<String, Transfer>,
    },
}

/// Proofs of the three induction obligations. Each defaults to a solver query.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Subgoals {
    #[serde(default)]
    pub initialization: Rule,
    #[serde(default)]
    pub preservation: Rule,
    #[serde(default)]
    pub property: Rule,
}

/// A root invariant named by its BX declaration and its optional proof tactic.
#[derive(Clone, Copy)]
pub struct InvariantSelection<'a> {
    pub name: &'a str,
    pub tactic: Option<&'a InvariantTactic>,
}

/// Result of asking the solver whether the Boolean top function is universally
/// true.
pub enum InvariantQueryResult {
    Proved,
    Counterexample(Vec<IrValue>),
    Inconclusive(String),
}

/// An unbounded proof, bounded success, reachable failure, or an open
/// obligation.
#[derive(Debug, PartialEq, Eq)]
pub enum InvariantResult {
    Proved { depth: usize },
    Bounded { cycles: usize },
    Disproved { trace: String },
    Inconclusive { reason: String },
}

/// The outcome of checking one named invariant, including solver execution
/// errors.
#[derive(Debug)]
pub struct NamedInvariantResult {
    pub name: String,
    pub result: Result<InvariantResult, String>,
}

/// Results for every invariant in a BX file, in declaration order.
#[derive(Debug)]
pub struct InvariantReport {
    pub properties: Vec<NamedInvariantResult>,
}

impl InvariantReport {
    /// Requires a nonempty suite with exactly the expected names in declaration
    /// order, each proved by induction.
    pub fn require_all_proved(&self, expected: &[&str]) -> Result<(), String> {
        if self.properties.is_empty() {
            return Err("no #[invariant] blocks".into());
        }
        let names: Vec<_> = self
            .properties
            .iter()
            .map(|case| case.name.as_str())
            .collect();
        if names != expected {
            return Err(format!("expected invariants {expected:?}, found {names:?}"));
        }
        for case in &self.properties {
            let diagnostic = match &case.result {
                Ok(InvariantResult::Proved { .. }) => continue,
                Ok(InvariantResult::Bounded { cycles }) => {
                    format!("passed only {cycles} bounded cycles")
                }
                Ok(InvariantResult::Disproved { trace }) => format!("disproved\n{trace}"),
                Ok(InvariantResult::Inconclusive { reason }) => format!("inconclusive: {reason}"),
                Err(error) => format!("error: {error}"),
            };
            return Err(format!("invariant {}: {diagnostic}", case.name));
        }
        Ok(())
    }
}

/// Checks the root file's invariants by induction with active-high synchronous
/// reset, no prelinked IR, and warnings treated as errors. Imports can use the
/// file's directory as well as the supplied search paths.
pub fn prove_invariant_file(
    path: &Path,
    imports: &ImportOptions<'_>,
    prover: &dyn Prover,
    max_depth: NonZeroUsize,
) -> Result<InvariantReport, String> {
    let source = fs::read_to_string(path)
        .map_err(|e| format!("failed to read BX file '{}': {e}", path.display()))?;
    let mut imports = imports.clone();
    if let Some(parent) = path.parent()
        && !imports.additional_search_paths.contains(&parent)
    {
        imports.additional_search_paths.push(parent);
    }
    let suite = prepare_invariant_proofs(
        &source,
        path,
        empty_package("design"),
        ResetBehavior::default(),
        &imports,
        true,
    )?;
    let results = check_invariant_suite(suite, prover, InvariantMode::Induction, max_depth)
        .map_err(|e| format!("{e} in {}", path.display()))?;
    Ok(InvariantReport {
        properties: results.collect(),
    })
}

/// Runs a prepared suite in source order. Each iteration checks one property
/// so callers can report progress and retain individual diagnostics.
pub fn check_invariant_suite(
    suite: BxInvariantSuite,
    prover: &dyn Prover,
    mode: InvariantMode,
    max_depth: NonZeroUsize,
) -> Result<impl Iterator<Item = NamedInvariantResult> + '_, String> {
    if suite.properties.is_empty() {
        return Err("no #[invariant] blocks".into());
    }
    Ok(suite.properties.into_iter().map(move |case| {
        let result = match case.proof {
            Ok(property) => {
                check_invariant(&property, mode, max_depth, |pkg| solve_query(pkg, prover))
            }
            Err(reason) => Ok(InvariantResult::Inconclusive { reason }),
        };
        NamedInvariantResult {
            name: case.name,
            result,
        }
    }))
}

/// Solves one Boolean obligation, preserving argument order for trace replay.
fn solve_query(package: &Package, prover: &dyn Prover) -> Result<InvariantQueryResult, String> {
    let top = package
        .get_top_fn()
        .ok_or("invariant query has no top function")?;
    match prover.prove_ir_fn_quickcheck(&ProverFn::new(top, Some(package))) {
        BoolPropertyResult::Proved => Ok(InvariantQueryResult::Proved),
        BoolPropertyResult::Disproved { inputs, .. } => Ok(InvariantQueryResult::Counterexample(
            inputs.into_iter().map(|input| input.value).collect(),
        )),
        BoolPropertyResult::Inconclusive(reason) => Ok(InvariantQueryResult::Inconclusive(reason)),
        BoolPropertyResult::Error(error) | BoolPropertyResult::ToolchainDisproved(error) => {
            Err(error)
        }
    }
}

/// Check that reset establishes the relation, one clock preserves it, and it
/// implies the original property at every legal sample.
fn check_induct(
    property: &BxInvariantProof,
    lemmas: &[String],
    mut solve: impl FnMut(&Package) -> Result<InvariantQueryResult, String>,
) -> Result<InvariantResult, String> {
    for (obligation, label) in [
        (Base, "Induct reset establishment"),
        (LemmaStep, "Induct clock preservation"),
        (PropertyStep, "Induct property implication"),
    ] {
        let result = match property.induct_query(obligation) {
            Ok(query) => solve(&query).map_err(|e| format!("{label}: {e}"))?,
            Err(reason) => InvariantQueryResult::Inconclusive(reason),
        };
        let reason = match result {
            InvariantQueryResult::Proved => continue,
            InvariantQueryResult::Counterexample(_) => {
                // Even a reachable failure of the proposed relation can leave
                // the original property true.
                format!("failed for lemmas {lemmas:?}")
            }
            InvariantQueryResult::Inconclusive(reason) => reason,
        };
        return Ok(InvariantResult::Inconclusive {
            reason: format!("{label}: {reason}"),
        });
    }
    Ok(InvariantResult::Proved { depth: 1 })
}

/// Checks initialized prefixes and establishes every helper before using it
/// to strengthen the main induction step. Only a base witness is reachable.
pub fn check_invariant(
    property: &BxInvariantProof,
    mode: InvariantMode,
    max_depth: NonZeroUsize,
    mut solve: impl FnMut(&Package) -> Result<InvariantQueryResult, String>,
) -> Result<InvariantResult, String> {
    if let Some(InvariantTactic::Induct {
        lemmas,
        subgoals,
        theorems,
        transfers,
        ..
    }) = &property.tactic
    {
        if mode == InvariantMode::Bmc {
            return Err("Induct requires induction mode".into());
        }
        if subgoals == &Subgoals::default() && theorems.is_empty() && transfers.is_empty() {
            return check_induct(property, lemmas, solve);
        }
        return composition::check_plan(
            property, subgoals, theorems, transfers, max_depth, &mut solve,
        );
    }
    check_direct(property, mode, max_depth, &mut solve)
}

pub(crate) type Solver<'a> = dyn FnMut(&Package) -> Result<InvariantQueryResult, String> + 'a;

/// Independently prove a harness from its own transition and observations.
pub(crate) fn check_direct(
    property: &BxInvariantProof,
    mode: InvariantMode,
    max_depth: NonZeroUsize,
    solve: &mut Solver<'_>,
) -> Result<InvariantResult, String> {
    let mut helpers_proved = !property.has_lemmas();
    let last = max_depth.get();
    let first = if mode == InvariantMode::Bmc { last } else { 1 };
    for depth in first..=last {
        for obligation in [Base, LemmaStep, PropertyStep] {
            if matches!(obligation, LemmaStep) && helpers_proved {
                continue;
            }
            let query = match property.query(obligation, depth) {
                Ok(query) => query,
                Err(reason) => return Ok(InvariantResult::Inconclusive { reason }),
            };
            match solve(&query)? {
                InvariantQueryResult::Proved => match obligation {
                    Base if mode == InvariantMode::Bmc => {
                        return Ok(InvariantResult::Bounded { cycles: depth });
                    }
                    Base => {
                        // The initialized prefix establishes the base for both
                        // steps.
                    }
                    LemmaStep => helpers_proved = true,
                    PropertyStep => return Ok(InvariantResult::Proved { depth }),
                },
                InvariantQueryResult::Counterexample(inputs) => {
                    if matches!(obligation, Base) {
                        let trace = property
                            .replay(depth, &inputs)
                            .map_err(|e| format!("counterexample replay failed: {e}"))?;
                        return Ok(InvariantResult::Disproved { trace });
                    }
                    // The step began in arbitrary state. Increase k and check
                    // the base again.
                    break;
                }
                InvariantQueryResult::Inconclusive(reason) => {
                    return Ok(InvariantResult::Inconclusive { reason });
                }
            }
        }
    }
    let open = if helpers_proved {
        "property"
    } else {
        "lemma group"
    };
    Ok(InvariantResult::Inconclusive {
        reason: format!("{open} induction step remains open at k={last}"),
    })
}

#[cfg(test)]
mod tests {
    use std::{error::Error, fs, num::NonZeroUsize};

    use tempfile::tempdir;
    use xlsynth_prover::prover::{SolverChoice, prover_for_choice};

    use super::{InvariantReport, InvariantResult, NamedInvariantResult, prove_invariant_file};
    use crate::ImportOptions;

    #[test]
    fn file_helper_resolves_sibling_import_and_reports_empty_suite() -> Result<(), Box<dyn Error>> {
        let dir = tempdir()?;
        fs::write(
            dir.path().join("sibling.x"),
            "pub fn identity(x: bool) -> bool { x }",
        )?;
        let root = dir.path().join("root.bx");
        fs::write(
            &root,
            "use sibling::identity; fn passthrough(x: bool) -> bool { identity(x) }",
        )?;
        let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
        let result = prove_invariant_file(
            &root,
            &ImportOptions::default(),
            prover.as_ref(),
            NonZeroUsize::MIN,
        );
        assert_eq!(
            result.unwrap_err(),
            format!("no #[invariant] blocks in {}", root.display())
        );
        Ok(())
    }

    #[test]
    fn require_all_proved_checks_property_coverage() {
        let mut report = InvariantReport { properties: vec![] };
        assert!(report.require_all_proved(&[]).is_err());
        report.properties.push(NamedInvariantResult {
            name: "order".into(),
            result: Ok(InvariantResult::Proved { depth: 1 }),
        });
        assert!(report.require_all_proved(&["order"]).is_ok());
        assert!(report.require_all_proved(&["order", "fairness"]).is_err());
        assert!(report.require_all_proved(&["fairness"]).is_err());
        assert!(report.require_all_proved(&[]).is_err());
    }

    #[test]
    fn require_all_proved_rejects_unproved_results_with_their_diagnostics() {
        for (result, expected) in [
            (
                Ok(InvariantResult::Bounded { cycles: 8 }),
                "passed only 8 bounded cycles",
            ),
            (
                Ok(InvariantResult::Disproved {
                    trace: "cycle 0\ncycle 1".into(),
                }),
                "disproved\ncycle 0\ncycle 1",
            ),
            (
                Ok(InvariantResult::Inconclusive {
                    reason: "step open".into(),
                }),
                "inconclusive: step open",
            ),
            (Err("solver failed".into()), "error: solver failed"),
        ] {
            let report = InvariantReport {
                properties: vec![NamedInvariantResult {
                    name: "order".into(),
                    result,
                }],
            };
            assert_eq!(
                report.require_all_proved(&["order"]),
                Err(format!("invariant order: {expected}"))
            );
        }
    }
}
