// SPDX-License-Identifier: Apache-2.0

//! Prepare BX invariant suites and report results from the clocked prover.

use std::fs;
use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_prover::clocked_tactics::solve_query;
use xlsynth_prover::prover::Prover;

use crate::{
    BxInvariantSuite, ImportOptions, ResetBehavior, empty_package, prepare_invariant_proofs,
};
pub use xlsynth_prover::clocked_tactics::{
    EdgeCorrespondence, FixedIndex, History, InvariantMode, InvariantQueryResult, InvariantResult,
    InvariantTactic, ProofExpr, RegisterGroup, Rule, Sample, Subgoals, Theorem, Transfer,
    check_invariant,
};

/// A root invariant named by its BX declaration and its optional proof tactic.
#[derive(Clone, Copy)]
pub struct InvariantSelection<'a> {
    pub name: &'a str,
    pub tactic: Option<&'a InvariantTactic>,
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
