// SPDX-License-Identifier: Apache-2.0

//! Run bounded checks, direct k-induction, or a scripted induction proof.
//! Only an initialized counterexample is replayed as a reachable failure.

use std::num::NonZeroUsize;

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::Package;

use super::InductionObligation::{Base, LemmaStep, PropertyStep};
use super::{ClockedModel, InvariantTactic, Subgoals};
use crate::prover::Prover;
use crate::prover::types::{BoolPropertyResult, ProverFn};

/// Selects a bounded prefix from reset or an unbounded proof by induction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvariantMode {
    Bmc,
    Induction,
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

/// Solves one Boolean obligation, preserving argument order for trace replay.
pub fn solve_query(package: &Package, prover: &dyn Prover) -> Result<InvariantQueryResult, String> {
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
    property: &dyn ClockedModel,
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
pub fn check_invariant<M: ClockedModel>(
    property: &M,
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
    }) = property.tactic()
    {
        if mode == InvariantMode::Bmc {
            return Err("Induct requires induction mode".into());
        }
        if subgoals == &Subgoals::default() && theorems.is_empty() && transfers.is_empty() {
            return check_induct(property, lemmas, solve);
        }
        return super::induct::check_plan(
            property, subgoals, theorems, transfers, max_depth, &mut solve,
        );
    }
    check_direct(property, mode, max_depth, &mut solve)
}

pub(super) type Solver<'a> = dyn FnMut(&Package) -> Result<InvariantQueryResult, String> + 'a;

/// Independently prove a model from its own transition and observations.
pub(super) fn check_direct(
    property: &dyn ClockedModel,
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
                    // A universal transition check already covers every
                    // possible successor. No further induction query is needed.
                    Base if property.base_covers_all_states() => {
                        return Ok(InvariantResult::Proved { depth });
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
