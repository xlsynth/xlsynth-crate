// SPDX-License-Identifier: Apache-2.0

//! Find one jointly removable set. Width determines trial order, never
//! whether a register is safe to change.

use std::collections::{HashMap, HashSet};

use xlsynth_pir::IrValue;
use xlsynth_pir::block_transition::{BlockTransition, lower_block_transition};
use xlsynth_pir::ir::{Block, NodePayload, NodeRef};
use xlsynth_prover::clocked_tactics::InvariantResult;

use super::{Analysis, RegisterReset, ResetDecision, ValidityModel};
use crate::check::CheckedStmtKind;

impl Analysis<'_> {
    /// Reuse the same flattened block, candidate locations and proof model
    /// across the search.
    pub(super) fn search(&mut self) -> Result<Selection, String> {
        let candidates = self.reference.reset_candidates()?;
        select(&candidates, |edits| {
            let step = self.reference.trial_transition(edits)?;
            self.check_trial(step)
        })
    }
}

/// Decisions in trial order and the depth proving their entire accepted set.
#[derive(Default)]
pub(super) struct Selection {
    pub(super) registers: Vec<RegisterReset>,
    pub(super) proof_depth: Option<usize>,
}

impl Selection {
    /// Keep the batch on success. On failure, restore the accepted prefix
    /// and return the reason so the caller can split the batch.
    fn try_batch<'a>(
        &mut self,
        accepted: &mut Vec<&'a Candidate>,
        batch: &'a [Candidate],
        check: &mut impl FnMut(&[&Candidate]) -> Result<InvariantResult, String>,
    ) -> Result<Option<ResetDecision>, String> {
        let prefix_len = accepted.len();
        accepted.extend(batch);
        let result = check(accepted);
        if !matches!(result, Ok(InvariantResult::Proved { .. })) {
            accepted.truncate(prefix_len);
        }
        match result? {
            InvariantResult::Proved { depth } => {
                self.proof_depth = Some(depth);
                self.registers
                    .extend(batch.iter().map(|r| r.report(ResetDecision::Removable)));
                Ok(None)
            }
            InvariantResult::Disproved { .. } => Ok(Some(ResetDecision::Counterexample)),
            InvariantResult::Inconclusive { reason } => {
                Ok(Some(ResetDecision::Inconclusive { reason }))
            }
            InvariantResult::Bounded { .. } => {
                Err("bounded evidence cannot justify reset removal".into())
            }
        }
    }

    /// Even one open decision prevents publication. An empty but
    /// conclusive set still goes through the final equivalence check.
    pub(super) fn rewrite_names(&self) -> Option<HashSet<&str>> {
        let mut names = HashSet::new();
        for register in &self.registers {
            match register.decision {
                ResetDecision::Removable => {
                    names.insert(register.name.as_str());
                }
                ResetDecision::Counterexample => continue,
                ResetDecision::Inconclusive { .. } => return None,
            }
        }
        Some(names)
    }
}

/// A failed parent trial also rejects the second half if every register
/// in the first half joined the accepted prefix.
struct PriorFailure {
    required_prefix: usize,
    decision: ResetDecision,
}

/// Keep the widest payload bank together when a narrower control reset
/// could explain the failure. Bisect a uniform batch.
fn split_batch(batch: &[Candidate]) -> (&[Candidate], &[Candidate]) {
    let widest = batch.partition_point(|r| r.bits == batch[0].bits);
    let split = if widest == batch.len() {
        widest / 2
    } else {
        widest
    };
    batch.split_at(split)
}

/// Try all candidates together, splitting failed batches widest-first.
/// Each trial includes all earlier successes, so the last proof covers
/// exactly the set reported as removable.
fn select(
    candidates: &[Candidate],
    mut check: impl FnMut(&[&Candidate]) -> Result<InvariantResult, String>,
) -> Result<Selection, String> {
    let mut accepted = Vec::new();
    let mut pending = vec![(candidates, None::<PriorFailure>)];
    let mut selection = Selection::default();
    while let Some((batch, failure)) = pending.pop() {
        if batch.is_empty() {
            continue;
        }
        let rejection = match failure {
            Some(prior) if accepted.len() == prior.required_prefix => Some(prior.decision),
            _ => selection.try_batch(&mut accepted, batch, &mut check)?,
        };
        let Some(decision) = rejection else { continue };
        if let [register] = batch {
            selection.registers.push(register.report(decision));
        } else {
            let (wide, rest) = split_batch(batch);
            let failure = PriorFailure {
                required_prefix: accepted.len() + wide.len(),
                decision,
            };
            pending.push((rest, Some(failure)));
            pending.push((wide, None));
        }
    }
    Ok(selection)
}

/// The declaration and single write in the unchanged, flattened graph.
/// Removing a reset changes neither node indices nor register order.
struct Candidate {
    name: String,
    bits: usize,
    declaration: usize,
    write: NodeRef,
}

impl Candidate {
    fn report(&self, decision: ResetDecision) -> RegisterReset {
        RegisterReset {
            name: self.name.clone(),
            bits: self.bits,
            decision,
        }
    }

    /// The declaration and write must change together. The block's original
    /// reset port stays in place even if this is the last resettable register.
    fn set_reset(&self, block: &mut Block, value: Option<IrValue>) -> Result<(), String> {
        let signal = block.reset.as_ref().map(|r| r.port);
        let NodePayload::RegisterWrite { reset, .. } = &mut block.get_node_mut(self.write).payload
        else {
            return Err(format!("missing register write for '{}'", self.name));
        };
        *reset = if value.is_some() { signal } else { None };
        block.registers[self.declaration].reset_value = value;
        Ok(())
    }
}

impl ValidityModel<'_> {
    /// Only consider the selected block's own registers. Flattened children
    /// participate in the proof but are not candidates for modification.
    fn reset_candidates(&self) -> Result<Vec<Candidate>, String> {
        let top = &self.program.name;
        let source = self
            .checked
            .blocks()
            .iter()
            .find(|b| &b.name == top)
            .ok_or_else(|| format!("missing block '{top}'"))?;
        let block = self.flat.get_block(top).ok_or("missing flattened block")?;
        let local: HashMap<_, _> = source
            .statements
            .iter()
            .filter_map(|stmt| match &stmt.kind {
                CheckedStmtKind::Reg { name, ir_name, .. } => {
                    Some((ir_name.as_ref().unwrap_or(name), name))
                }
                _ => None,
            })
            .collect();
        let accesses = block.register_accesses();
        let mut registers = Vec::new();
        for (declaration, reg) in block.registers.iter().enumerate() {
            let Some(&name) = local.get(&reg.name) else {
                continue;
            };
            if reg.reset_value.is_none() {
                continue;
            }
            let write = accesses.unique_write(&reg.name)?;
            let NodePayload::RegisterWrite {
                reset: Some(signal),
                ..
            } = &block.get_node(write).payload
            else {
                return Err(format!("missing reset write for '{}'", reg.name));
            };
            if block.reset.as_ref().map(|r| r.port) != Some(*signal) {
                return Err(format!("unexpected reset signal for '{}'", reg.name));
            }
            registers.push(Candidate {
                name: name.clone(),
                bits: reg.ty.bit_count(),
                declaration,
                write,
            });
        }
        registers.sort_by_key(|r| std::cmp::Reverse(r.bits));
        Ok(registers)
    }

    /// Lower a trial without copying the hierarchy. An unreset register
    /// executes its ordinary load or hold even on a reset edge.
    fn trial_transition(&mut self, removals: &[&Candidate]) -> Result<BlockTransition, String> {
        let name = &self.program.name;
        let block = self
            .flat
            .get_block_mut(name)
            .ok_or("missing reset candidate block")?;
        for edit in removals {
            edit.set_reset(block, None)?;
        }
        // Restore the reference even if transition lowering fails.
        let step = lower_block_transition(&self.flat, name);
        let block = self
            .flat
            .get_block_mut(name)
            .ok_or("missing reset candidate block")?;
        for edit in removals {
            edit.set_reset(
                block,
                self.step.registers[edit.declaration].reset_value.clone(),
            )?;
        }
        step
    }
}

#[cfg(test)]
mod tests {
    use super::super::reference_model;
    use super::*;

    #[test]
    fn failed_projection_restores_the_declaration_and_write() -> Result<(), String> {
        let mut model =
            reference_model("block design(clk) -> bool { reg q: bool = true; q := false; q }")?;
        let edits = model.reset_candidates()?;
        // Force lowering to reject this trial after removing the reset.
        let block = model.flat.get_block_mut("design").unwrap();
        block.reset.as_mut().unwrap().asynchronous = true;
        let write = edits[0].write;
        let before = block.get_node(write).payload.clone();
        assert!(model.trial_transition(&[&edits[0]]).is_err());
        let block = model.flat.get_block("design").unwrap();
        assert_eq!(block.get_node(write).payload, before);
        assert_eq!(block.registers[0].reset_value, Some(IrValue::bool(true)));
        Ok(())
    }

    /// Two payloads and two controls in priority order.
    fn bank() -> [Candidate; 4] {
        std::array::from_fn(|index| Candidate {
            name: format!("q{index}"),
            bits: if index < 2 { 16 } else { 1 },
            declaration: index,
            write: NodeRef { index },
        })
    }

    #[test]
    fn every_subset_of_a_bank_is_selected_without_repeating_trials() -> Result<(), String> {
        let candidates = bank();
        // Model all 16 choices of independently removable registers. A
        // trial passes only when every register in the union can lose reset.
        for mask in 0..(1 << candidates.len()) {
            let removable = |r: &Candidate| mask & (1 << r.declaration) != 0;
            let mut seen = HashSet::new();
            let selection = select(&candidates, |batch| {
                let indices: Vec<_> = batch.iter().map(|r| r.declaration).collect();
                assert!(seen.insert(indices), "duplicate trial for mask {mask}");
                Ok(if batch.iter().all(|r| removable(r)) {
                    InvariantResult::Proved { depth: batch.len() }
                } else {
                    InvariantResult::Disproved {
                        trace: String::new(),
                    }
                })
            })?;
            let expected: HashSet<_> = candidates
                .iter()
                .filter(|r| removable(r))
                .map(|r| r.name.as_str())
                .collect();
            assert_eq!(
                selection.proof_depth,
                (!expected.is_empty()).then_some(expected.len())
            );
            assert_eq!(selection.rewrite_names(), Some(expected));
        }
        Ok(())
    }

    #[test]
    fn an_inconclusive_register_blocks_rewriting_but_not_later_trials() -> Result<(), String> {
        let selection = select(&bank(), |batch| {
            let indices: Vec<_> = batch.iter().map(|r| r.declaration).collect();
            Ok(match indices.as_slice() {
                [0, 1, 2, 3] => InvariantResult::Disproved {
                    trace: String::new(),
                },
                [0, 1] => InvariantResult::Proved { depth: 1 },
                [0, 1, 2] => InvariantResult::Inconclusive {
                    reason: "timeout".into(),
                },
                [0, 1, 3] => InvariantResult::Proved { depth: 3 },
                _ => return Err(format!("unexpected trial: {indices:?}")),
            })
        })?;
        assert_eq!(selection.proof_depth, Some(3));
        assert!(selection.rewrite_names().is_none());
        assert_eq!(
            selection
                .registers
                .into_iter()
                .map(|r| r.decision)
                .collect::<Vec<_>>(),
            [
                ResetDecision::Removable,
                ResetDecision::Removable,
                ResetDecision::Inconclusive {
                    reason: "timeout".into()
                },
                ResetDecision::Removable,
            ]
        );
        Ok(())
    }

    #[test]
    fn trial_error_preserves_the_last_proved_set() -> Result<(), String> {
        let candidates = bank();
        let mut selection = Selection::default();
        let mut accepted = Vec::new();
        let (payloads, controls) = split_batch(&candidates);
        let rejection = selection.try_batch(&mut accepted, payloads, &mut |_| {
            Ok(InvariantResult::Proved { depth: 2 })
        })?;
        assert!(rejection.is_none());
        let result = selection.try_batch(&mut accepted, controls, &mut |_| Err("failed".into()));
        assert_eq!(result, Err("failed".into()));
        assert_eq!(accepted.len(), payloads.len());
        assert_eq!(selection.proof_depth, Some(2));
        assert_eq!(selection.rewrite_names(), Some(HashSet::from(["q0", "q1"])));
        Ok(())
    }

    #[test]
    fn bounded_evidence_never_authorizes_removal() {
        assert!(select(&bank(), |_| Ok(InvariantResult::Bounded { cycles: 5 })).is_err());
    }
}
