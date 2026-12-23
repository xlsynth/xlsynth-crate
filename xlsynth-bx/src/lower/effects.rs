// SPDX-License-Identifier: Apache-2.0

//! Convert lexical regions to activation predicates and sequence observable
//! bindings without imposing an evaluation order on type inference.

use std::collections::HashMap;

use super::{
    BValue, BuilderError, BuilderState, CheckedBinding, IrValue, LowerBody, TypedMatchPattern,
};
use crate::typed::{EffectBranch, TypedExpr};

/// Inference can discover the right operand first. Place each binding after
/// its latest effectful input, preserving the original topological order for
/// ties. The common case (including all pure functions) needs no sorting.
fn binding_order(bindings: &[CheckedBinding]) -> impl Iterator<Item = &CheckedBinding> {
    fn order(b: &CheckedBinding) -> Option<&[(usize, usize)]> {
        b.value.kind.effect().map(|e| e.order.as_slice())
    }
    let mut ranked = Vec::new();
    if !bindings.iter().filter_map(order).is_sorted() {
        let mut ranks = HashMap::new();
        for binding in bindings {
            let mut rank = order(binding);
            binding.value.all_inputs(true, &mut |name, _| {
                rank = rank.max(ranks.get(name).copied().flatten());
                true
            });
            ranks.insert(binding.name.as_str(), rank);
            ranked.push((rank, binding));
        }
        ranked.sort_by_key(|&(rank, _)| rank);
    }
    let original = if ranked.is_empty() { bindings } else { &[] };
    original.iter().chain(ranked.into_iter().map(|(_, b)| b))
}

impl<S: BuilderState> LowerBody<'_, '_, '_, S> {
    /// A branch's effects are contiguous in lexical order, even when pure
    /// bindings intervene. Reuse its activation wires until leaving the arm.
    pub(super) fn lower_bindings(
        &mut self,
        bindings: &[CheckedBinding],
    ) -> Result<(), BuilderError> {
        let mut path: Vec<(&EffectBranch, Vec<BValue>)> = Vec::new();
        for binding in binding_order(bindings) {
            if binding.origin.is_some() {
                self.set_source(binding.origin)?;
            }
            if !binding
                .usage()
                .runtime(self.destination.evaluate_test_discards)
            {
                continue;
            }
            let mut active = None;
            if let Some(effect) = binding.value.kind.effect() {
                for (depth, arm) in effect.arms.iter().enumerate() {
                    let branch = arm.branch.as_ref();
                    if !path
                        .get(depth)
                        .is_some_and(|(prior, _)| std::ptr::eq(*prior, branch))
                    {
                        path.truncate(depth);
                        path.push((branch, self.arm_predicates(branch, active)?));
                    }
                    active = Some(path[depth].1[arm.index]);
                }
                path.truncate(effect.arms.len());
            }
            let value = match active {
                Some(active) => self.in_arm(active, &binding.value)?,
                None => self.expr(&binding.value)?,
            };
            self.values.insert(binding.name.clone(), value);
        }
        Ok(())
    }

    /// Inactive arms suppress diagnostics just like an earlier failure.
    /// Select the original state on the untaken path so neither a loop
    /// nor a direct check can disable a later arm.
    fn in_arm(&mut self, active: BValue, expr: &TypedExpr) -> Result<BValue, BuilderError> {
        let prior = self.test_suppressed;
        let inactive = self.builder.not(active)?;
        self.test_suppressed = Some(match prior {
            Some(suppressed) => self.builder.or(suppressed, inactive)?,
            None => inactive,
        });
        let value = self.expr(expr)?;
        let after = self
            .test_suppressed
            .expect("effect returns suppression state");
        self.test_suppressed = Some(match prior {
            Some(prior) => self.builder.select(active, &[prior, after], None)?,
            None => self.builder.and(active, after)?,
        });
        Ok(value)
    }

    /// Each match arm consumes the still-unmatched part of its parent.
    fn arm_predicates(
        &mut self,
        branch: &EffectBranch,
        parent: Option<BValue>,
    ) -> Result<Vec<BValue>, BuilderError> {
        let subject = self.expr(&branch.subject)?;
        let Some(patterns) = &branch.patterns else {
            let no = self.builder.not(subject)?;
            return Ok(match parent {
                None => vec![subject, no],
                Some(p) => vec![self.builder.and(p, subject)?, self.builder.and(p, no)?],
            });
        };
        let mut remaining = match parent {
            Some(p) => p,
            None => self.builder.literal(IrValue::bool(true))?,
        };
        let mut arms = Vec::with_capacity(patterns.len());
        for alternatives in patterns {
            if alternatives.is_empty() {
                arms.push(self.builder.literal(IrValue::bool(false))?);
            } else if alternatives.iter().any(TypedMatchPattern::is_irrefutable) {
                arms.push(remaining);
                let off = self.builder.literal(IrValue::bool(false))?;
                arms.resize(patterns.len(), off);
                break;
            } else {
                let matches = self.match_alternatives(alternatives, subject, &branch.subject.ty)?;
                arms.push(self.builder.and(remaining, matches)?);
                let misses = self.builder.not(matches)?;
                remaining = self.builder.and(remaining, misses)?;
            }
        }
        Ok(arms)
    }
}
