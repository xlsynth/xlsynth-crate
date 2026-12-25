// SPDX-License-Identifier: Apache-2.0

//! Specialize a shared node only under facts common to all its uses. A
//! stronger fact on one operand edge may bypass a select on that edge alone.

use crate::analysis::conditions::{Conditions, MAX_MASK_BITS, compute_conditions};
use crate::analysis::range_analysis::{conditional::ConditionalRanges, ops};
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef, Unop};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands, remap_payload_with};

/// A one-hot select ORs all active cases, so bypass it only for a singleton
/// mask. Priority selects choose the least significant set bit.
fn selected_arm(
    g: &NodeGraph,
    r: NodeRef,
    guards: &Conditions,
    ranges: &ConditionalRanges,
) -> Option<NodeRef> {
    match &g.get_node(r).payload {
        P::Sel {
            selector,
            cases,
            default,
        } => {
            let bits = ranges.selector(*selector, guards)?;
            cases
                .get(ops::saturating_index(&bits, cases.len()))
                .copied()
                .or(*default)
        }
        P::PrioritySel {
            selector,
            cases,
            default,
        } => {
            let bits = ranges.selector(*selector, guards)?;
            cases
                .iter()
                .enumerate()
                .find(|(i, _)| bits.get_bit(*i).unwrap_or(false))
                .map(|(_, r)| *r)
                .or(*default)
        }
        P::OneHotSel { selector, cases } => {
            let bits = ranges.selector(*selector, guards)?;
            let mut active = cases
                .iter()
                .enumerate()
                .filter(|(i, _)| bits.get_bit(*i).unwrap_or(false));
            let (_, &arm) = active.next()?;
            active.next().is_none().then_some(arm)
        }
        _ => None,
    }
}

/// Specialize a verified, dependency-ordered graph. Pass all external
/// results, including next-state values. Apply edits only after both sweeps.
pub fn specialize_conditions(g: &mut NodeGraph, results: &[NodeRef]) -> bool {
    let Some(contexts) = compute_conditions(g, results) else {
        return false;
    };
    let mut ranges = ConditionalRanges::new(g, &contexts);
    let mut edits = Vec::new();
    for (index, context) in contexts.iter().enumerate() {
        let Some(guards) = context else { continue };
        let r = NodeRef { index };
        let payload = &g.get_node(r).payload;
        if is_observable_effect_root(payload) {
            continue;
        }
        if let Some(bits) = ranges.propagate(r, guards) {
            edits.push((r, P::Literal(IrValue::Bits(bits))));
        } else if let Some(arm) = selected_arm(g, r, guards, &ranges) {
            edits.push((r, P::Unop(Unop::Identity, arm)));
        } else if operands(payload).iter().any(|arg| {
            matches!(
                &g.get_node(*arg).payload,
                P::Sel { .. } | P::PrioritySel { .. } | P::OneHotSel { .. }
            )
        }) {
            // Each use gets its own operand slot, including repeated
            // occurrences of a select within the same parent.
            let mut changes = Vec::new();
            guards.for_operands(g, r, |slot, arg, edge| {
                // Avoid rescanning a wide selector for each consumer.
                if !edge.is_empty()
                    && contexts[arg.index].as_ref() != Some(edge)
                    && !matches!(
                        &g.get_node(arg).payload,
                        P::PrioritySel { cases, .. } | P::OneHotSel { cases, .. }
                            if cases.len() > MAX_MASK_BITS
                    )
                    && let Some(arm) = selected_arm(g, arg, edge, &ranges)
                {
                    changes.push((slot, arm));
                }
            });
            if !changes.is_empty() {
                let mut replacements = changes.into_iter().peekable();
                edits.push((
                    r,
                    remap_payload_with(payload, |(slot, arg)| {
                        replacements
                            .next_if(|(i, _)| *i == slot)
                            .map_or(arg, |(_, r)| r)
                    }),
                ));
            }
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (r, payload) in edits {
        g.get_node_mut(r).replace_payload(payload);
    }
    true
}

#[cfg(test)]
mod tests;
