// SPDX-License-Identifier: Apache-2.0

//! Fold scalar operations across selects that always choose the same arm.

use super::{Select, SelectShape};
use crate::passes::{append_operation, rebuild_graph_with_insertions};
use std::convert::identity;
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, NodeRef, Type};
use xlsynth_pir::ir_eval::fold_literal_node;
use xlsynth_pir::ir_utils::{operands, remap_payload_with};
use xlsynth_pir::live_graph::compute_live_use_counts;

// Count every arm including the default across all live uses. Otherwise many
// tests of one shared tag can each turn into a separate priority chain.
const MAX_ARMS: usize = 64;

/// The common selector and the one case, if any, that still needs
/// computation after sinking.
struct ScalarSinkingPlan {
    shape: SelectShape,
    dynamic_arm: Option<usize>,
}

impl ScalarSinkingPlan {
    /// All selected operands must choose the same arm, and only one
    /// output arm may have inputs that aren't literal bit vectors.
    fn find(g: &NodeGraph, node: &Node, uses: &[usize]) -> Option<Self> {
        let Type::Bits(width) = node.ty else {
            return None;
        };
        // Reject common misses without allocating an operand list.
        let first = match &node.payload {
            P::Unop(_, r)
            | P::BitSlice { arg: r, .. }
            | P::Encode { arg: r }
            | P::Decode { arg: r, .. }
            | P::BitSliceUpdate { arg: r, .. }
            | P::DynamicBitSlice { arg: r, .. }
            | P::Binop(_, r, _) => *r,
            P::Nary(_, args) if args.len() <= MAX_ARMS => *args.first()?,
            _ => return None,
        };
        if !matches!(
            g.get_node(first).payload,
            P::Sel { .. } | P::PrioritySel { .. } | P::Literal(_)
        ) {
            return None;
        }
        let mut shape = None;
        let mut shared = false;
        let mut dynamic_arm = None;
        for r in operands(&node.payload) {
            let input = g.get_node(r);
            if matches!(input.payload, P::Literal(IrValue::Bits(_))) {
                continue;
            }
            let select = Select::match_payload(&input.payload)?;
            if select.shape.arm_count().saturating_mul(uses[r.index]) > MAX_ARMS
                || *shape.get_or_insert(select.shape) != select.shape
                || !matches!(input.ty, Type::Bits(w) if w >= width)
            {
                return None;
            }
            shared |= uses[r.index] > 1;
            for (i, arm) in select.arms().enumerate() {
                if !matches!(g.get_node(arm).payload, P::Literal(_))
                    && *dynamic_arm.get_or_insert(i) != i
                {
                    return None;
                }
            }
        }
        let shape = shape?;
        // With another user the old select stays live. In that case the
        // operation must disappear entirely to pay for the new select.
        if shared && dynamic_arm.is_some() {
            return None;
        }
        Some(Self { shape, dynamic_arm })
    }

    /// Evaluate each alternative with the original operation's result type.
    /// The rebuilt graph already contains the transformed operands.
    fn apply(self, g: &mut NodeGraph, node: &mut Node, last_id: &mut usize) {
        let count = self.shape.arm_count();
        let mut arms = Vec::with_capacity(count);
        let mut op = node.clone();
        for i in 0..count {
            op.payload = remap_payload_with(&node.payload, |(_, r)| {
                Select::match_payload(&g.get_node(r).payload).map_or(r, |select| select.get_arm(i))
            });
            arms.push(if self.dynamic_arm == Some(i) {
                op.payload.clone()
            } else {
                P::Literal(
                    fold_literal_node(g, &op).expect("pure scalar operation on literal arms"),
                )
            });
        }
        let result = self.shape.rebuild(arms, identity, |payload| {
            append_operation(g, node.ty.clone(), payload, &node.pos, last_id)
        });
        node.replace_payload(result);
    }
}

/// Sink a chain in one rebuild. Each node sees its already-folded operands,
/// so the last operation can consume a select introduced earlier in the pass.
pub(in crate::passes) fn sink_scalar_operations(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
) -> bool {
    if !g
        .nodes
        .iter()
        .any(|n| matches!(n.ty, Type::Bits(_)) && Select::match_payload(&n.payload).is_some())
    {
        return false;
    }
    let Some(uses) = compute_live_use_counts(g, roots) else {
        return false;
    };
    // Avoid rebuilding graphs with no profitable match.
    let Some(start) =
        g.nodes.iter().enumerate().position(|(i, node)| {
            uses[i] != 0 && ScalarSinkingPlan::find(g, node, &uses).is_some()
        })
    else {
        return false;
    };
    let mut counts = Vec::with_capacity(uses.len());
    rebuild_graph_with_insertions(g, params, roots, 0, |g, i, node, _| {
        if i >= start
            && uses[i] != 0
            && let Some(plan) = ScalarSinkingPlan::find(g, node, &counts)
        {
            plan.apply(g, node, last_id);
            // Each inserted arm is private to the rebuilt select.
            counts.resize(g.nodes.len(), 1);
        }
        counts.push(uses[i]);
    });
    true
}
