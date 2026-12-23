// SPDX-License-Identifier: Apache-2.0

//! Fold scalar operations across selects that always choose the same arm.

use super::{Select, Shape};
use crate::passes::append_operation;
use std::convert::identity;
use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload as P, Type};
use xlsynth_pir::ir_eval::fold_literal_node;
use xlsynth_pir::ir_utils::{operands, remap_payload_with};

// Limit the total number of cases across uses. Otherwise many tests of
// one shared tag can each turn into a separate priority chain.
const MAX_CASES: usize = 64;

/// The common selector and the one case, if any, that still needs
/// computation after sinking.
pub(in crate::passes) struct ScalarPlan {
    shape: Shape,
    dynamic_arm: Option<usize>,
}

impl ScalarPlan {
    /// All selected operands must choose the same arm, and only one
    /// output arm may have inputs that aren't literal bit vectors.
    pub(in crate::passes) fn find(g: &NodeGraph, node: &Node, uses: &[usize]) -> Option<Self> {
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
            P::Nary(_, args) if args.len() <= MAX_CASES => *args.first()?,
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
            let select = Select::from_payload(&input.payload)?;
            if select.shape.count.saturating_mul(uses[r.index]) > MAX_CASES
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
    pub(in crate::passes) fn apply(self, g: &mut NodeGraph, node: &mut Node, last_id: &mut usize) {
        let count = self.shape.arm_count();
        let mut arms = Vec::with_capacity(count);
        let mut op = node.clone();
        for i in 0..count {
            op.payload = remap_payload_with(&node.payload, |(_, r)| {
                Select::from_payload(&g.get_node(r).payload).map_or(r, |select| select.get_arm(i))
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
