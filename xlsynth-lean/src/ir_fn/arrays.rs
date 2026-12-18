// SPDX-License-Identifier: Apache-2.0

//! Make intermediate vectors visible to the ordinary function partitioner.

use std::borrow::Cow;

use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};

use super::partition::{GROUPS_PER_LEAF, peak_live_wires};
use super::{IrFn, LeanError, Node, NodeRef, P, Type};

// A literal and an addition per element fit in one 64-group leaf. This
// governs computed arrays only. Constant vectors need no producer bindings.
const ELEMENTS_PER_PIECE: usize = 32;

/// The input is already in dependency order. Keep its node references
/// (including the return), but give both emitters a new order for the extra
/// bindings.
pub(super) fn schedule(f: &IrFn) -> Result<(Cow<'_, IrFn>, Vec<NodeRef>), LeanError> {
    let mut order = Vec::with_capacity(f.nodes.len());
    let mut pieces = None;
    for (index, node) in f.nodes.iter().enumerate() {
        let r = NodeRef { index };
        match &node.payload {
            P::Nil | P::Param => (),
            P::Array(items) if items.len() > ELEMENTS_PER_PIECE => {
                let plan = pieces.get_or_insert_with(|| Pieces::new(f));
                plan.build(items, Some(r), &mut order)?;
            }
            _ => order.push(r),
        }
    }
    let Some(plan) = pieces else {
        return Ok((Cow::Borrowed(f), order));
    };
    let order = plan.schedule(order);
    Ok((Cow::Owned(plan.f), order))
}

/// Visit dependencies just before their first consumer. For an array
/// piece this can keep its producers on the same side of a cut.
/// Use an explicit stack because an operand chain can be arbitrarily deep.
pub(super) fn result_order(f: &IrFn, original: &[NodeRef]) -> Vec<NodeRef> {
    let mut order = Vec::with_capacity(original.len());
    let mut seen = vec![false; f.nodes.len()];
    let mut stack = vec![(f.ret_node_ref.unwrap(), false)];
    while let Some((wire, exiting)) = stack.pop() {
        if exiting {
            order.push(wire);
        } else if !seen[wire.index] {
            seen[wire.index] = true;
            let payload = &f.get_node(wire).payload;
            if !matches!(payload, P::Nil | P::Param) {
                stack.push((wire, true));
                stack.extend(operands(payload).into_iter().rev().map(|arg| (arg, false)));
            }
        }
    }
    // The insertion order already places operands before users, even
    // for computations that do not contribute to the result.
    order.extend(original.iter().copied().filter(|r| !seen[r.index]));
    order
}

/// Owns the expanded function and schedules vector pieces after their inputs.
struct Pieces {
    f: IrFn,
    last_id: usize,
    // Original position after which the value is available. Parameters all
    // precede the body. A later array can itself use an earlier split root.
    ready: Vec<usize>,
}

impl Pieces {
    fn new(f: &IrFn) -> Self {
        Self {
            f: f.clone(),
            last_id: f.nodes.iter().map(|n| n.text_id).max().unwrap_or(0),
            ready: (0..f.nodes.len()).collect(),
        }
    }

    /// A traversal from the result can group a vector's producers together.
    /// In an interleaved fold it can also visit one entire chain before
    /// the other. Prefer the original order if it avoids a wider product.
    fn schedule(&self, order: Vec<NodeRef>) -> Vec<NodeRef> {
        let ready_order = |mut ops: Vec<NodeRef>| {
            // On ties, keep producers before pieces and children before
            // parents.
            ops.sort_by_key(|r| self.ready[r.index]);
            ops
        };
        if order.len() <= GROUPS_PER_LEAF
            || order
                .iter()
                .any(|r| is_observable_effect_root(&self.f.get_node(*r).payload))
        {
            return ready_order(order);
        }
        let by_result = result_order(&self.f, &order);
        let peak = peak_live_wires(&self.f, &by_result, usize::MAX);
        if peak > GROUPS_PER_LEAF {
            let by_ready = ready_order(order);
            if peak_live_wires(&self.f, &by_ready, peak) < peak {
                return by_ready;
            }
        }
        by_result
    }

    /// Join in array order even when the right half is ready first.
    fn build(
        &mut self,
        items: &[NodeRef],
        root: Option<NodeRef>,
        order: &mut Vec<NodeRef>,
    ) -> Result<NodeRef, LeanError> {
        let (payload, ready) = if items.len() <= ELEMENTS_PER_PIECE {
            let ready = items.iter().map(|r| self.ready[r.index]).max().unwrap();
            (P::Array(items.to_vec()), ready)
        } else {
            let (left, right) = items.split_at(items.len() / 2);
            let a = self.build(left, None, order)?;
            let b = self.build(right, None, order)?;
            let ready = self.ready[a.index].max(self.ready[b.index]);
            (P::ArrayConcat(vec![a, b]), ready)
        };
        let result = if let Some(root) = root {
            self.f.get_node_mut(root).payload = payload;
            self.ready[root.index] = ready;
            root
        } else {
            self.last_id = self
                .last_id
                .checked_add(1)
                .ok_or_else(|| LeanError::InvalidIr("array piece node ID overflow".into()))?;
            let index = self.f.nodes.len();
            let ty = Type::new_array(self.f.get_node_ty(items[0]).clone(), items.len());
            self.f.nodes.push(Node {
                text_id: self.last_id,
                name: None,
                ty,
                payload,
                pos: None,
            });
            self.ready.push(ready);
            NodeRef { index }
        };
        order.push(result);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use xlsynth_pir::ir_parser::Parser;

    /// Each accumulator consumes a word and the preceding accumulator.
    /// Keep the last few distinct results in a vector.
    fn scheduled_fold(outputs: usize, grouped: bool) -> Vec<usize> {
        const STEPS: usize = 192;
        let mut ir = format!(
            "package fold\ntop fn f(w0: bits[32] id=1, a0: bits[32] id=2, k: bits[32] id=3) -> bits[32][{outputs}] {{\n"
        );
        let mut delayed = String::new();
        for i in 1..=STEPS {
            let prev = i - 1;
            let id = i * 2 + 2;
            writeln!(ir, "w{i}: bits[32] = add(w{prev}, k, id={id})").unwrap();
            let id = id + 1;
            if grouped {
                writeln!(delayed, "a{i}: bits[32] = xor(a{prev}, w{i}, id={id})").unwrap();
            } else {
                writeln!(ir, "a{i}: bits[32] = xor(w{i}, a{prev}, id={id})").unwrap();
            }
        }
        ir.push_str(&delayed);
        let mut items = (STEPS + 1 - outputs..=STEPS)
            .map(|i| format!("a{i}"))
            .collect::<Vec<_>>();
        if grouped {
            items.reverse();
        }
        writeln!(
            ir,
            "ret r: bits[32][{outputs}] = array({}, id={})\n}}",
            items.join(", "),
            2 * STEPS + 4
        )
        .unwrap();
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        let (f, order) = schedule(package.get_fn("f").unwrap()).unwrap();
        order.iter().map(|r| f.get_node(*r).text_id).collect()
    }

    #[test]
    fn splitting_the_result_keeps_the_two_accumulators_interleaved() {
        for outputs in [32, 33, 96] {
            let order = scheduled_fold(outputs, false);
            // Both operands are available at each XOR. Computing the
            // first operand recursively would retain a long prefix of words.
            assert_eq!(&order[..4], &[4, 5, 6, 7], "{outputs} outputs");
        }
    }

    #[test]
    fn a_wide_result_can_still_favor_visiting_dependencies_first() {
        // Reversed outputs retain 96 results during traversal. The ready
        // order retains all 192 words before the first XOR.
        assert_eq!(&scheduled_fold(96, true)[..4], &[4, 5, 6, 7]);
    }
}
