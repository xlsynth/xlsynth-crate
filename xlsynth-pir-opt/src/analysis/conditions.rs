// SPDX-License-Identifier: Apache-2.0

//! Conditions under which a value can affect a result. Facts refer to the
//! original graph and are valid only while it remains unchanged.

use super::known_bits::KnownBits;
use super::range_analysis::{IntervalSet, ops};
use smallvec::SmallVec;
use std::rc::Rc;
use xlsynth_pir::ir::{Binop as B, NaryOp as N, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils::{is_observable_effect_root, operands};
use xlsynth_pir::{IrBits, IrValue};

/// Bound both the space per node and the work spent unpacking a predicate.
const MAX_CONDITIONS: usize = 12;

/// Avoid materializing a source-width mask for each bit of a wide bus.
pub(crate) const MAX_MASK_BITS: usize = 256;

/// One conjunct. Keep sparse masks exact even when the corresponding range
/// would require too many intervals (e.g. the low bit of a priority selector).
#[derive(Clone, PartialEq, Eq)]
enum Constraint {
    Boolean(bool),
    Range(Rc<IntervalSet>),
    Mask(Rc<KnownBits>),
}

/// Facts that hold whenever this node or operand can affect an observable use.
#[derive(Clone, Default, Eq, PartialEq)]
pub(crate) struct Conditions(SmallVec<[(NodeRef, Constraint); 2]>);

/// Invert a comparison with a literal to constrain the variable. Signed
/// intervals that cross zero wrap in unsigned order.
fn comparison_range(op: B, literal: &IrBits, swapped: bool, truth: bool) -> Option<IntervalSet> {
    let w = literal.get_bit_count();
    if w == 0 {
        return None;
    }
    let one = ops::index_bits(w, 1);
    let (lo, hi) = match op {
        B::Eq | B::Ne if truth == (op == B::Eq) => {
            return Some(IntervalSet::singleton(literal.clone()));
        }
        B::Eq | B::Ne => (literal.add(&one), literal.sub(&one)),
        B::Ult | B::Ule | B::Ugt | B::Uge | B::Slt | B::Sle | B::Sgt | B::Sge => {
            let (min, max) = if matches!(op, B::Slt | B::Sle | B::Sgt | B::Sge) {
                (IrBits::signed_min_value(w), IrBits::signed_max_value(w))
            } else {
                (IrBits::zero(w), IrBits::all_ones(w))
            };
            let below = matches!(op, B::Ult | B::Ule | B::Slt | B::Sle) ^ swapped ^ !truth;
            let inclusive = matches!(op, B::Ule | B::Uge | B::Sle | B::Sge) == truth;
            // Strict comparisons at an endpoint are impossible.
            let endpoint = if below { &min } else { &max };
            if !inclusive && literal == endpoint {
                return None;
            }
            if below {
                (
                    min,
                    if inclusive {
                        literal.clone()
                    } else {
                        literal.sub(&one)
                    },
                )
            } else {
                (
                    if inclusive {
                        literal.clone()
                    } else {
                        literal.add(&one)
                    },
                    max,
                )
            }
        }
        _ => return None,
    };
    IntervalSet::from_intervals(w, [(lo, hi)]).ok()
}

impl Conditions {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn constrains(&self, r: NodeRef) -> bool {
        self.0.iter().any(|(node, _)| *node == r)
    }

    /// A missing or differing fact on another use weakens the common context.
    fn meet(&mut self, incoming: &Self) {
        self.0.retain(|fact| incoming.0.contains(fact));
    }

    fn insert(&mut self, r: NodeRef, constraint: Constraint) -> bool {
        let fact = (r, constraint);
        if self.0.len() == MAX_CONDITIONS || self.0.contains(&fact) {
            return false;
        }
        self.0.push(fact);
        true
    }

    /// Intersect same-path constraints. Never feed an empty set from an
    /// unreachable arm into a reachable user's transfer function.
    pub(crate) fn range(&self, r: NodeRef) -> Option<IntervalSet> {
        let mut result: Option<IntervalSet> = None;
        for (_, condition) in self.0.iter().filter(|(node, _)| *node == r) {
            let next = match condition {
                Constraint::Boolean(b) => IntervalSet::singleton(IrBits::bool(*b)),
                Constraint::Range(range) => (**range).clone(),
                Constraint::Mask(bits) => IntervalSet::from_known_bits(bits),
            };
            result = Some(match result {
                Some(prior) => prior.intersect(&next),
                None => next,
            });
        }
        result.filter(|range| !range.is_empty())
    }

    /// A slice can be exact even if coarsening a mask to intervals lost bits.
    pub(crate) fn known_slice(&self, arg: NodeRef, start: usize, width: usize) -> Option<IrBits> {
        self.0.iter().find_map(|(r, constraint)| {
            let Constraint::Mask(bits) = constraint else {
                return None;
            };
            if *r != arg || !(start..start + width).all(|i| bits.mask().get_bit(i) == Ok(true)) {
                return None;
            }
            Some(bits.value().width_slice(start as i64, width as i64))
        })
    }

    /// A precise range can also constrain the operands of the predicate.
    fn assume_range(&mut self, g: &NodeGraph, r: NodeRef, range: IntervalSet) {
        if let Some(bits) = range.singleton_value() {
            if range.width() == 1 {
                self.assume_bool(g, r, !bits.is_zero());
                return;
            }
            self.assume_slice(g, r, bits);
        }
        self.insert(r, Constraint::Range(Rc::new(range)));
    }

    /// Keep both the slice fact and its bit mask on the original source.
    fn assume_slice(&mut self, g: &NodeGraph, r: NodeRef, bits: &IrBits) {
        if let P::BitSlice { arg, start, width } = g.get_node(r).payload {
            let w = g.get_node_ty(arg).bit_count();
            if w > MAX_MASK_BITS {
                return;
            }
            let mask = IrBits::from_lsb_fn(w, |i| (start..start + width).contains(&i));
            let value = IrBits::from_lsb_fn(w, |i| {
                i >= start && bits.get_bit(i - start).unwrap_or(false)
            });
            let known =
                KnownBits::from_mask_value(mask, value).expect("equal mask and value widths");
            self.insert(arg, Constraint::Mask(Rc::new(known)));
        }
    }

    /// Follow a true AND, false OR, NOT or comparison back to its operands.
    /// Each recursive step records a fresh fact before descending.
    fn assume_bool(&mut self, g: &NodeGraph, r: NodeRef, truth: bool) {
        if !self.insert(r, Constraint::Boolean(truth)) {
            return;
        }
        match &g.get_node(r).payload {
            P::Unop(Unop::Not, arg) => self.assume_bool(g, *arg, !truth),
            P::Nary(op @ (N::And | N::Or), args) if truth == (*op == N::And) => {
                for &arg in args.iter().take(MAX_CONDITIONS) {
                    self.assume_bool(g, arg, truth);
                }
            }
            P::Binop(op, a, b) => {
                for (arg, literal, swapped) in [(*a, *b, false), (*b, *a, true)] {
                    if let P::Literal(IrValue::Bits(bits)) = &g.get_node(literal).payload
                        && let Some(range) = comparison_range(*op, bits, swapped, truth)
                    {
                        self.assume_range(g, arg, range);
                        break;
                    }
                }
            }
            P::BitSlice { .. } => self.assume_slice(g, r, &IrBits::bool(truth)),
            _ => {} // Other Boolean operations constrain only their result.
        }
    }

    /// Add the assumptions for one case or the default of a select.
    fn assume_case(&mut self, g: &NodeGraph, payload: &P, selector: NodeRef, i: usize) {
        let width = g.get_node_ty(selector).bit_count();
        match payload {
            P::Sel { cases, .. } => {
                if width == 1 && i < cases.len() {
                    self.assume_bool(g, selector, i != 0);
                    return;
                }
                let index = ops::index_bits(width, i);
                if i < cases.len() {
                    self.assume_range(g, selector, IntervalSet::singleton(index));
                } else if let Ok(range) =
                    IntervalSet::from_intervals(width, [(index, IrBits::all_ones(width))])
                {
                    self.assume_range(g, selector, range);
                }
            }
            P::PrioritySel { cases, .. } if i == cases.len() => {
                self.assume_range(g, selector, IntervalSet::singleton(IrBits::zero(width)));
            }
            P::PrioritySel { .. } | P::OneHotSel { .. } => {
                let priority = matches!(payload, P::PrioritySel { .. });
                let mask = IrBits::from_lsb_fn(width, |bit| bit == i || (priority && bit < i));
                let value = IrBits::from_lsb_fn(width, |bit| bit == i);
                let known = KnownBits::from_mask_value(mask, value).expect("equal selector widths");
                self.insert(selector, Constraint::Mask(Rc::new(known)));
            }
            _ => unreachable!("case of a select"),
        }
    }

    /// Constrain the written value only. Out-of-bounds array updates are
    /// no-ops.
    fn assume_in_bounds(&mut self, g: &NodeGraph, array: NodeRef, indices: &[NodeRef]) {
        let mut ty = g.get_node_ty(array);
        for &r in indices.iter().take(MAX_CONDITIONS) {
            let Type::Array(layout) = ty else { break };
            let n = layout.element_count;
            let width = g.get_node_ty(r).bit_count();
            if n > 0 && width >= (usize::BITS - n.leading_zeros()) as usize {
                let bounds = IntervalSet::from_intervals(
                    width,
                    [(IrBits::zero(width), ops::index_bits(width, n - 1))],
                )
                .expect("index width");
                self.assume_range(g, r, bounds);
            }
            ty = &layout.element_type;
        }
    }

    /// Visit operands in IR slot order. For Boolean gates, assume only
    /// earlier siblings are neutral. This preserves the first absorbing
    /// operand and avoids circular justification, e.g. folding both copies
    /// of p in and(p,p) to true.
    pub(crate) fn for_operands(
        &self,
        g: &NodeGraph,
        node: NodeRef,
        mut visit: impl FnMut(usize, NodeRef, &Self),
    ) {
        let n = g.get_node(node);
        let mut prefix = None;
        for (slot, arg) in operands(&n.payload).into_iter().enumerate() {
            match &n.payload {
                P::Sel { selector, .. }
                | P::PrioritySel { selector, .. }
                | P::OneHotSel { selector, .. }
                    if slot > 0 && g.get_node_ty(*selector).bit_count() <= MAX_MASK_BITS =>
                {
                    let mut arm = self.clone();
                    arm.assume_case(g, &n.payload, *selector, slot - 1);
                    visit(slot, arg, &arm);
                }
                P::ArrayUpdate { array, indices, .. } if slot == 1 => {
                    let mut write = self.clone();
                    write.assume_in_bounds(g, *array, indices);
                    visit(slot, arg, &write);
                }
                P::Nary(op @ (N::And | N::Or), args) if n.ty == Type::Bits(1) => {
                    let prefix = prefix.get_or_insert_with(|| self.clone());
                    visit(slot, arg, prefix);
                    if slot + 1 < args.len() {
                        prefix.assume_bool(g, arg, *op == N::And);
                    }
                }
                _ => visit(slot, arg, self),
            }
        }
    }
}

/// In reverse dependency order every user has contributed before its producer
/// is visited. Calls and events can have observable effects in inactive arms.
pub(crate) fn compute_conditions(
    g: &NodeGraph,
    results: &[NodeRef],
) -> Option<Vec<Option<Conditions>>> {
    let mut contexts = vec![None; g.nodes.len()];
    for &r in results {
        contexts[r.index] = Some(Conditions::default());
    }
    for (index, node) in g.nodes.iter().enumerate().rev() {
        let (earlier, rest) = contexts.split_at_mut(index);
        if is_observable_effect_root(&node.payload) {
            rest[0] = Some(Conditions::default());
        }
        if let Some(context) = &rest[0] {
            let mut ordered = true;
            context.for_operands(g, NodeRef { index }, |_, arg, edge| {
                match earlier.get_mut(arg.index) {
                    Some(Some(common)) => common.meet(edge),
                    Some(slot) => *slot = Some(edge.clone()),
                    None => ordered = false,
                }
            });
            if !ordered {
                return None;
            }
        }
    }
    Some(contexts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_ranges_match_both_polarities_and_operand_orders() {
        // Check all endpoint and wrap cases against the forward evaluator.
        let ops = [
            B::Eq,
            B::Ne,
            B::Ult,
            B::Ule,
            B::Ugt,
            B::Uge,
            B::Slt,
            B::Sle,
            B::Sgt,
            B::Sge,
        ];
        for width in 1..=3 {
            let values: Vec<_> = (0..1 << width).map(|v| ops::index_bits(width, v)).collect();
            for &op in &ops {
                for c in &values {
                    for (swapped, truth) in
                        [(false, true), (true, true), (false, false), (true, false)]
                    {
                        let actual = comparison_range(op, c, swapped, truth);
                        for x in &values {
                            let (l, r) = if swapped { (c, x) } else { (x, c) };
                            let result = ops::binop(
                                op,
                                &IntervalSet::singleton(l.clone()),
                                &IntervalSet::singleton(r.clone()),
                                1,
                            );
                            assert_eq!(
                                actual.as_ref().is_some_and(|range| range.contains(x)),
                                result.singleton_value() == Some(&IrBits::bool(truth)),
                                "{l:?} {op:?} {r:?} == {truth}, swapped={swapped}"
                            );
                        }
                    }
                }
            }
        }
    }
}
