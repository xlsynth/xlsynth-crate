// SPDX-License-Identifier: Apache-2.0

//! Represent fixed shifts, slices and updates as wiring. Combine adjacent
//! fields in both new and existing concatenations.
//! Concat operands are stored most significant first. Offsets count from
//! the least significant bit, including when we walk a concat backwards.

use super::bit_slice_update_coalescing::plan_bit_slice_updates;
use super::simplify::{get_literal_index, make_zero, simplify_slice};
use super::{append_operation, rebuild_graph_with_insertions};
use std::collections::HashMap;
use xlsynth_pir::ir::{Binop, NaryOp, NodeGraph, NodePayload as P, NodeRef, PosData, Type, Unop};
use xlsynth_pir::live_graph::compute_live_use_counts;

/// A contiguous, nonempty range of source bits.
#[derive(Clone, Copy)]
pub(super) struct Slice {
    pub arg: NodeRef,
    pub start: usize,
    pub width: usize,
}

impl Slice {
    fn whole(g: &NodeGraph, arg: NodeRef) -> Self {
        Self {
            arg,
            start: 0,
            width: g.get_node_ty(arg).bit_count(),
        }
    }

    /// Translate even a partially overwritten extract to source coordinates.
    fn as_source_slice(self, g: &NodeGraph) -> Option<Self> {
        let P::BitSlice { arg, start, .. } = g.get_node(self.arg).payload else {
            return None;
        };
        Some(Self {
            arg,
            start: start + self.start,
            width: self.width,
        })
    }

    fn join(self, low: Self) -> Option<Self> {
        (self.arg == low.arg && self.start == low.start + low.width).then(|| Self {
            width: self.width + low.width,
            ..low
        })
    }

    /// Reuse whole fields and look through existing extensions and slices
    /// before allocating a node for a partial field.
    pub fn emit(self, g: &mut NodeGraph, pos: &Option<PosData>, last_id: &mut usize) -> NodeRef {
        let Self { arg, start, width } = self;
        let payload = simplify_slice(g, arg, start, width)
            .expect("a slice of a verified operand is in bounds");
        if let P::Unop(Unop::Identity, src) = payload {
            src
        } else {
            append_operation(g, Type::Bits(width), payload, pos, last_id)
        }
    }
}

/// Index each shared concat once. Each query then visits only intersecting
/// fields, including at most two partial fields.
fn plan_slice_of_concat(
    g: &NodeGraph,
    parts: &[NodeRef],
    ends: &[usize],
    start: usize,
    width: usize,
    remaining: &mut usize,
) -> Option<Vec<Slice>> {
    let end = start + width;
    let first = ends.partition_point(|&pos| pos <= start);
    let last = ends.partition_point(|&pos| pos < end);
    // A shared concat can have many nearly full-width slices. Charge the
    // extra edges before visiting the fields, including zero-width ones.
    *remaining = remaining.checked_sub(last - first)?;
    let mut fields = Vec::new();
    for i in (first..=last).rev() {
        let hi = ends[i];
        let arg = parts[parts.len() - 1 - i];
        let lo = hi - g.get_node_ty(arg).bit_count();
        if hi > lo {
            fields.push(Slice {
                arg,
                start: start.saturating_sub(lo),
                width: hi.min(end) - start.max(lo),
            });
        }
    }
    Some(fields)
}

/// A single source range, or a pair of aligned ranges combined bitwise.
/// Only join slices of existing sources. Building new concat operands
/// would undo bitwise distribution on the next simplification round.
#[derive(Clone, Copy)]
enum Field {
    Bits(Slice),
    Bitwise(NaryOp, [Slice; 2]),
}

impl Field {
    /// Look through an extract for matching, keeping the original field
    /// for emission if no merge succeeds.
    fn recognize(g: &NodeGraph, slice: Slice) -> Self {
        if let P::Nary(
            op @ (NaryOp::And | NaryOp::Or | NaryOp::Xor | NaryOp::Nand | NaryOp::Nor),
            args,
        ) = &g.get_node(slice.arg).payload
            && let &[a, b] = args.as_slice()
            && slice.width == g.get_node_ty(slice.arg).bit_count()
            && let Some(a) = Slice::whole(g, a).as_source_slice(g)
            && let Some(b) = Slice::whole(g, b).as_source_slice(g)
        {
            // These operators are commutative. Different fields may use
            // opposite operand orders.
            let mut pair = [a, b];
            pair.sort_unstable_by_key(|s| (s.arg.index, s.start));
            return Self::Bitwise(*op, pair);
        }
        Self::Bits(slice.as_source_slice(g).unwrap_or(slice))
    }

    fn join(self, low: Self) -> Option<Self> {
        match (self, low) {
            (Self::Bits(a), Self::Bits(b)) => a.join(b).map(Self::Bits),
            (Self::Bitwise(op, [a, b]), Self::Bitwise(other, [x, y])) if op == other => {
                Some(Self::Bitwise(op, [a.join(x)?, b.join(y)?]))
            }
            _ => None,
        }
    }

    fn extra_nodes(&self, g: &NodeGraph) -> usize {
        let partial = |s: &Slice| usize::from(s.width != g.get_node_ty(s.arg).bit_count());
        match self {
            Self::Bits(s) => partial(s),
            Self::Bitwise(_, [a, b]) => 1 + partial(a) + partial(b),
        }
    }

    fn emit(
        self,
        g: &mut NodeGraph,
        map: &[NodeRef],
        pos: &Option<PosData>,
        last_id: &mut usize,
    ) -> NodeRef {
        let mut emit_slice = |mut slice: Slice| {
            slice.arg = map[slice.arg.index];
            slice.emit(g, pos, last_id)
        };
        match self {
            Self::Bits(s) => emit_slice(s),
            Self::Bitwise(op, args) => {
                let ty = Type::Bits(args[0].width);
                let args = args.map(emit_slice);
                append_operation(g, ty, P::Nary(op, args.into()), pos, last_id)
            }
        }
    }
}

/// Combine maximal runs of adjacent fields in MSB-first order. Preserve
/// the original references for unmerged fields, including shared extracts.
fn plan_concat_simplification(
    g: &NodeGraph,
    parts: impl Iterator<Item = Slice>,
    fields: &mut Vec<Field>,
) {
    // Reuse the allocation across candidates which do not simplify.
    fields.clear();
    let mut parts = parts.map(|s| (s, Field::recognize(g, s))).peekable();
    while let Some((part, mut high)) = parts.next() {
        let mut field = Field::Bits(part);
        while let Some(&(_, low)) = parts.peek()
            && let Some(joined) = high.join(low)
        {
            parts.next();
            high = joined;
            field = joined;
        }
        fields.push(field);
    }
}

/// A rewrite may add dependencies immediately before the original node.
enum Wiring {
    Shift(Binop, usize),
    Concat(Vec<Field>),
}

/// A nonzero arithmetic overshift replicates the sign bit. For a logical
/// shift retain the surviving bits and pad on the side vacated by the shift.
fn wire_shift(
    g: &mut NodeGraph,
    op: Binop,
    arg: NodeRef,
    count: usize,
    zero: &mut Option<NodeRef>,
    pos: &Option<PosData>,
    last_id: &mut usize,
) -> P {
    let width = g.get_node_ty(arg).bit_count();
    if width == 0 || (count >= width && op != Binop::Shra) {
        return make_zero(width);
    }
    let count = count.min(width - 1);
    let kept = Slice {
        arg,
        start: if op == Binop::Shll { 0 } else { count },
        width: width - count,
    }
    .emit(g, pos, last_id);
    if op == Binop::Shra {
        return P::SignExt {
            arg: kept,
            new_bit_count: width,
        };
    }
    // Padding N lanes by 0, stride, ..., (N-1)*stride would allocate
    // quadratically many literal bits before the sparse sweep. Share a
    // zero bit and let the next fold materialize only surviving wide pads.
    let padding = if count <= u64::BITS as usize {
        make_zero(count)
    } else {
        let arg = *zero
            .get_or_insert_with(|| append_operation(g, Type::Bits(1), make_zero(1), pos, last_id));
        P::ZeroExt {
            arg,
            new_bit_count: count,
        }
    };
    let pad = append_operation(g, Type::Bits(count), padding, pos, last_id);
    let parts = if op == Binop::Shll {
        vec![kept, pad]
    } else {
        vec![pad, kept]
    };
    P::Nary(NaryOp::Concat, parts)
}

/// Plan on the current graph and rebuild it once, preserving external roots.
pub(super) fn simplify(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    remaining: &mut usize,
    max_nodes: usize,
) -> bool {
    let mut indices = HashMap::<NodeRef, Vec<usize>>::new();
    let mut plans = Vec::new();
    let mut uses = None;
    let mut fields = Vec::new();
    let mut space = max_nodes.saturating_sub(g.nodes.len());
    // Visit the final update before its predecessors. Compute liveness
    // only if update chains are present, once for this graph snapshot.
    for (i, node) in g.nodes.iter().enumerate().rev() {
        match &node.payload {
            P::Binop(op @ (Binop::Shll | Binop::Shrl | Binop::Shra), _, amount) => {
                if let Some(k) = get_literal_index(g, *amount) {
                    plans.push((i, Wiring::Shift(*op, k)));
                }
                continue;
            }
            P::BitSlice { arg, start, width } if *width != 0 => {
                let P::Nary(NaryOp::Concat, parts) = &g.get_node(*arg).payload else {
                    continue;
                };
                let ends = indices.entry(*arg).or_insert_with(|| {
                    let mut end = 0;
                    parts
                        .iter()
                        .rev()
                        .map(|&part| {
                            end += g.get_node_ty(part).bit_count();
                            end
                        })
                        .collect()
                });
                let Some(parts) = plan_slice_of_concat(g, parts, ends, *start, *width, remaining)
                else {
                    continue;
                };
                plan_concat_simplification(g, parts.into_iter(), &mut fields);
            }
            P::BitSliceUpdate { .. } => {
                let Some(counts) = uses.get_or_insert_with(|| compute_live_use_counts(g, roots))
                else {
                    return false;
                };
                let Some(parts) = plan_bit_slice_updates(g, NodeRef { index: i }, counts) else {
                    continue;
                };
                plan_concat_simplification(g, parts.into_iter(), &mut fields);
            }
            P::Nary(NaryOp::Concat, parts) if parts.len() > 1 => {
                plan_concat_simplification(
                    g,
                    parts.iter().map(|&r| Slice::whole(g, r)),
                    &mut fields,
                );
                if fields.len() == parts.len() {
                    continue;
                }
            }
            _ => continue,
        }
        // Slices of concats have their own field budget. New joins and
        // writes share the simplifier's existing limit on added nodes.
        if !matches!(node.payload, P::BitSlice { .. }) {
            let cost = fields.iter().map(|f| f.extra_nodes(g)).sum::<usize>();
            if cost > space {
                continue;
            }
            space -= cost;
        }
        plans.push((i, Wiring::Concat(std::mem::take(&mut fields))));
    }
    if plans.is_empty() {
        return false;
    }
    let mut zero = None;
    let mut plans = plans.into_iter().rev().peekable();
    rebuild_graph_with_insertions(g, params, roots, plans.len() * 2, |g, i, node, map| {
        let Some((_, plan)) = plans.next_if(|(at, _)| *at == i) else {
            return;
        };
        let replacement = match plan {
            Wiring::Shift(op, k) => {
                let P::Binop(_, arg, _) = node.payload else {
                    unreachable!()
                };
                wire_shift(g, op, arg, k, &mut zero, &node.pos, last_id)
            }
            Wiring::Concat(fields) => {
                let parts = fields
                    .into_iter()
                    .map(|f| f.emit(g, map, &node.pos, last_id))
                    .collect::<Vec<_>>();
                match parts.as_slice() {
                    [only] => P::Unop(Unop::Identity, *only),
                    _ => P::Nary(NaryOp::Concat, parts),
                }
            }
        };
        node.replace_payload(replacement);
    });
    true
}
