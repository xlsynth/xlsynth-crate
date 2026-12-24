// SPDX-License-Identifier: Apache-2.0

//! Express fixed shifts and slices that cross field boundaries as wiring.
//! Concat operands are stored most significant first. Offsets count from
//! the least significant bit, including when we walk a concat backwards.

use super::simplify::{get_literal_index, make_zero, simplify_slice};
use super::{append_operation, rebuild_graph_with_insertions};
use std::collections::HashMap;
use xlsynth_pir::ir::{Binop, NaryOp, NodeGraph, NodePayload as P, NodeRef, PosData, Type, Unop};

/// A contiguous, nonempty range of source bits.
#[derive(Clone, Copy)]
pub(super) struct Slice {
    pub arg: NodeRef,
    pub start: usize,
    pub width: usize,
}

impl Slice {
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

/// A rewrite may add dependencies immediately before the original node.
enum Wiring {
    Shift(Binop, usize),
    Concat(Vec<Slice>),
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
) -> bool {
    let mut indices = HashMap::<NodeRef, Vec<usize>>::new();
    let mut plans = Vec::new();
    for (i, node) in g.nodes.iter().enumerate() {
        match node.payload {
            P::Binop(op @ (Binop::Shll | Binop::Shrl | Binop::Shra), _, amount) => {
                if let Some(k) = get_literal_index(g, amount) {
                    plans.push((i, Wiring::Shift(op, k)));
                }
            }
            P::BitSlice { arg, start, width } if width != 0 => {
                let P::Nary(NaryOp::Concat, parts) = &g.get_node(arg).payload else {
                    continue;
                };
                let ends = indices.entry(arg).or_insert_with(|| {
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
                if let Some(fields) = plan_slice_of_concat(g, parts, ends, start, width, remaining)
                {
                    plans.push((i, Wiring::Concat(fields)));
                }
            }
            _ => continue,
        }
    }
    if plans.is_empty() {
        return false;
    }
    let mut zero = None;
    let mut plans = plans.into_iter().peekable();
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
                    .map(|mut field| {
                        field.arg = map[field.arg.index];
                        field.emit(g, &node.pos, last_id)
                    })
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
