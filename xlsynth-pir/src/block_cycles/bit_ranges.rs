// SPDX-License-Identifier: Apache-2.0

//! Structural bit routing shared by cycle checking and explicit legalization.
//! A recipe describes both the operands needed for a range and how to rebuild
//! that range. Logic, including a gate with a literal input, stays indivisible.

use std::collections::HashMap;

use crate::ir::{NaryOp, NodeGraph, NodePayload, NodeRef, Type, Unop};

/// A contiguous interval, indexed from the least significant bit.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct BitRange {
    pub start: usize,
    pub width: usize,
}

/// One requested portion of a bits-valued producer.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct Piece {
    pub node: NodeRef,
    pub range: BitRange,
}

/// Pieces in a concat follow IR operand order, most significant first.
pub(super) enum Wiring {
    Forward(Piece),
    Concat(Vec<Piece>),
    Reverse(Piece),
    Extend {
        arg: Piece,
        signed: bool,
        width: usize,
    },
    Zero(usize),
}

impl Wiring {
    /// Returns only the operands contributing to this selection.
    pub(super) fn inputs(&self) -> &[Piece] {
        match self {
            Self::Forward(arg) | Self::Reverse(arg) | Self::Extend { arg, .. } => {
                std::slice::from_ref(arg)
            }
            Self::Concat(args) => args,
            Self::Zero(_) => &[],
        }
    }
}

/// Per-graph offsets for concats reached by demand. A bus assembled from
/// many slices can itself have many narrow users.
#[derive(Default)]
pub(super) struct Routing {
    concat_ends: HashMap<NodeRef, Vec<usize>>,
}

impl Routing {
    /// Follows one level of static wiring. An opaque producer requires its
    /// complete value and returns `None`.
    pub(super) fn project(&mut self, graph: &NodeGraph, piece: Piece) -> Option<Wiring> {
        let node = graph.nodes.get(piece.node.index)?;
        let Type::Bits(size) = node.ty else {
            return None;
        };
        let BitRange { start, width } = piece.range;
        let end = start.checked_add(width)?;
        if end > size {
            return None;
        }
        // An empty slice has no contributing wires, even when its source
        // participates in feedback.
        if width == 0 && matches!(node.payload, NodePayload::BitSlice { .. }) {
            return Some(Wiring::Zero(0));
        }
        let part = |node, start, width| Piece {
            node,
            range: BitRange { start, width },
        };
        let bits = |arg: NodeRef| match graph.nodes.get(arg.index)?.ty {
            Type::Bits(n) => Some(n),
            _ => None,
        };
        Some(match &node.payload {
            NodePayload::Unop(Unop::Identity, arg) => Wiring::Forward(part(*arg, start, width)),
            NodePayload::BitSlice {
                arg, start: base, ..
            } => Wiring::Forward(part(*arg, base.checked_add(start)?, width)),
            NodePayload::Unop(Unop::Reverse, arg) => Wiring::Reverse(part(*arg, size - end, width)),
            NodePayload::Nary(NaryOp::Concat, args) => {
                let ends = match self.concat_ends.entry(piece.node) {
                    std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let mut offset = 0usize;
                        let mut ends = Vec::with_capacity(args.len());
                        for &arg in args.iter().rev() {
                            offset = offset.checked_add(bits(arg)?)?;
                            ends.push(offset);
                        }
                        entry.insert(ends)
                    }
                };
                let first = ends.partition_point(|&limit| limit <= start);
                let mut base = if first == 0 { 0 } else { ends[first - 1] };
                let mut pieces = Vec::new();
                for (&arg, &limit) in args[..args.len() - first].iter().rev().zip(&ends[first..]) {
                    let lo = start.max(base);
                    let hi = end.min(limit);
                    if lo < hi {
                        pieces.push(part(arg, lo - base, hi - lo));
                    }
                    base = limit;
                    if base >= end {
                        break;
                    }
                }
                pieces.reverse();
                match pieces.len() {
                    0 => Wiring::Zero(0),
                    1 => Wiring::Forward(pieces[0]),
                    _ => Wiring::Concat(pieces),
                }
            }
            NodePayload::ZeroExt { arg, .. } | NodePayload::SignExt { arg, .. } => {
                let source = bits(*arg)?;
                let signed = matches!(node.payload, NodePayload::SignExt { .. });
                if end <= source {
                    Wiring::Forward(part(*arg, start, width))
                } else if start < source {
                    Wiring::Extend {
                        arg: part(*arg, start, source - start),
                        signed,
                        width,
                    }
                } else if signed && source != 0 {
                    Wiring::Extend {
                        arg: part(*arg, source - 1, 1),
                        signed,
                        width,
                    }
                } else {
                    Wiring::Zero(width)
                }
            }
            _ => return None,
        })
    }
}
