// SPDX-License-Identifier: Apache-2.0

//! Combine fixed-position writes after simplification has forwarded reads
//! through earlier updates in an unrolled loop. For example, writing two
//! two-bit fields at offsets 1 and 5 of an eight-bit word gives
//! `base[7:8] ++ hi ++ base[3:5] ++ lo ++ base[0:1]`.
//! Later writes take precedence wherever fields overlap.

use super::simplify::get_literal_index;
use super::{append_operation, rebuild_graph_with_insertions};
use smallvec::{SmallVec, smallvec};
use std::collections::BTreeMap;
use xlsynth_pir::ir::{NaryOp, NodeGraph, NodePayload as P, NodeRef, PosData, Type, Unop};
use xlsynth_pir::live_graph::compute_live_use_counts;

/// A nonempty write, clipped to the destination. The input bit at a given
/// destination position is at that position minus the original offset.
#[derive(Clone, Copy)]
struct Write {
    offset: usize,
    value: NodeRef,
    width: usize,
}

impl Write {
    fn recognize(g: &NodeGraph, r: NodeRef) -> Option<(NodeRef, Self)> {
        let P::BitSliceUpdate {
            arg,
            start,
            update_value: value,
        } = g.get_node(r).payload
        else {
            return None;
        };
        let offset = get_literal_index(g, start)?;
        let available = g.get_node_ty(arg).bit_count().checked_sub(offset)?;
        let width = g.get_node_ty(value).bit_count().min(available);
        if width == 0 {
            return None;
        }
        Some((
            arg,
            Self {
                offset,
                value,
                width,
            },
        ))
    }
}

/// Adjacent slices of the same operands, possibly combined by a bitwise
/// operation. Reuse the original node only for a whole, unmerged value.
struct Field {
    reuse: Option<NodeRef>,
    width: usize,
    op: Option<NaryOp>,
    slices: SmallVec<[(NodeRef, usize); 2]>,
}

impl Field {
    /// A split write uses only the surviving slice of its value. Keep its
    /// computation shared even if other slices of that write also survive.
    fn from_piece(g: &NodeGraph, value: NodeRef, start: usize, width: usize) -> Self {
        if width != g.get_node_ty(value).bit_count() {
            return Self {
                reuse: None,
                width,
                op: None,
                slices: smallvec![(value, start)],
            };
        }
        let mut field = Self {
            reuse: Some(value),
            width,
            op: None,
            slices: smallvec![],
        };
        match &g.get_node(value).payload {
            P::BitSlice { arg, start, .. } => field.slices.push((*arg, *start)),
            // Only operations acting independently on each pair of bits
            // commute with joining adjacent fields.
            P::Nary(
                op @ (NaryOp::And | NaryOp::Or | NaryOp::Xor | NaryOp::Nand | NaryOp::Nor),
                args,
            ) if args.len() == 2 => {
                for &r in args {
                    let P::BitSlice { arg, start, .. } = g.get_node(r).payload else {
                        field.slices.clear();
                        return field;
                    };
                    field.slices.push((arg, start));
                }
                // The extracts may appear in different orders at different
                // offsets.
                field
                    .slices
                    .sort_unstable_by_key(|(r, start)| (r.index, *start));
                field.op = Some(*op);
            }
            // Opaque write values are still usable as individual concat fields.
            _ => {}
        }
        field
    }

    /// Join low and high pieces only if each source advances by the same
    /// distance as the destination.
    fn extend(&mut self, high: &Self) -> bool {
        if self.slices.is_empty()
            || self.op != high.op
            || self.slices.len() != high.slices.len()
            || !self
                .slices
                .iter()
                .zip(&high.slices)
                .all(|(&(arg, lo), &(next, hi))| {
                    arg == next && lo.checked_add(self.width) == Some(hi)
                })
        {
            return false;
        }
        self.reuse = None;
        self.width += high.width;
        true
    }

    fn extra_nodes(&self, g: &NodeGraph) -> usize {
        if self.reuse.is_some() {
            return 0;
        }
        usize::from(self.op.is_some())
            + self
                .slices
                .iter()
                .filter(|(r, _)| g.get_node_ty(*r).bit_count() != self.width)
                .count()
    }

    fn emit(
        self,
        g: &mut NodeGraph,
        mapping: &[NodeRef],
        pos: &Option<PosData>,
        last_id: &mut usize,
    ) -> NodeRef {
        if let Some(value) = self.reuse {
            return mapping[value.index];
        }
        let width = self.width;
        let mut parts = self.slices.into_iter().map(|(src, start)| {
            let arg = mapping[src.index];
            if g.get_node_ty(arg).bit_count() == width {
                arg
            } else {
                append_operation(
                    g,
                    Type::Bits(width),
                    P::BitSlice { arg, start, width },
                    pos,
                    last_id,
                )
            }
        });
        let Some(op) = self.op else {
            return parts.next().expect("a merged field has a source");
        };
        let payload = P::Nary(op, parts.collect());
        append_operation(g, Type::Bits(width), payload, pos, last_id)
    }
}

/// Disjoint visible fields of a complete word, in increasing bit order.
struct Plan {
    fields: Vec<Field>,
}

impl Plan {
    /// Each boundary names the write that supplies bits up to the next
    /// boundary. Starting with the base word fills gaps automatically.
    fn combine(g: &NodeGraph, base: NodeRef, writes: &[Write]) -> Self {
        let width = g.get_node_ty(base).bit_count();
        let original = Write {
            offset: 0,
            value: base,
            width,
        };
        let mut pieces = BTreeMap::from([(0, original)]);
        // The graph walk collected writes newest first. Replay them in
        // program order so the last write to each bit wins. Preserve the
        // previous source at the high end before removing covered boundaries.
        for &write in writes.iter().rev() {
            let end = write.offset + write.width;
            if end < width {
                let (_, &suffix) = pieces
                    .range(..=end)
                    .next_back()
                    .expect("the first piece starts at bit zero");
                pieces.insert(end, suffix);
            }
            while let Some((&key, _)) = pieces.range(write.offset..end).next() {
                pieces.remove(&key);
            }
            pieces.insert(write.offset, write);
        }
        let mut fields: Vec<Field> = Vec::with_capacity(pieces.len());
        let mut pieces = pieces.into_iter().peekable();
        while let Some((start, source)) = pieces.next() {
            let end = pieces.peek().map_or(width, |&(next, _)| next);
            let field = Field::from_piece(g, source.value, start - source.offset, end - start);
            if !fields.last_mut().is_some_and(|f| f.extend(&field)) {
                fields.push(field);
            }
        }
        Self { fields }
    }

    fn extra_nodes(&self, g: &NodeGraph) -> usize {
        self.fields.iter().map(|f| f.extra_nodes(g)).sum()
    }

    /// The final update node becomes the concat, with the high field first.
    fn emit(
        self,
        g: &mut NodeGraph,
        mapping: &[NodeRef],
        pos: &Option<PosData>,
        last_id: &mut usize,
    ) -> P {
        let parts: Vec<_> = self
            .fields
            .into_iter()
            .rev()
            .map(|f| f.emit(g, mapping, pos, last_id))
            .collect();
        if parts.len() == 1 {
            P::Unop(Unop::Identity, parts[0])
        } else {
            P::Nary(NaryOp::Concat, parts)
        }
    }
}

/// Partition the live graph into maximal single-use chains before mutation.
/// Each write inserts at most two boundaries, each removed at most once.
/// Planning n writes takes O(n log n) time and O(n) space across all chains.
pub(super) fn simplify(
    g: &mut NodeGraph,
    params: &mut [NodeRef],
    roots: &mut [NodeRef],
    last_id: &mut usize,
    max_nodes: usize,
) -> bool {
    if !g
        .nodes
        .iter()
        .any(|n| matches!(n.payload, P::BitSliceUpdate { .. }))
    {
        return false;
    }
    let Some(mut uses) = compute_live_use_counts(g, roots) else {
        return false;
    };
    let space = max_nodes.saturating_sub(g.nodes.len());
    let mut extra = 0;
    let mut plans = vec![];
    let mut writes = vec![];
    for i in (0..g.nodes.len()).rev() {
        if uses[i] == 0 || !matches!(g.nodes[i].payload, P::BitSliceUpdate { .. }) {
            continue;
        }
        writes.clear();
        let mut base = NodeRef { index: i };
        while let Some((arg, w)) = Write::recognize(g, base) {
            uses[base.index] = 0;
            writes.push(w);
            base = arg;
            if uses[base.index] != 1 {
                break;
            }
        }
        if writes.len() >= 2 {
            let plan = Plan::combine(g, base, &writes);
            let cost = plan.extra_nodes(g);
            if cost <= space - extra {
                plans.push((i, plan));
                extra += cost;
            }
        }
    }
    if plans.is_empty() {
        return false;
    }
    let mut plans = plans.into_iter().rev().peekable();
    rebuild_graph_with_insertions(g, params, roots, extra, |g, i, node, mapping| {
        if let Some((_, plan)) = plans.next_if(|(index, _)| *index == i) {
            let replacement = plan.emit(g, mapping, &node.pos, last_id);
            node.replace_payload(replacement);
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::simplify::optimize_graph;
    use xlsynth_pir::{IrValue, ir::Fn, ir_eval::eval_fn, ir_parser::Parser};

    /// Check every input of a small function before inspecting the rewrite.
    fn check(ir: &str) -> Fn {
        let original = Parser::new(ir).parse_fn().unwrap();
        let mut f = original.clone();
        optimize_graph(
            &mut f.graph,
            &mut f.params,
            f.ret_node_ref.as_mut_slice(),
            &mut 0,
        );
        let widths: Vec<_> = f
            .params
            .iter()
            .map(|&r| f.get_node_ty(r).bit_count())
            .collect();
        let total: usize = widths.iter().sum();
        assert!(total <= 10);
        for mut bits in 0..1u64 << total {
            let inputs: Vec<_> = widths
                .iter()
                .map(|&w| {
                    let value = bits & ((1 << w) - 1);
                    bits >>= w;
                    IrValue::make_ubits(w, value).unwrap()
                })
                .collect();
            assert_eq!(eval_fn(&original, &inputs), eval_fn(&f, &inputs));
        }
        f
    }

    #[test]
    fn assemble_permuted_fields_and_combine_overwriting_bitwise_updates() {
        for (name, op) in [
            ("and", NaryOp::And),
            ("or", NaryOp::Or),
            ("xor", NaryOp::Xor),
            ("nand", NaryOp::Nand),
            ("nor", NaryOp::Nor),
        ] {
            let f = check(&format!(
                r#"fn f(a: bits[2] id=1, b: bits[2] id=2, c: bits[2] id=3) -> bits[4] {{
  z: bits[4] = literal(value=0, id=4)
  k0: bits[3] = literal(value=0, id=5)
  k1: bits[3] = literal(value=1, id=6)
  k2: bits[3] = literal(value=2, id=7)
  k3: bits[3] = literal(value=3, id=8)
  a0: bits[1] = bit_slice(a, start=0, width=1, id=9)
  a1: bits[1] = bit_slice(a, start=1, width=1, id=10)
  b0: bits[1] = bit_slice(b, start=0, width=1, id=11)
  b1: bits[1] = bit_slice(b, start=1, width=1, id=12)
  c0: bits[1] = bit_slice(c, start=0, width=1, id=13)
  c1: bits[1] = bit_slice(c, start=1, width=1, id=14)
  u0: bits[4] = bit_slice_update(z, k2, a0, id=15)
  u1: bits[4] = bit_slice_update(u0, k3, a1, id=16)
  u2: bits[4] = bit_slice_update(u1, k1, b1, id=17)
  u3: bits[4] = bit_slice_update(u2, k0, b0, id=18)
  old0: bits[1] = bit_slice(u3, start=2, width=1, id=19)
  x: bits[1] = {name}(old0, c0, id=20)
  u4: bits[4] = bit_slice_update(u3, k2, x, id=21)
  old1: bits[1] = bit_slice(u4, start=3, width=1, id=22)
  y: bits[1] = {name}(c1, old1, id=23)
  ret result: bits[4] = bit_slice_update(u4, k3, y, id=24)
}}"#,
            ));
            let P::Nary(NaryOp::Concat, fields) = &f.get_node(f.ret_node_ref.unwrap()).payload
            else {
                panic!("expected a concat")
            };
            assert_eq!(fields.len(), 2);
            assert_eq!(fields[1], f.params[1]);
            assert_eq!(
                f.get_node(fields[0]).payload,
                P::Nary(op, vec![f.params[0], f.params[2]])
            );
        }
    }

    #[test]
    fn preserve_carry_boundaries_of_independent_adds() {
        let f = check(
            r#"fn f(a: bits[4] id=1, b: bits[4] id=2) -> bits[4] {
  k0: bits[3] = literal(value=0, id=3)
  k2: bits[3] = literal(value=2, id=4)
  a0: bits[2] = bit_slice(a, start=0, width=2, id=5)
  a1: bits[2] = bit_slice(a, start=2, width=2, id=6)
  b0: bits[2] = bit_slice(b, start=0, width=2, id=7)
  b1: bits[2] = bit_slice(b, start=2, width=2, id=8)
  lo: bits[2] = add(a0, b0, id=9)
  hi: bits[2] = add(a1, b1, id=10)
  low: bits[4] = bit_slice_update(a, k0, lo, id=11)
  ret result: bits[4] = bit_slice_update(low, k2, hi, id=12)
}"#,
        );
        assert!(
            matches!(&f.get_node(f.ret_node_ref.unwrap()).payload, P::Nary(NaryOp::Concat, args) if args.len() == 2)
        );
    }

    #[test]
    fn coalesce_a_partial_word_and_keep_the_shared_prefix() {
        let f = check(
            r#"fn f(a: bits[4] id=1, b: bits[4] id=2) -> (bits[4], bits[4]) {
  k0: bits[129] = literal(value=0, id=3)
  k1: bits[129] = literal(value=1, id=4)
  k2: bits[129] = literal(value=2, id=5)
  b0: bits[1] = bit_slice(b, start=0, width=1, id=6)
  b1: bits[1] = bit_slice(b, start=1, width=1, id=7)
  b2: bits[1] = bit_slice(b, start=2, width=1, id=8)
  shared: bits[4] = bit_slice_update(a, k0, b0, id=9)
  u1: bits[4] = bit_slice_update(shared, k2, b2, id=10)
  u2: bits[4] = bit_slice_update(u1, k1, b1, id=11)
  ret out: (bits[4], bits[4]) = tuple(shared, u2, id=12)
}"#,
        );
        let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected two outputs")
        };
        assert!(matches!(
            f.get_node(fields[0]).payload,
            P::BitSliceUpdate { .. }
        ));
        let P::Nary(NaryOp::Concat, parts) = &f.get_node(fields[1]).payload else {
            panic!("expected the partial update to become a concat")
        };
        assert_eq!(parts.len(), 3);
        assert_eq!(
            f.get_node(parts[1]).payload,
            P::BitSlice {
                arg: f.params[1],
                start: 1,
                width: 2
            }
        );
    }

    #[test]
    fn combine_gaps_partial_overlaps_and_truncated_writes() {
        for at in [1, 3, 4] {
            let f = check(&format!(
                r#"fn f(a: bits[5] id=1, b: bits[2] id=2, c: bits[2] id=3) -> bits[5] {{
  low: bits[3] = literal(value=0, id=4)
  at: bits[3] = literal(value={at}, id=5)
  u: bits[5] = bit_slice_update(a, low, b, id=6)
  ret result: bits[5] = bit_slice_update(u, at, c, id=7)
}}"#
            ));
            assert_eq!(
                f.nodes
                    .iter()
                    .filter(|n| matches!(n.payload, P::BitSliceUpdate { .. }))
                    .count(),
                0
            );
        }
    }
}
