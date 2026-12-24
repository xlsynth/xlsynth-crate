// SPDX-License-Identifier: Apache-2.0

//! Combine fixed-position writes after simplification has forwarded reads
//! through earlier updates in an unrolled loop. For example, writing two
//! two-bit fields at offsets 1 and 5 of an eight-bit word gives
//! `base[7:8] ++ hi ++ base[3:5] ++ lo ++ base[0:1]`.
//! Later writes take precedence wherever fields overlap.

use super::bitvector_wiring::Slice;
use super::simplify::get_literal_index;
use std::collections::BTreeMap;
use xlsynth_pir::ir::{NodeGraph, NodePayload as P, NodeRef};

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

/// Walk a maximal single-use chain backwards, marking each writer as
/// consumed in the live counts. A shared prefix remains a separate value.
/// Replay the writes oldest first, keeping just the visible field boundaries.
/// Each write adds at most two boundaries and each is removed at most once,
/// so planning n writes costs O(n log n) time and O(n) space.
pub(super) fn plan_bit_slice_updates(
    g: &NodeGraph,
    mut base: NodeRef,
    uses: &mut [usize],
) -> Option<Vec<Slice>> {
    if uses[base.index] == 0 {
        return None;
    }
    let mut writes = Vec::new();
    while let Some((arg, write)) = Write::recognize(g, base) {
        uses[base.index] = 0;
        writes.push(write);
        base = arg;
        if uses[base.index] != 1 {
            break;
        }
    }
    if writes.len() < 2 {
        return None;
    }
    let width = g.get_node_ty(base).bit_count();
    let original = Write {
        offset: 0,
        value: base,
        width,
    };
    let mut pieces = BTreeMap::from([(0, original)]);
    // Preserve the source at the high end before removing covered boundaries.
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

    // Concat takes the most significant field first. Unwritten gaps
    // still point at the original word.
    let mut end = width;
    let mut fields = Vec::with_capacity(pieces.len());
    for (start, source) in pieces.into_iter().rev() {
        fields.push(Slice {
            arg: source.value,
            start: start - source.offset,
            width: end - start,
        });
        end = start;
    }
    Some(fields)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::simplify::optimize_graph;
    use xlsynth_pir::{
        IrValue,
        ir::{Fn, NaryOp},
        ir_eval::eval_fn,
        ir_parser::Parser,
    };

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
        // The low bit forwarded from the shared update also comes from b.
        // Join it with the next two writes, leaving just a[3:4] ++ b[0:3].
        assert_eq!(parts.len(), 2);
        assert_eq!(
            f.get_node(parts[0]).payload,
            P::BitSlice {
                arg: f.params[0],
                start: 3,
                width: 1
            }
        );
        assert_eq!(
            f.get_node(parts[1]).payload,
            P::BitSlice {
                arg: f.params[1],
                start: 0,
                width: 3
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
