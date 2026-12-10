// SPDX-License-Identifier: Apache-2.0
//! Specialize combinational wiring in projected block functions.
use crate::dce::compute_live_nodes;
use crate::ir::{Fn, NaryOp, NodePayload as P, NodeRef, Type, Unop};
use crate::ir_eval::{eval_pure_if_supported, evaluation_order};
use crate::ir_utils::{is_observable_effect_root, operands, remap_payload_with};
use crate::ir_value_utils::ir_bits_to_usize;

/// Evaluate constant expressions such as zero_ext(add(base, stride)).
fn constant(f: &Fn, n: NodeRef) -> Option<P> {
    let node = f.get_node(n);
    if !matches!(node.ty, Type::Bits(_))
        || !matches!(
            node.payload,
            P::Unop(..)
                | P::Nary(..)
                | P::BitSlice { .. }
                | P::ZeroExt { .. }
                | P::SignExt { .. }
                | P::Binop(..)
                | P::Sel { .. }
                | P::DynamicBitSlice { .. }
        )
    {
        return None;
    }
    let values = operands(&node.payload)
        .into_iter()
        .map(|arg| match &f.get_node(arg).payload {
            P::Literal(v) => Some(v),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    eval_pure_if_supported(node, &values).map(P::Literal)
}

/// Bypass a containing slice, extension or concat field. A slice spanning
/// fields still uses normal lowering. Bound work on large shared
/// concatenations.
fn slice(f: &Fn, mut arg: NodeRef, mut start: usize, width: usize) -> P {
    match &f.get_node(arg).payload {
        P::BitSlice {
            arg: base,
            start: lo,
            ..
        } => {
            arg = *base;
            start += lo;
        }
        P::ZeroExt { arg: base, .. } | P::SignExt { arg: base, .. } if matches!(f.get_node(*base).ty,Type::Bits(w) if start+width<=w) => {
            arg = *base
        }
        P::Nary(NaryOp::Concat, parts) => {
            let mut lo = 0;
            for &part in parts.iter().rev().take(512) {
                let Type::Bits(w) = f.get_node(part).ty else {
                    break;
                };
                if start < lo + w {
                    if start + width <= lo + w {
                        arg = part;
                        start -= lo;
                    }
                    break;
                }
                lo += w;
            }
        }
        _ => {} // The original slice is already a direct projection.
    }
    if start == 0 && f.get_node(arg).ty == Type::Bits(width) {
        P::Unop(Unop::Identity, arg)
    } else {
        P::BitSlice { arg, start, width }
    }
}

/// Simplify an already verified cycle or callee for native block execution.
/// Preserve event order and node indices. Unused nodes become Nil slots and
/// the resulting graph is for execution only, not serialization.
pub fn simplify_wiring(f: &mut Fn) {
    let Some(ret) = f.ret_node_ref else { return };
    let order = evaluation_order(f).collect::<Vec<_>>();
    // Rewriting a non-topological graph could change the interpreter's
    // traversal order of otherwise independent events.
    if !order.is_sorted_by_key(|n| n.index) {
        return;
    }
    let mut uses = vec![0usize; f.nodes.len()];
    uses[ret.index] += 1;
    for node in &f.nodes {
        for arg in operands(&node.payload) {
            uses[arg.index] += 1;
        }
    }
    let mut alias: Vec<_> = (0..f.nodes.len()).map(|index| NodeRef { index }).collect();
    for n in order {
        let payload = remap_payload_with(&f.get_node(n).payload, |(_, r)| alias[r.index]);
        let simplified = match &payload {
            P::DynamicBitSlice { arg, start, width }
                if let P::Literal(v) = &f.get_node(*start).payload
                    && let Ok(bits) = v.as_bits()
                    && let Some(offset) = ir_bits_to_usize(bits)
                    && let Type::Bits(w) = f.get_node(*arg).ty
                    && offset <= w
                    && *width <= w - offset =>
            {
                slice(f, *arg, offset, *width)
            }
            P::BitSlice { arg, start, width } => slice(f, *arg, *start, *width),
            P::SignExt { arg, .. } | P::ZeroExt { arg, .. }
                if f.get_node(*arg).ty == f.get_node(n).ty =>
            {
                P::Unop(Unop::Identity, *arg)
            }
            P::TupleIndex { tuple, index }
                if let P::Tuple(fields) = &f.get_node(*tuple).payload =>
            {
                P::Unop(Unop::Identity, fields[*index])
            }
            P::Nary(NaryOp::Concat, args) => {
                // Bound duplication for shared fields and depth for long
                // chains.
                let mut flat = vec![];
                for &arg in args {
                    if let P::Nary(NaryOp::Concat, parts) = &f.get_node(arg).payload
                        && (uses[arg.index] == 1 || parts.len() <= 8)
                        && flat.len() + parts.len() <= 512
                    {
                        flat.extend_from_slice(parts);
                    } else {
                        flat.push(arg);
                    }
                }
                P::Nary(NaryOp::Concat, flat)
            }
            _ => payload,
        };
        if let P::Unop(Unop::Identity, src) = simplified {
            alias[n.index] = src;
        }
        f.nodes[n.index].replace_payload(simplified);
        if let Some(literal) = constant(f, n) {
            f.nodes[n.index].replace_payload(literal);
        }
    }
    f.ret_node_ref = Some(alias[ret.index]);
    let live = compute_live_nodes(f, |p| {
        is_observable_effect_root(p)
            || matches!(
                p,
                P::ArrayIndex {
                    assumed_in_bounds: true,
                    ..
                } | P::ArrayUpdate {
                    assumed_in_bounds: true,
                    ..
                }
            )
    });
    for (node, keep) in f.nodes.iter_mut().zip(live) {
        if !keep && !matches!(node.payload, P::Param) {
            node.payload = P::Nil;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir_parser::Parser;

    #[test]
    fn wide_computed_offset_into_concatenated_fields() {
        let mut f = Parser::new(
            r#"fn field(a: bits[8] id=1, b: bits[8] id=2) -> bits[8] {
  ab: bits[16] = concat(a, b, id=3)
  four: bits[137] = literal(value=4, id=4)
  offset: bits[137] = add(four, four, id=5)
  ret high: bits[8] = dynamic_bit_slice(ab, offset, width=8, id=6)
}"#,
        )
        .parse_fn()
        .unwrap();
        simplify_wiring(&mut f);
        assert_eq!(f.ret_node_ref, Some(f.params[0]));
    }
}
