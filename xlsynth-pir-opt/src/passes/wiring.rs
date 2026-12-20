// SPDX-License-Identifier: Apache-2.0

//! Specialize combinational wiring in projected block functions.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Fn, NaryOp, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::ir_eval::fold_literal_node;
use xlsynth_pir::ir_utils::{operands, remap_payload_with};
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;

// Limit both the width of newly flattened concats and the cost of searching
// a shared concat for each slice.
const MAX_CONCAT_PARTS: usize = 512;

/// Find the input that contains the entire slice. Concat operands are MSB
/// first.
fn slice_source(
    f: &NodeGraph,
    arg: NodeRef,
    mut start: usize,
    width: usize,
) -> Option<(NodeRef, usize)> {
    match &f.get_node(arg).payload {
        P::BitSlice { arg, start: lo, .. } => Some((*arg, start + lo)),
        P::ZeroExt { arg, .. } | P::SignExt { arg, .. } => {
            (start + width <= f.get_node_ty(*arg).bit_count()).then_some((*arg, start))
        }
        P::Nary(NaryOp::Concat, parts) => {
            for &part in parts.iter().rev().take(MAX_CONCAT_PARTS) {
                let bits = f.get_node_ty(part).bit_count();
                if start < bits {
                    return (width <= bits - start).then_some((part, start));
                }
                start -= bits;
            }
            None
        }
        _ => None,
    }
}

/// A slice covering its entire operand needs no native instruction.
fn slice(f: &NodeGraph, arg: NodeRef, start: usize, width: usize) -> P {
    let (arg, start) = slice_source(f, arg, start, width).unwrap_or((arg, start));
    if start == 0 && f.get_node(arg).ty == Type::Bits(width) {
        P::Unop(Unop::Identity, arg)
    } else {
        P::BitSlice { arg, start, width }
    }
}

/// Simplify a verified cycle or callee in place, preserving node and event
/// order.
pub fn simplify_wiring(f: &mut Fn) {
    if let Some(ret) = &mut f.ret_node_ref {
        simplify_graph_wiring(&mut f.graph, std::slice::from_mut(ret));
    }
}

/// Specialize wiring and redirect every external use of an eliminated alias.
/// References in `roots` are updated without changing their order.
pub fn simplify_graph_wiring(f: &mut NodeGraph, roots: &mut [NodeRef]) {
    let mut uses = vec![0usize; f.nodes.len()];
    for root in roots.iter() {
        uses[root.index] += 1;
    }
    for (index, node) in f.nodes.iter().enumerate() {
        for arg in operands(&node.payload) {
            // A new topological sort could reorder independent events.
            if arg.index >= index {
                return;
            }
            uses[arg.index] += 1;
        }
    }
    let mut alias = f.node_refs();
    for index in 0..f.nodes.len() {
        let n = NodeRef { index };
        if matches!(f.get_node(n).payload, P::Param | P::Literal(_) | P::Nil) {
            continue;
        }
        let payload = remap_payload_with(&f.get_node(n).payload, |(_, r)| alias[r.index]);
        let simplified = match &payload {
            P::DynamicBitSlice { arg, start, width }
                if let P::Literal(IrValue::Bits(bits)) = &f.get_node(*start).payload
                    && let Some(offset) = ir_bits_to_usize(bits)
                    && offset
                        .checked_add(*width)
                        .is_some_and(|end| end <= f.get_node_ty(*arg).bit_count()) =>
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
                // Only duplicate small concats shared by multiple users.
                let mut flat = vec![];
                for &arg in args {
                    if let P::Nary(NaryOp::Concat, parts) = &f.get_node(arg).payload
                        && (uses[arg.index] == 1 || parts.len() <= 8)
                        && flat.len() + parts.len() <= MAX_CONCAT_PARTS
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
            continue;
        }
        f.nodes[n.index].replace_payload(simplified);
        if let Some(literal) = fold_literal_node(f, f.get_node(n)) {
            f.nodes[n.index].replace_payload(P::Literal(literal));
        }
    }
    for root in roots {
        *root = alias[root.index];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::block_eval::BlockEvalPlan;
    use xlsynth_pir::ir_eval::eval_fn;
    use xlsynth_pir::ir_parser::Parser;

    #[test]
    fn graph_wiring_redirects_port_and_register_roots_in_order()
    -> Result<(), Box<dyn std::error::Error>> {
        let ir = r#"package test
top block delay(clk: clock, x: bits[8], y: bits[8]) {
  reg q(bits[8])
  x: bits[8] = input_port(name=x, id=1)
  old: bits[8] = register_read(register=q, id=2)
  forwarded: bits[8] = identity(x, id=3)
  delayed: bits[8] = identity(old, id=4)
  w: () = register_write(forwarded, register=q, id=5)
  y: () = output_port(delayed, name=y, id=6)
}"#;
        let package = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let plan = BlockEvalPlan::prepare_graph(&package, "delay")?;
        let mut cycle = plan.graph().clone();
        let [x, q] = cycle.params[..] else {
            panic!("expected input port and register read")
        };
        simplify_graph_wiring(&mut cycle.graph, &mut cycle.results);
        assert_eq!(cycle.results, [q, x]);
        Ok(())
    }

    #[test]
    fn narrow_product_keeps_its_declared_width_for_the_next_add() {
        let mut f = Parser::new(
            r#"fn offset() -> bits[32] {
  stride: bits[32] = literal(value=65537, id=1)
  product: bits[32] = umul(stride, stride, id=2)
  ret sum: bits[32] = add(product, stride, id=3)
}"#,
        )
        .parse_fn()
        .unwrap();
        let expected = eval_fn(&f, &[]);
        simplify_wiring(&mut f);
        assert_eq!(eval_fn(&f, &[]), expected);
    }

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
