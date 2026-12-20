// SPDX-License-Identifier: Apache-2.0

//! Specialize combinational wiring in projected block functions.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Binop, Fn, NaryOp, NodeGraph, NodePayload as P, NodeRef, Type, Unop};
use xlsynth_pir::ir_eval::fold_literal_node;
use xlsynth_pir::ir_utils::remap_payload_with;
use xlsynth_pir::ir_value_utils::ir_bits_to_usize;
use xlsynth_pir::live_graph::compute_live_use_counts;

// Limit both the width of newly flattened concats and the cost of searching
// a shared concat for each slice.
const MAX_CONCAT_PARTS: usize = 512;

/// Find the input that contains the entire slice. Concat operands are MSB
/// first.
pub(super) fn find_slice_source(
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

/// Keep the lightweight pass restricted to scalar wiring expressions.
/// Multiplications requiring a resize are handled by the full simplifier.
fn fold_wiring_literal(g: &NodeGraph, n: NodeRef) -> Option<IrValue> {
    let node = g.get_node(n);
    let Type::Bits(width) = node.ty else {
        return None;
    };
    match node.payload {
        P::Binop(Binop::Smul | Binop::Umul, x, y)
            if g.get_node_ty(x)
                .bit_count()
                .checked_add(g.get_node_ty(y).bit_count())
                != Some(width) =>
        {
            None
        }
        P::Unop(..)
        | P::Nary(..)
        | P::BitSlice { .. }
        | P::ZeroExt { .. }
        | P::SignExt { .. }
        | P::Binop(..)
        | P::Sel { .. }
        | P::DynamicBitSlice { .. } => fold_literal_node(g, node),
        _ => None,
    }
}

/// Walk in dependency order. Forward each replacement immediately into later
/// users and the caller's output slots. Leave unused nodes for reachability
/// analysis to avoid changing the graph's indices.
pub(super) fn redirect_aliases(
    g: &mut NodeGraph,
    roots: &mut [NodeRef],
    mut rewrite: impl FnMut(&mut NodeGraph, NodeRef) -> Option<NodeRef>,
) -> bool {
    let mut changed = false;
    let mut aliases = g.node_refs();
    for index in 0..g.nodes.len() {
        let node = &mut g.nodes[index];
        match node.payload {
            P::Param | P::InputPort { .. } | P::RegisterRead { .. } | P::Nil => continue,
            P::Literal(_) => {
                // CSE may share literals, but they have no operands to remap.
            }
            _ => node.payload = remap_payload_with(&node.payload, |(_, r)| aliases[r.index]),
        }
        if let Some(replacement) = rewrite(g, NodeRef { index }) {
            changed = true;
            aliases[index] = replacement;
        }
    }
    for root in roots {
        *root = aliases[root.index];
    }
    changed
}

/// A slice covering its entire operand needs no native instruction.
fn make_slice_or_identity(f: &NodeGraph, arg: NodeRef, start: usize, width: usize) -> P {
    let (arg, start) = find_slice_source(f, arg, start, width).unwrap_or((arg, start));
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
/// Return whether a payload was changed or an alias was found.
pub fn simplify_graph_wiring(f: &mut NodeGraph, roots: &mut [NodeRef]) -> bool {
    let Some(uses) = compute_live_use_counts(f, roots) else {
        return false;
    };
    let mut changed = false;
    let redirected = redirect_aliases(f, roots, |f, n| {
        if let Some(simplified) = simplify_wiring_node(f, n, &uses) {
            if let P::Unop(Unop::Identity, src) = simplified {
                return Some(src);
            }
            if simplified != f.nodes[n.index].payload {
                f.nodes[n.index].replace_payload(simplified);
                changed = true;
            }
        }
        if let Some(literal) = fold_wiring_literal(f, n) {
            f.nodes[n.index].replace_payload(P::Literal(literal));
            changed = true;
        }
        None
    });
    changed || redirected
}

/// Find a simpler expression for a single remapped wiring operation.
fn simplify_wiring_node(f: &NodeGraph, n: NodeRef, uses: &[usize]) -> Option<P> {
    Some(match &f.get_node(n).payload {
        P::DynamicBitSlice { arg, start, width }
            if let P::Literal(IrValue::Bits(bits)) = &f.get_node(*start).payload
                && let Some(offset) = ir_bits_to_usize(bits)
                && offset
                    .checked_add(*width)
                    .is_some_and(|end| end <= f.get_node_ty(*arg).bit_count()) =>
        {
            make_slice_or_identity(f, *arg, offset, *width)
        }
        P::BitSlice { arg, start, width } => make_slice_or_identity(f, *arg, *start, *width),
        P::SignExt { arg, .. } | P::ZeroExt { arg, .. }
            if f.get_node(*arg).ty == f.get_node(n).ty =>
        {
            P::Unop(Unop::Identity, *arg)
        }
        P::TupleIndex { tuple, index } if let P::Tuple(fields) = &f.get_node(*tuple).payload => {
            P::Unop(Unop::Identity, fields[*index])
        }
        // Dead users do not contribute to the counts. Avoid copying a
        // single-use concat into those users as we walk the stored graph.
        P::Nary(NaryOp::Concat, args) if uses[n.index] != 0 => {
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
        P::Unop(Unop::Identity, src) => P::Unop(Unop::Identity, *src),
        _ => return None,
    })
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
    fn flatten_large_concat_only_into_its_single_live_user() {
        let f = Parser::new(
            r#"fn f(a: bits[1] id=1, b: bits[1] id=2) -> bits[10] {
  wide: bits[9] = concat(a, b, a, b, a, b, a, b, a, id=3)
  other: bits[10] = concat(wide, b, id=4)
  ret out: bits[10] = concat(wide, a, id=5)
}"#,
        )
        .parse_fn()
        .unwrap();
        let other = NodeRef { index: 4 };
        let out = f.ret_node_ref.unwrap();
        // Nine fields exceed the threshold for duplicating a shared concat.
        for (mut roots, expected_parts) in [(vec![out], 10), (vec![out, other], 2)] {
            let mut graph = f.graph.clone();
            simplify_graph_wiring(&mut graph, &mut roots);
            let P::Nary(NaryOp::Concat, parts) = &graph.get_node(out).payload else {
                panic!("expected a concat")
            };
            assert_eq!(parts.len(), expected_parts);
            assert_eq!(graph.get_node(other).payload, f.get_node(other).payload);
        }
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
        assert!(matches!(f.nodes[2].payload, P::Binop(Binop::Umul, ..)));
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
