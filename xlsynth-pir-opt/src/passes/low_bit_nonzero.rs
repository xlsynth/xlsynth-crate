// SPDX-License-Identifier: Apache-2.0

//! Test low bits for nonzero before an optional two's-complement negation.
//!
//! For `x: u32`, `or_reduce((p ? -x : x)[0:8])` equals
//! `or_reduce(x[0:8])`: negation modulo 2^8 preserves zero. A slice
//! starting above bit zero, or a set of slices with holes, does not have this
//! property. Retained negation/select consumers conservatively block the
//! rewrite.

use std::collections::BTreeSet;

use crate::ir_cost::IrCost;
use crate::ir_match::MatchCtx;
use xlsynth_pir::ir::{self, NaryOp, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils;

/// One scalar reduction of a contiguous low prefix of a common operand.
struct LowPrefix {
    arg: NodeRef,
    width: usize,
}

/// Finds a contiguous low prefix through scalar ORs and reduction/slice leaves.
fn low_prefix(f: &ir::Fn, root: NodeRef, remaining: &mut usize) -> Option<LowPrefix> {
    let ctx = MatchCtx::new(f);
    if !matches!(
        f.get_node(root).payload,
        NodePayload::Nary(NaryOp::Or, _) | NodePayload::Unop(Unop::OrReduce, _)
    ) {
        return None;
    }
    if ctx.bits_width(root) != Some(1) {
        return None;
    }
    // OR is idempotent, so each shared node need only be visited once.
    // Multiplicity-preserving associative flattening can expand a small shared
    // DAG exponentially; this traversal is bounded by reachable nodes/edges.
    let mut pending = vec![root];
    let mut visited = BTreeSet::new();
    let mut source = None;
    let mut intervals = Vec::new();
    while let Some(leaf) = pending.pop() {
        *remaining = remaining.checked_sub(1)?;
        if !visited.insert(leaf.index) {
            continue;
        }
        if let NodePayload::Nary(NaryOp::Or, operands) = &f.get_node(leaf).payload {
            *remaining = remaining.checked_sub(operands.len()).or_else(|| {
                *remaining = 0;
                None
            })?;
            pending.extend(operands.iter().copied());
            continue;
        }
        let operand = match f.get_node(leaf).payload {
            NodePayload::Unop(Unop::OrReduce, arg) => arg,
            NodePayload::BitSlice { width: 1, .. } => leaf,
            _ => return None,
        };
        let (arg, start, width) = match f.get_node(operand).payload {
            NodePayload::BitSlice { arg, start, width } => (arg, start, width),
            _ => (operand, 0, ctx.bits_width(operand)?),
        };
        if source.is_some_and(|previous| previous != arg) {
            return None;
        }
        source = Some(arg);
        intervals.push((start, start.checked_add(width)?));
    }
    intervals.sort_unstable();
    let mut end = 0;
    for (start, limit) in intervals {
        if start > end {
            return None;
        }
        end = end.max(limit);
    }
    (end > 0).then_some(LowPrefix {
        arg: source?,
        width: end,
    })
}

/// Returns the input of negation or either ordering of select(x, -x).
fn before_negation(f: &ir::Fn, node: NodeRef) -> Option<(NodeRef, NodeRef)> {
    match &f.get_node(node).payload {
        NodePayload::Unop(Unop::Neg, arg) => Some((*arg, node)),
        NodePayload::Sel {
            selector,
            cases,
            default: None,
        } if cases.len() == 2 && MatchCtx::new(f).bits_width(*selector) == Some(1) => {
            for (plain, negated) in [(cases[0], cases[1]), (cases[1], cases[0])] {
                if matches!(
                    f.get_node(negated).payload,
                    NodePayload::Unop(Unop::Neg, arg) if arg == plain
                ) {
                    return Some((plain, negated));
                }
            }
            None
        }
        _ => None,
    }
}

/// One scalar predicate and its negation-independent low prefix.
struct Rewrite {
    root: NodeRef,
    source: NodeRef,
    negated: NodeRef,
    arg: NodeRef,
    width: usize,
}

/// Builds a basis-IR candidate while leaving the original function untouched.
fn candidate(f: &ir::Fn) -> Option<(ir::Fn, usize)> {
    // A visited set bounds one root's traversal, but overlapping roots can
    // still repeat quadratic work. Share a linear visit budget across roots;
    // exhaustion only loses optimization opportunities, never correctness.
    let size = f.nodes.iter().fold(f.nodes.len(), |size, node| {
        if let NodePayload::Nary(NaryOp::Or, operands) = &node.payload {
            size.saturating_add(operands.len())
        } else {
            size
        }
    });
    candidate_with_budget(f, &mut size.saturating_mul(16))
}

fn candidate_with_budget(f: &ir::Fn, remaining: &mut usize) -> Option<(ir::Fn, usize)> {
    let dead = crate::passes::dce::get_dead_nodes(f);
    let mut live = vec![true; f.nodes.len()];
    for node in dead {
        live[node.index] = false;
    }
    let mut matches = Vec::new();
    for (index, live) in live.into_iter().enumerate() {
        let root = NodeRef { index };
        if *remaining == 0 {
            break;
        }
        if !live {
            continue;
        }
        let Some(prefix) = low_prefix(f, root, remaining) else {
            continue;
        };
        if let Some((arg, negated)) = before_negation(f, prefix.arg) {
            matches.push(Rewrite {
                root,
                source: prefix.arg,
                negated,
                arg,
                width: prefix.width,
            });
        }
    }
    if matches.is_empty() {
        return None;
    }
    let mut result = f.clone();
    let mut last_id = ir_utils::max_node_text_id(&f.nodes);
    for &Rewrite {
        root, arg, width, ..
    } in &matches
    {
        let reduced = if MatchCtx::new(f).bits_width(arg) == Some(width) {
            arg
        } else {
            let slice = NodeRef {
                index: result.nodes.len(),
            };
            result.nodes.push(ir::Node {
                text_id: ir_utils::allocate_node_id(&mut last_id),
                name: None,
                ty: Type::Bits(width),
                payload: NodePayload::BitSlice {
                    arg,
                    start: 0,
                    width,
                },
                pos: None,
            });
            slice
        };
        result.nodes[root.index].payload = NodePayload::Unop(Unop::OrReduce, reduced);
    }
    // A small raw-cost gain with retained arithmetic can become a regression
    // after ordinary cut rewriting. Require the bypassed computation to die
    // after all replacements, including a select's separately shared negation
    // arm. Reject the combined candidate atomically before any gate estimates.
    let mut dead = vec![false; result.nodes.len()];
    for node in crate::passes::dce::get_dead_nodes(&result) {
        dead[node.index] = true;
    }
    if matches
        .iter()
        .any(|rewrite| !dead[rewrite.source.index] || !dead[rewrite.negated.index])
    {
        return None;
    }
    ir_utils::compact_and_toposort_in_place(&mut result).ok()?;
    Some((result, matches.len()))
}

/// Installs the rewrite only when whole-function area/delay strictly improve.
///
/// Ties, invalid costs, and evaluation errors preserve the input.
/// Retained negation/select consumers block costing.
///
/// # Panics
/// Panics if allocating a new node would overflow the node ID.
pub fn rewrite_with_evaluator(
    f: &mut ir::Fn,
    evaluator: &mut impl FnMut(&ir::Fn) -> Result<IrCost, String>,
) -> usize {
    let Some((rewritten, count)) = candidate(f) else {
        return 0;
    };
    crate::ir_cost::apply_if_profitable(f, rewritten, count, evaluator)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;

    fn sample(shape: &str) -> ir::Fn {
        let tail = match shape {
            "empty" => {
                "  lo: bits[0] = bit_slice(v, start=0, width=0, id=5)\n  ret out: bits[1] = or_reduce(lo, id=6)"
            }
            "offset" => {
                "  lo: bits[3] = bit_slice(v, start=1, width=3, id=5)\n  ret out: bits[1] = or_reduce(lo, id=6)"
            }
            "gap" => {
                "  a: bits[1] = bit_slice(v, start=0, width=1, id=5)\n  b: bits[1] = bit_slice(v, start=2, width=1, id=6)\n  ret out: bits[1] = or(a, b, id=7)"
            }
            "decomposed" => {
                "  a: bits[1] = bit_slice(v, start=0, width=1, id=5)\n  b: bits[2] = bit_slice(v, start=1, width=2, id=6)\n  br: bits[1] = or_reduce(b, id=7)\n  nested: bits[1] = or(br, a, id=8)\n  ret out: bits[1] = or(a, nested, id=9)"
            }
            _ => {
                "  lo: bits[3] = bit_slice(v, start=0, width=3, id=5)\n  ret out: bits[1] = or_reduce(lo, id=6)"
            }
        };
        let text = format!(
            "package test\n\ntop fn main(x: bits[8] id=1, p: bits[1] id=2) -> bits[1] {{\n  n: bits[8] = neg(x, id=3)\n  v: bits[8] = sel(p, cases=[x, n], id=4)\n{tail}\n}}"
        );
        Parser::new(&text)
            .parse_and_validate_package()
            .unwrap()
            .get_top_fn()
            .unwrap()
            .clone()
    }

    #[test]
    fn rejects_offset_and_gapped_slices_but_accepts_overlapping_contiguous_slices() {
        for shape in ["empty", "offset", "gap"] {
            assert!(candidate(&sample(shape)).is_none(), "{shape}");
        }
        for shape in ["single", "decomposed"] {
            let (rewritten, count) = candidate(&sample(shape)).unwrap();
            assert!(count > 0);
            xlsynth_pir::ir_verify::verify_function(&rewritten).unwrap();
            let rewritten = crate::passes::dce::remove_dead_nodes(&rewritten);
            assert!(
                !rewritten
                    .nodes
                    .iter()
                    .any(|node| matches!(node.payload, NodePayload::Unop(Unop::Neg, _)))
            );
        }
    }

    fn sharing_sample(operand: &str, tail: &str, ret_ty: &str) -> ir::Fn {
        let text = format!(
            "package test\n\ntop fn main(x: bits[8] id=1, p: bits[1] id=2) -> {ret_ty} {{\n  n: bits[8] = neg(x, id=3)\n  v: bits[8] = sel(p, cases=[x, n], id=4)\n  lo: bits[3] = bit_slice({operand}, start=0, width=3, id=5)\n  result: bits[1] = or_reduce(lo, id=6)\n{tail}\n}}"
        );
        Parser::new(&text)
            .parse_and_validate_package()
            .unwrap()
            .get_top_fn()
            .unwrap()
            .clone()
    }

    #[test]
    fn retained_select_negation_arm_and_direct_negation_skip_costing() {
        for (operand, retained) in [("v", "v"), ("v", "n"), ("n", "n")] {
            let mut f = sharing_sample(
                operand,
                &format!("  ret out: (bits[1], bits[8]) = tuple(result, {retained}, id=7)"),
                "(bits[1], bits[8])",
            );
            let before = f.to_string();
            assert_eq!(
                rewrite_with_evaluator(&mut f, &mut |_| panic!(
                    "retained arithmetic must skip costing"
                )),
                0
            );
            assert_eq!(f.to_string(), before);
        }
    }

    #[test]
    fn dead_numeric_consumers_and_multiple_predicates_remain_eligible() {
        for (tail, ret_ty) in [
            (
                "  unused: bits[8] = add(n, v, id=7)\n  ret out: bits[1] = identity(result, id=8)",
                "bits[1]",
            ),
            (
                "  lo2: bits[5] = bit_slice(v, start=0, width=5, id=7)\n  result2: bits[1] = or_reduce(lo2, id=8)\n  ret out: (bits[1], bits[1]) = tuple(result, result2, id=9)",
                "(bits[1], bits[1])",
            ),
        ] {
            let f = sharing_sample("v", tail, ret_ty);
            let (rewritten, count) = candidate(&f).expect("all live numeric uses were bypassed");
            assert!(count > 0);
            xlsynth_pir::ir_verify::verify_function(&rewritten).unwrap();
        }
    }

    #[test]
    fn mixed_groups_with_retained_arithmetic_reject_atomically() {
        let mut f = sharing_sample(
            "v",
            "  y: bits[8] = not(x, id=7)\n  ny: bits[8] = neg(y, id=8)\n  vy: bits[8] = sel(p, cases=[y, ny], id=9)\n  lo2: bits[3] = bit_slice(vy, start=0, width=3, id=10)\n  result2: bits[1] = or_reduce(lo2, id=11)\n  ret out: (bits[1], bits[1], bits[8]) = tuple(result, result2, vy, id=12)",
            "(bits[1], bits[1], bits[8])",
        );
        let before = f.to_string();
        assert_eq!(
            rewrite_with_evaluator(&mut f, &mut |_| panic!("mixed candidate must skip costing")),
            0
        );
        assert_eq!(f.to_string(), before);
    }

    #[test]
    fn ties_errors_invalid_costs_and_tradeoffs_preserve_the_input() {
        let original = sample("single");
        for cost in [
            Ok(IrCost {
                area: 100,
                delay: 100.0,
            }),
            Ok(IrCost {
                area: 99,
                delay: 101.0,
            }),
            Ok(IrCost {
                area: 101,
                delay: 99.0,
            }),
            Ok(IrCost {
                area: 99,
                delay: f64::NAN,
            }),
            Err("unavailable cost".to_string()),
        ] {
            let mut rewritten = original.clone();
            let mut first = true;
            assert_eq!(
                rewrite_with_evaluator(&mut rewritten, &mut |_| {
                    if std::mem::take(&mut first) {
                        Ok(IrCost {
                            area: 100,
                            delay: 100.0,
                        })
                    } else {
                        cost.clone()
                    }
                }),
                0
            );
            assert_eq!(rewritten.to_string(), original.to_string());
        }
    }

    #[test]
    fn low_prefix_slice_can_use_the_last_id() {
        let mut f = sample("single");
        f.nodes.last_mut().unwrap().text_id = usize::MAX - 1;
        let (rewritten, count) = candidate(&f).unwrap();
        assert_eq!(count, 1);
        assert!(
            rewritten
                .nodes
                .iter()
                .any(|node| node.text_id == usize::MAX)
        );
    }

    #[test]
    #[should_panic(expected = "IR node ID overflow")]
    fn low_prefix_slice_panics_on_id_overflow() {
        let mut f = sample("single");
        f.nodes.last_mut().unwrap().text_id = usize::MAX;
        let _ = candidate(&f);
    }

    #[test]
    fn shared_or_dag_does_not_expand_operand_multiplicity() {
        let mut f = sample("single");
        let mut root = f.ret_node_ref.unwrap();
        for text_id in 7..71 {
            let next = NodeRef {
                index: f.nodes.len(),
            };
            f.nodes.push(ir::Node {
                text_id,
                name: None,
                ty: Type::Bits(1),
                payload: NodePayload::Nary(NaryOp::Or, vec![root, root]),
                pos: None,
            });
            root = next;
        }
        f.ret_node_ref = Some(root);
        let (rewritten, count) = candidate(&f).unwrap();
        assert!(count > 0 && count <= 65);
        xlsynth_pir::ir_verify::verify_function(&rewritten).unwrap();
        assert!(rewritten.nodes.len() <= f.nodes.len() + count);
    }

    #[test]
    fn overlapping_roots_share_one_traversal_budget() {
        for has_negation in [false, true] {
            let mut f = sample("single");
            if !has_negation {
                f.nodes[3].payload = NodePayload::Unop(Unop::Not, f.params[0]);
            }
            let mut root = f.ret_node_ref.unwrap();
            for text_id in 7..4103 {
                let next = NodeRef {
                    index: f.nodes.len(),
                };
                f.nodes.push(ir::Node {
                    text_id,
                    name: None,
                    ty: Type::Bits(1),
                    payload: NodePayload::Nary(NaryOp::Or, vec![root, root]),
                    pos: None,
                });
                root = next;
            }
            f.ret_node_ref = Some(root);
            let mut remaining = f.nodes.len() * 16;
            let result = candidate_with_budget(&f, &mut remaining);
            assert_eq!(remaining, 0, "shared budget must bound every root");
            assert_eq!(result.is_some(), has_negation);
            if let Some((rewritten, _)) = result {
                xlsynth_pir::ir_verify::verify_function(&rewritten).unwrap();
            }
        }
    }

    #[test]
    fn offset_and_gapped_masks_have_concrete_counterexamples() {
        // Eight-bit -1 has bit 1 set, while +1 does not.
        let offset_x = 1u8;
        assert_eq!((offset_x >> 1) & 7, 0);
        assert_ne!((offset_x.wrapping_neg() >> 1) & 7, 0);
        // Observing bits 0 and 2 misses +2 but sees bit 2 of -2.
        let gapped_x = 2u8;
        assert_eq!(gapped_x & 5, 0);
        assert_ne!(gapped_x.wrapping_neg() & 5, 0);
    }

    #[test]
    fn disabled_and_zero_round_pir_pipelines_skip_the_rewrite() {
        let source = format!("package test\n\ntop {}\n", sample("single"));
        for (enable, rounds) in [(false, 1), (true, 0)] {
            let result = crate::run_aug_opt_over_ir_text_with_stats(
                &source,
                Some("main"),
                crate::AugOptOptions {
                    enable,
                    rounds,
                    mode: crate::AugOptMode::PirOnly,
                    ..Default::default()
                },
                &mut crate::test_utils::TiedCosts,
            )
            .unwrap();
            assert_eq!(result.rewrite_stats.low_bit_nonzero_simplified, 0);
            assert_eq!(result.output_text, source);
        }
    }

    #[test]
    fn dead_predicates_do_not_count_as_rewrites() {
        let mut f = sample("single");
        f.ret_node_ref = Some(f.params[1]);
        assert!(candidate(&f).is_none());
    }
}
