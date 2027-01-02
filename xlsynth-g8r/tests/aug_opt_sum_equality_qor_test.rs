// SPDX-License-Identifier: Apache-2.0

//! Mapped quality of equality tests on sums and differences.

use xlsynth_g8r::aig::get_summary_stats::get_summary_stats;
use xlsynth_g8r::ir_cost::GateBuilderCostEvaluator;
use xlsynth_g8r::ir2gates::{Ir2GatesOptions, ir2gates_from_ir_text_with_aug_opt};
use xlsynth_pir_opt::{AugOptMode, AugOptOptions, run_aug_opt_over_ir_text_with_stats};

const SUM_EQUALS_VARIABLE: &str = r#"package sum_equality

top fn main(x: bits[32] id=1, y: bits[32] id=2, z: bits[32] id=3) -> bits[1] {
  sum: bits[32] = add(x, y, id=4)
  ret result: bits[1] = eq(sum, z, id=5)
}
"#;

const SUM_EQUALS_ALL_ONES: &str = r#"package sum_equality

top fn main(x: bits[32] id=1, y: bits[32] id=2) -> bits[1] {
  ones: bits[32] = literal(value=4294967295, id=3)
  sum: bits[32] = add(x, y, id=4)
  ret result: bits[1] = eq(sum, ones, id=5)
}
"#;

/// A FIFO of 2048 entries is full when its 12-bit pointers are 2048 apart.
const FIFO_FULL: &str = r#"package sum_equality

top fn main(write_ptr: bits[12] id=1, read_ptr: bits[12] id=2) -> bits[1] {
  depth: bits[12] = literal(value=2048, id=3)
  used: bits[12] = sub(write_ptr, read_ptr, id=4)
  ret full: bits[1] = eq(used, depth, id=5)
}
"#;

/// Live node count and depth after mapping, checking logical equivalence.
fn mapped_size(ir_text: &str, enable: bool) -> (usize, usize) {
    let output = ir2gates_from_ir_text_with_aug_opt(
        ir_text,
        Some("main"),
        AugOptOptions {
            enable,
            mode: AugOptMode::PirOnly,
            ..Default::default()
        },
        Ir2GatesOptions {
            check_equivalence: true,
            ..Ir2GatesOptions::all_opts_disabled()
        },
    )
    .expect("gate mapping succeeds");
    let stats = get_summary_stats(&output.gatify_output.gate_fn);
    (stats.live_nodes, stats.deepest_path)
}

#[test]
fn carry_free_equality_reduces_nodes_and_depth() {
    for (name, ir_text) in [
        ("variable", SUM_EQUALS_VARIABLE),
        ("all ones", SUM_EQUALS_ALL_ONES),
        ("fifo full", FIFO_FULL),
    ] {
        let (nodes_before, depth_before) = mapped_size(ir_text, false);
        let (nodes_after, depth_after) = mapped_size(ir_text, true);
        assert!(
            nodes_after < nodes_before && depth_after < depth_before,
            "{name}: nodes {nodes_before} -> {nodes_after}, depth {depth_before} -> {depth_after}"
        );
    }
}

#[test]
fn repeated_sandwich_rounds_are_stable() {
    for ir_text in [SUM_EQUALS_VARIABLE, SUM_EQUALS_ALL_ONES, FIFO_FULL] {
        let optimize = |rounds| {
            run_aug_opt_over_ir_text_with_stats(
                ir_text,
                Some("main"),
                AugOptOptions {
                    enable: true,
                    rounds,
                    ..Default::default()
                },
                &mut GateBuilderCostEvaluator::default(),
            )
            .expect("optimization succeeds")
        };
        let (once, repeated) = (optimize(1), optimize(3));
        assert_eq!(once.rewrite_stats.sum_equalities_without_carry, 1);
        assert_eq!(repeated.rewrite_stats.sum_equalities_without_carry, 1);
    }
}

/// Adding zero is free, so only the other sum is worth replacing. Operand order
/// must not decide whether the optimizer considers it.
#[test]
fn either_side_of_the_comparison_can_be_the_profitable_sum() {
    for comparison in ["eq(unchanged, sum", "eq(sum, unchanged"] {
        let ir_text = format!(
            r#"package sum_equality

top fn main(x: bits[32] id=1, y: bits[32] id=2, z: bits[32] id=3) -> bits[1] {{
  zero: bits[32] = literal(value=0, id=4)
  unchanged: bits[32] = add(x, zero, id=5)
  sum: bits[32] = add(y, z, id=6)
  ret result: bits[1] = {comparison}, id=7)
}}
"#
        );
        let (nodes_before, depth_before) = mapped_size(&ir_text, false);
        let (nodes_after, depth_after) = mapped_size(&ir_text, true);
        assert!(
            nodes_after < nodes_before && depth_after < depth_before,
            "{comparison}: nodes {nodes_before} -> {nodes_after}, depth {depth_before} -> {depth_after}"
        );
    }
}
