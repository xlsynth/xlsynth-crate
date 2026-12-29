// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use ir_snippet_qor::{Expectations, Limits, MappingProfile};
use xlsynth_g8r::aig::gate::GateFn;
use xlsynth_g8r::aig::get_summary_stats::get_aig_stats;
use xlsynth_g8r::aig::graph_logical_effort::{
    GraphLogicalEffortOptions, analyze_graph_logical_effort,
};
#[cfg(feature = "has-bitwuzla")]
use xlsynth_g8r::check_equivalence::check_equivalence;
#[cfg(not(feature = "has-bitwuzla"))]
use xlsynth_g8r::check_equivalence::check_equivalence_via_toolchain;
use xlsynth_g8r::check_equivalence::validate_same_fn_via_toolchain;
use xlsynth_g8r::ir_cost::GateBuilderCostEvaluator;
use xlsynth_g8r::process_ir_path::process_ir_text_with_gatefn;
use xlsynth_pir::ir;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::node_hashing::functions_structurally_equivalent;
use xlsynth_pir_opt::{AugOptMode, AugOptOptions, run_aug_opt_over_ir_text_with_stats};

pub mod ir_snippet_qor;

/// Records reachable gate cost after the same internal cleanup on both sides.
#[derive(Debug)]
struct MeasuredCost {
    and_nodes: usize,
    graph_le: f64,
    depth: usize,
}

/// Retains one serialization's results for comparison with its ordering
/// variant.
struct RecoveryResult<'a> {
    original: &'a ir::Fn,
    optimized: ir::Fn,
    disabled: MeasuredCost,
    enabled: MeasuredCost,
}

/// Maps and proves one optimizer output against its untouched fixture.
fn measure_cost(
    text: &str,
    original: &ir::Fn,
    mode: &MappingProfile,
) -> Result<MeasuredCost, String> {
    let (gate_fn, cost) = map_and_measure_cost(text, &original.name, mode)?;
    validate_same_fn_via_toolchain(original, &gate_fn)?;
    Ok(cost)
}

/// Measures mapped costs separately from the chosen equivalence proof boundary.
fn map_and_measure_cost(
    text: &str,
    top: &str,
    mode: &MappingProfile,
) -> Result<(GateFn, MeasuredCost), String> {
    let mut options =
        mode.canonical_options
            .to_process_ir_path_options(Some(top), true, false, false, None);
    options.cut_db_rewrite_max_iterations = mode.cut_db_rewrite_max_iterations;
    options.cut_db_rewrite_max_cuts_per_node = mode.cut_db_rewrite_max_cuts_per_node;
    let (gate_fn, _) = process_ir_text_with_gatefn(text, &options)?;
    let stats = get_aig_stats(&gate_fn);
    let graph_le_options = GraphLogicalEffortOptions {
        beta1: mode.canonical_options.graph_logical_effort_beta1,
        beta2: mode.canonical_options.graph_logical_effort_beta2,
    };
    let cost = MeasuredCost {
        and_nodes: stats.and_nodes,
        graph_le: analyze_graph_logical_effort(&gate_fn, &graph_le_options).delay,
        depth: stats.max_depth,
    };
    Ok((gate_fn, cost))
}

/// Checks absolute bounds so known area/delay tradeoffs remain reviewable.
fn assert_within_limits(cost: &MeasuredCost, limits: &Limits, tolerance: f64, context: &str) {
    assert!(
        cost.and_nodes <= limits.and_nodes_max
            && cost.graph_le <= limits.graph_le_max + tolerance
            && cost.depth <= limits.depth_max,
        "{context}: exceeded recorded QoR limits: {cost:?}",
    );
}

/// The default area search improves on the top-down-only mixed-shift mapping.
#[test]
fn effective_cuts_reduce_area_on_mixed_arithmetic_variable_shift() {
    let mut corpus = ir_snippet_qor::load().unwrap();
    // This scalar shift has no array accesses to disambiguate.
    corpus
        .profile
        .canonical_options
        .enable_formal_array_alias_analysis = false;
    let case = corpus
        .cases
        .iter()
        .find(|case| case.name == "mixed_arithmetic_variable_shift")
        .unwrap();
    assert!(
        corpus
            .profile
            .canonical_options
            .cut_db_enable_large_cone_bottom_up_rewrite
    );
    let bottom_up = measure_cost(&case.text, &case.original, &corpus.profile).unwrap();
    corpus
        .profile
        .canonical_options
        .cut_db_enable_large_cone_bottom_up_rewrite = false;
    let top_down = measure_cost(&case.text, &case.original, &corpus.profile).unwrap();
    assert!(
        bottom_up.and_nodes < top_down.and_nodes,
        "{top_down:?} -> {bottom_up:?}"
    );
    assert!(
        bottom_up.depth <= top_down.depth,
        "{top_down:?} -> {bottom_up:?}"
    );
}

/// Checks generic snippets across fixed and optimized mapping pipelines.
#[test]
fn pipeline_corpus_respects_equivalence_and_qor_limits() {
    let corpus = ir_snippet_qor::load().unwrap();
    assert!(
        corpus
            .cases
            .iter()
            .any(|case| matches!(case.expectations, Expectations::Pipeline { .. }))
    );
    for case in &corpus.cases {
        let Expectations::Pipeline {
            fixed_limits,
            pir_only_limits,
            sandwich_limits,
        } = &case.expectations
        else {
            // Rewrite-specific cases are exercised by their own comparisons.
            continue;
        };
        let pir_only = run_aug_opt_over_ir_text_with_stats(
            &case.text,
            Some(&case.original.name),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut GateBuilderCostEvaluator::default(),
        )
        .unwrap_or_else(|error| panic!("{} (PIR-only): {error}", case.name));
        let sandwich = run_aug_opt_over_ir_text_with_stats(
            &case.text,
            Some(&case.original.name),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::Sandwich,
                ..Default::default()
            },
            &mut GateBuilderCostEvaluator::default(),
        )
        .unwrap_or_else(|error| panic!("{} (sandwich): {error}", case.name));
        for (label, text, limits) in [
            ("fixed", case.text.as_str(), fixed_limits),
            ("PIR-only", pir_only.output_text.as_str(), pir_only_limits),
            ("sandwich", sandwich.output_text.as_str(), sandwich_limits),
        ] {
            let context = format!("{} ({label})", case.name);
            let cost = measure_cost(text, &case.original, &corpus.profile)
                .unwrap_or_else(|error| panic!("{context}: {error}"));
            eprintln!("{context}: {cost:?}");
            assert_within_limits(&cost, limits, corpus.profile.graph_le_tolerance, &context);
        }
    }
}

/// Checks fixed IR and aug-opt under one pinned mapping profile.
#[test]
fn shift_corpus_respects_equivalence_and_qor_limits() {
    let corpus = ir_snippet_qor::load().unwrap();
    assert!(
        corpus
            .cases
            .iter()
            .any(|case| matches!(case.expectations, Expectations::Shift { .. }))
    );
    let mode = &corpus.profile;
    let tolerance = mode.graph_le_tolerance;
    assert!(!mode.canonical_options.fraig);

    for case in corpus.cases {
        let Expectations::Shift {
            require_improvement,
            limits,
        } = case.expectations
        else {
            // Other rewrite families have their own flag comparisons below.
            continue;
        };
        let rewritten = run_aug_opt_over_ir_text_with_stats(
            &case.text,
            Some(&case.original.name),
            AugOptOptions {
                enable: true,
                rounds: 1,
                mode: AugOptMode::PirOnly,
                ..Default::default()
            },
            &mut GateBuilderCostEvaluator::default(),
        )
        .expect("aug-opt succeeds on corpus fixture");
        if require_improvement {
            assert!(rewritten.rewrite_stats.constant_shift_choices > 0);
        }
        let [fixed, augmented] = [
            ("fixed IR", case.text.as_str()),
            ("aug-opt", rewritten.output_text.as_str()),
        ]
        .map(|(pipeline, input)| {
            measure_cost(input, &case.original, mode)
                .unwrap_or_else(|error| panic!("{} ({pipeline}): {error}", case.name))
        });

        eprintln!("{}: fixed={fixed:?}, aug-opt={augmented:?}", case.name);
        assert_within_limits(&augmented, &limits, tolerance, &case.name);
        assert!(
            augmented.and_nodes <= fixed.and_nodes
                && augmented.graph_le <= fixed.graph_le + tolerance,
            "{}: aug-opt regressed: fixed={fixed:?}, augmented={augmented:?}",
            case.name,
        );
        if require_improvement {
            assert!(
                augmented.and_nodes < fixed.and_nodes
                    || augmented.graph_le < fixed.graph_le - tolerance,
                "{}: expected aug-opt to improve: fixed={fixed:?}, augmented={augmented:?}",
                case.name,
            );
        }
    }
}

/// Checks both add-recovery flag settings without imposing a Pareto policy.
#[test]
fn split_adder_corpus_respects_equivalence_limits_and_ordering() {
    let corpus = ir_snippet_qor::load().unwrap();
    assert!(
        corpus
            .cases
            .iter()
            .any(|case| matches!(case.expectations, Expectations::SplitAdder { .. }))
    );
    assert!(!corpus.profile.canonical_options.fraig);
    let tolerance = corpus.profile.graph_le_tolerance;

    for mode in [AugOptMode::PirOnly, AugOptMode::Sandwich] {
        let mut results = BTreeMap::new();
        for case in &corpus.cases {
            let Expectations::SplitAdder {
                disabled_limits,
                enabled_limits,
                ..
            } = &case.expectations
            else {
                // Other rewrite families are exercised by their own
                // comparisons.
                continue;
            };
            let context = format!("{} ({mode:?})", case.name);
            let [disabled, enabled] = [false, true].map(|recover_split_adders| {
                run_aug_opt_over_ir_text_with_stats(
                    &case.text,
                    Some(&case.original.name),
                    AugOptOptions {
                        enable: true,
                        rounds: 1,
                        mode,
                        recover_split_adders,
                        fuse_priority_results: false,
                    },
                    &mut GateBuilderCostEvaluator::default(),
                )
                .unwrap_or_else(|e| panic!("{context}: recovery={recover_split_adders}: {e}"))
            });
            assert_eq!(
                disabled.rewrite_stats.split_adders_recovered, 0,
                "{context}"
            );
            assert_eq!(enabled.rewrite_stats.split_adders_recovered, 1, "{context}");
            let optimized = Parser::new(&enabled.output_text)
                .parse_and_validate_package()
                .unwrap()
                .get_fn(&case.original.name)
                .unwrap()
                .clone();
            let disabled = measure_cost(&disabled.output_text, &case.original, &corpus.profile)
                .unwrap_or_else(|e| panic!("{context}: recovery disabled: {e}"));
            let enabled = measure_cost(&enabled.output_text, &case.original, &corpus.profile)
                .unwrap_or_else(|e| panic!("{context}: recovery enabled: {e}"));
            eprintln!(
                "{} {mode:?}: disabled={disabled:?}, enabled={enabled:?}",
                case.name
            );
            assert_within_limits(
                &disabled,
                disabled_limits,
                tolerance,
                &format!("{context}, disabled"),
            );
            assert_within_limits(
                &enabled,
                enabled_limits,
                tolerance,
                &format!("{context}, enabled"),
            );
            results.insert(
                case.name.as_str(),
                RecoveryResult {
                    original: &case.original,
                    optimized,
                    disabled,
                    enabled,
                },
            );
        }

        for case in &corpus.cases {
            let Expectations::SplitAdder {
                same_as: Some(same_as),
                ..
            } = &case.expectations
            else {
                // Only designated ordering variants need a peer comparison.
                continue;
            };
            let actual = &results[case.name.as_str()];
            let expected = &results[same_as.as_str()];
            assert!(functions_structurally_equivalent(
                actual.original,
                expected.original
            ));
            assert!(functions_structurally_equivalent(
                &actual.optimized,
                &expected.optimized
            ));
            for (actual, expected) in [
                (&actual.disabled, &expected.disabled),
                (&actual.enabled, &expected.enabled),
            ] {
                assert_eq!(actual.and_nodes, expected.and_nodes);
                assert_eq!(actual.depth, expected.depth);
                assert!((actual.graph_le - expected.graph_le).abs() <= tolerance);
            }
        }
    }
}

// Let libtest schedule the expensive fixtures alongside the rest of this
// binary. Round-robin assignment spreads adjacent wide cases across workers
// and automatically includes new fixtures without a name allowlist.
mod priority_result_corpus_respects_equivalence_and_qor_limits {
    use super::*;

    fn check_shard(index: usize) {
        let mut corpus = ir_snippet_qor::load().unwrap();
        corpus.cases = corpus
            .cases
            .into_iter()
            .filter(|case| matches!(case.expectations, Expectations::PriorityResult { .. }))
            .skip(index)
            .step_by(4)
            .collect();
        check_priority_result_corpus(corpus);
    }

    #[test]
    fn shard_0() {
        check_shard(0);
    }
    #[test]
    fn shard_1() {
        check_shard(1);
    }
    #[test]
    fn shard_2() {
        check_shard(2);
    }
    #[test]
    fn shard_3() {
        check_shard(3);
    }
}

/// Reuses the generic corpus harness with a strict raw mapping profile.
#[test]
fn priority_predicate_corpus_respects_equivalence_and_raw_qor_limits() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/priority_predicates");
    let corpus = ir_snippet_qor::load_from_dir(&root).unwrap();
    assert!(!corpus.profile.canonical_options.fraig);
    assert!(!corpus.profile.canonical_options.reassociation);
    assert!(!corpus.profile.canonical_options.cut_db_rewrite);
    check_priority_result_corpus(corpus);
}

/// Checks the selected fixtures without changing their pinned mapping profile.
fn check_priority_result_corpus(corpus: ir_snippet_qor::Corpus) {
    assert!(
        corpus
            .cases
            .iter()
            .any(|case| matches!(case.expectations, Expectations::PriorityResult { .. }))
    );
    for case in &corpus.cases {
        let Expectations::PriorityResult {
            expected_fusions,
            disabled_limits,
            enabled_limits,
        } = &case.expectations
        else {
            // Other rewrite families retain their own comparisons above.
            continue;
        };
        // Different modes and negative cases can emit byte-identical IR.
        // Keep proofs local to this fixture and mapping profile, and still
        // check every configuration's rewrite statistics and cost limits.
        let mut verified = BTreeMap::new();
        for (mode, rounds) in [
            (AugOptMode::PirOnly, 1),
            (AugOptMode::Sandwich, 1),
            (AugOptMode::Sandwich, 3),
        ] {
            let context = format!("{} ({mode:?}, rounds={rounds})", case.name);
            let [disabled, enabled] = [false, true].map(|fuse_priority_results| {
                run_aug_opt_over_ir_text_with_stats(
                    &case.text,
                    Some(&case.original.name),
                    AugOptOptions {
                        enable: true,
                        mode,
                        rounds,
                        fuse_priority_results,
                        ..Default::default()
                    },
                    &mut GateBuilderCostEvaluator::default(),
                )
                .unwrap_or_else(|error| panic!("{context}: {error}"))
            });
            assert_eq!(
                disabled.rewrite_stats.priority_results_fused, 0,
                "{context}"
            );
            assert_eq!(
                enabled.rewrite_stats.priority_results_fused, *expected_fusions,
                "{context}"
            );
            assert_eq!(
                disabled.output_text != enabled.output_text,
                *expected_fusions != 0,
                "{context}"
            );
            for (label, result, limits) in [
                ("disabled", disabled, disabled_limits),
                ("enabled", enabled, enabled_limits),
            ] {
                let cost = verified
                    .entry(result.output_text)
                    .or_insert_with_key(|text| {
                        #[cfg(feature = "has-bitwuzla")]
                        check_equivalence(&case.text, text)
                            .unwrap_or_else(|error| panic!("{context}, {label}: {error}"));
                        measure_cost(text, &case.original, &corpus.profile)
                            .unwrap_or_else(|error| panic!("{context}, {label}: {error}"))
                    });
                eprintln!("{context}, {label}: {cost:?}");
                assert_within_limits(
                    cost,
                    limits,
                    corpus.profile.graph_le_tolerance,
                    &format!("{context}, {label}"),
                );
            }
        }
    }
}

/// Keeps corpus exposure and shared-consumer rejection under normal g8r costs.
#[test]
fn low_bit_nonzero_corpus_respects_equivalence_and_native_qor_limits() {
    check_predicate_corpus("low_bit_nonzero", |stats| stats.low_bit_nonzero_simplified);
}

/// Checks structural implication and its retained-consumer rejection control.
#[test]
fn predicate_implication_corpus_respects_equivalence_and_native_qor_limits() {
    check_predicate_corpus("predicate_implication", |stats| {
        stats.predicate_implication_simplified
    });
}

/// Distinguishes the real FMA opportunity from a toy already folded by XLS.
#[test]
fn predicate_implication_improves_beyond_normal_xls_optimization() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/predicate_implication");
    let corpus = ir_snippet_qor::load_from_dir(&root).unwrap();
    for name in ["wide_sign_predicate", "already_optimized"] {
        let case = corpus.cases.iter().find(|case| case.name == name).unwrap();
        let package = xlsynth::IrPackage::parse_ir(&case.text, None).unwrap();
        let first = xlsynth::optimize_ir(&package, &case.original.name).unwrap();
        let second = xlsynth::optimize_ir(&first, &case.original.name).unwrap();
        assert_eq!(first.to_string(), second.to_string(), "{name}");
        let normalized = first.to_string();
        let result = run_aug_opt_over_ir_text_with_stats(
            &normalized,
            Some(&case.original.name),
            AugOptOptions {
                enable: true,
                ..Default::default()
            },
            &mut GateBuilderCostEvaluator::default(),
        )
        .unwrap();
        let (_, before) =
            map_and_measure_cost(&normalized, &case.original.name, &corpus.profile).unwrap();
        let (_, after) =
            map_and_measure_cost(&result.output_text, &case.original.name, &corpus.profile)
                .unwrap();
        if name == "wide_sign_predicate" {
            assert_eq!(result.rewrite_stats.predicate_implication_simplified, 1);
            assert!(
                after.and_nodes < before.and_nodes && after.graph_le < before.graph_le,
                "normal XLS {before:?}; augmented {after:?}"
            );
        } else {
            assert_eq!(result.rewrite_stats.predicate_implication_simplified, 0);
            assert_eq!(before.and_nodes, 0);
            assert_eq!(after.and_nodes, 0);
        }
    }
}

/// Reuses the generic predicate fixture schema for each rewrite's own counter.
fn check_predicate_corpus(
    directory: &str,
    count: impl Fn(&xlsynth_pir_opt::AugOptRewriteStats) -> usize,
) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(directory);
    let corpus = ir_snippet_qor::load_from_dir(&root).unwrap();
    assert!(!corpus.profile.canonical_options.fraig);
    assert!(corpus.profile.canonical_options.reassociation);
    assert!(corpus.profile.canonical_options.cut_db_rewrite);
    for (mode, rounds) in [
        (AugOptMode::PirOnly, 1),
        (AugOptMode::Sandwich, 1),
        (AugOptMode::Sandwich, 3),
    ] {
        for case in &corpus.cases {
            let Expectations::PredicateSimplification {
                expected_simplifications,
                pir_limits,
                sandwich_limits,
            } = &case.expectations
            else {
                panic!("unexpected predicate fixture family");
            };
            let context = format!("{} ({mode:?}, rounds={rounds})", case.name);
            let result = run_aug_opt_over_ir_text_with_stats(
                &case.text,
                Some(&case.original.name),
                AugOptOptions {
                    enable: true,
                    mode,
                    rounds,
                    ..Default::default()
                },
                &mut GateBuilderCostEvaluator::default(),
            )
            .unwrap_or_else(|error| panic!("{context}: {error}"));
            assert_eq!(
                count(&result.rewrite_stats),
                *expected_simplifications,
                "{context}",
            );
            #[cfg(feature = "has-bitwuzla")]
            check_equivalence(&case.text, &result.output_text)
                .unwrap_or_else(|error| panic!("{context}: {error}"));
            #[cfg(not(feature = "has-bitwuzla"))]
            check_equivalence_via_toolchain(&case.text, &result.output_text)
                .unwrap_or_else(|error| panic!("{context}: {error}"));
            let (_, cost) =
                map_and_measure_cost(&result.output_text, &case.original.name, &corpus.profile)
                    .unwrap_or_else(|error| panic!("{context}: {error}"));
            eprintln!("{context}: {cost:?}");
            let limits = if mode == AugOptMode::PirOnly {
                pir_limits
            } else {
                sandwich_limits
            };
            assert_within_limits(&cost, limits, corpus.profile.graph_le_tolerance, &context);
        }
    }
}

/// Keeps sentinel lowering gains visible before any global gate rewriting.
#[test]
fn priority_count_corpus_respects_raw_gate_limits() {
    let mut corpus = ir_snippet_qor::load().unwrap();
    let mode = &mut corpus.profile;
    mode.canonical_options.fraig = false;
    mode.canonical_options.cut_db_rewrite = false;
    mode.canonical_options.reassociation = false;
    mode.canonical_options.enable_formal_array_alias_analysis = false;

    // Existing std::next_pow2 fixtures and a published fuzzer priority index,
    // including separately returned counts and distinct index consumers.
    // Sentinel mux baselines: (376, 282.87), (90, 105.42), (658, 466.81),
    // and (895, 120.46).
    for (name, and_nodes_max, graph_le_max, depth_max) in [
        ("priority_historical", 371, 279.21, 50),
        ("priority_u8", 87, 101.71, 20),
        ("priority_shared_count63", 652, 463.59, 78),
        ("priority_shared_index", 889, 115.65, 23),
    ] {
        let case = corpus.cases.iter().find(|case| case.name == name).unwrap();
        let cost = measure_cost(&case.text, &case.original, mode).unwrap();
        assert_within_limits(
            &cost,
            &Limits {
                and_nodes_max,
                graph_le_max,
                depth_max,
            },
            mode.graph_le_tolerance,
            name,
        );
    }
}
