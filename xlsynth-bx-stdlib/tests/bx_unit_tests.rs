// SPDX-License-Identifier: Apache-2.0

//! Runs clocked BX examples against the library blocks.

use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_bx::{
    BlockBackend, BxTestOptions, ImportOptions, QuickCheckOptions, ResetBehavior, empty_package,
    run_tests_with_options,
};

#[test]
fn csr_demux_routes_to_memory_and_translates_at_delivery() -> Result<(), Box<dyn std::error::Error>>
{
    run_clocked_tests(
        "csr_demux_test",
        &["memory_leaf_and_miss", "live_base_and_abort"],
    )
}

#[test]
fn csr_mem_interface_abort_and_reset_edges() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "csr_mem_interface_test",
        &["abort_stalled_or_accepted", "late_read_and_reset"],
    )
}

#[test]
fn weighted_lru_reaches_its_service_bound() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "arb_weighted_lru_test",
        &["reaches_the_eight_loss_bound", "singleton_follows_request"],
    )
}

#[test]
fn ram_initializer_aborts_and_restarts() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("ram_initializer_test", &["abort_and_restart"])
}

#[test]
fn tracker_reorder_buffer_flops_survives_overwrite() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "tracker_reorder_buffer_flops_test",
        &["overwrite_stalled_response"],
    )
}

#[test]
fn tracker_reorder_buffer_survives_overwrite() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "tracker_reorder_buffer_ctrl_1r1w_test",
        &["overwrite_reused_ids_while_stalled"],
    )
}

#[test]
fn tracker_reorder_retires_in_allocation_order() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "tracker_reorder_test",
        &["out_of_order_completion_and_reuse"],
    )
}

#[test]
fn tracker_sequence_wraps_and_retires_in_order() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "tracker_sequence_test",
        &[
            "full_ring_from_nonzero_cursor",
            "simultaneous_return_and_allocation",
        ],
    )
}

#[test]
fn tracker_freelist_recycles_and_stages_ids() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "tracker_freelist_test",
        &[
            "default_recycle",
            "first_cycle_return",
            "registered_partial_refill",
            "direct_bypass",
        ],
    )
}

#[test]
fn tracker_linked_list_ctrl_preserves_append_order() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "tracker_linked_list_ctrl_test",
        &[
            "default_read_and_replace",
            "sparse_appends_and_delayed_reads",
        ],
    )
}

#[test]
fn multi_xfer_reg_fwd_preserves_partial_batches() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "multi_xfer_reg_fwd_test",
        &["default_full_replacement", "partial_refill"],
    )
}

#[test]
fn flow_fork_select_multihot_pending_handshakes() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_fork_select_multihot_pending_test",
        &["staggered_and_back_to_back", "reset_partial_delivery"],
    )
}

#[test]
fn flow_buffer_modes_and_defaults() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_buffer_test",
        &[
            "default_stage",
            "one_entry_bypass",
            "two_entry_modes",
            "fifo_modes",
        ],
    )
}

#[test]
fn flow_buffer_rejects_unsupported_modes() {
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_bx_stdlib::modules_dir()],
        ..Default::default()
    };
    for (depth, width, push, pop) in [
        (0, 0, false, false),
        (1, 1, true, true),
        (3, 1, false, false),
        (3, 1, false, true),
    ] {
        let source = format!(
            r#"use flow_buffer_block::br_flow_buffer;
block check_mode(clk, data: bits[{width}]) -> bool {{
    let ports = br_flow_buffer<{depth}, {width}, {push}, {pop}>(true, data, true);
    ports.push_ready
}}"#
        );
        let Err(error) = xlsynth_bx::check_source_with_options(&source, &imports) else {
            panic!("accepted unsupported br_flow_buffer<{depth}, {width}, {push}, {pop}>");
        };
        assert!(error.contains("const_assert!"), "{error}");
    }
}

#[test]
fn native_payloads_need_no_zero_or_bit_conversions() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "typed_payload_test",
        &[
            "bypass_and_hold",
            "skid_and_registered_head",
            "no_bypass",
            "reset_keeps_enabled_writes",
        ],
    )
}

#[test]
fn flop_fifo_preserves_capacity_and_pop_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "fifo_flops_test",
        &[
            "unregistered_reset_write",
            "registered_bypass_one_row",
            "registered_buffered_latency",
        ],
    )
}

#[test]
fn flop_fifo_credit_delivery_and_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "fifo_flops_push_credit_test",
        &["default_bypass_returns_credit", "one_row_and_sender_reset"],
    )
}

#[test]
fn credit_sender_grant_and_reset_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "credit_sender_test",
        &[
            "ready_without_request",
            "registered_grants_and_reset",
            "return_must_fit_before_acceptance",
        ],
    )
}

#[test]
fn credit_receiver_delays_sender_outputs() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "credit_receiver_test",
        &[
            "registered_credit_survives_new_stall_or_sender_reset",
            "bypass_needs_an_earlier_issue",
        ],
    )
}

#[test]
fn push_credit_fifo_checks_credit_and_reset_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "fifo_ctrl_1r1w_push_credit_test",
        &[
            "full_pop_returns_credit_for_a_later_push",
            "sender_reset_restarts_queue_and_credit_pool",
        ],
    )
}

#[test]
fn delay_lines_bypass_and_reset_during_traffic() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("delay_test", &["default_bypass", "reset_during_traffic"])
}

#[test]
fn delay_shift_reg_shifts_the_new_load() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("delay_shift_reg_test", &["shift_from_reload"])
}

#[test]
fn delay_valid_nr_clocked_bubbles() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests_at_path(
        xlsynth_bx_stdlib::delay_valid_nr_block_path(),
        &[
            "bubbles_hold_only_gated_payloads",
            "zero_stage_bypass",
            "gated_first_stage",
            "ungated_first_stage",
        ],
    )
}

#[test]
fn grant_holder_clocked_tests() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "arb_grant_hold_test",
        &[
            "releases_after_last_beat",
            "disabled_update_preserves_hold_and_reset_clears_it",
        ],
    )
}

#[test]
fn priority_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "arb_pri_rr_test",
        &[
            "shared_cursor_hold_and_reset",
            "unused_encoding_matches_bedrock",
        ],
    )
}

#[test]
fn lru_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "arb_lru_test",
        &["single_requester", "sparse_requests_hold_and_reset"],
    )
}

#[test]
fn multi_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_multi_rr_test", &["wrap_hold_and_reset"])
}

#[test]
fn weighted_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_weighted_rr_test", &["idle_lane_refill_hold_and_reset"])
}

#[test]
fn lru_flow_mux_idle_readiness_and_stalls() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_lru_test",
        &[
            "singleton_passes_ready_while_idle",
            "idle_readiness_and_stalled_preemption",
        ],
    )
}

#[test]
fn flow_serdes_partial_word_stalls_and_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_serdes_test", &["partial_word_stall_and_reset"])
}

#[test]
fn fixed_flow_mux_stalls_and_preemption() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_fixed_test",
        &[
            "fixed_priority_and_stalled_head",
            "singleton_passthrough_and_capture",
        ],
    )
}

#[test]
fn stable_lru_flow_mux_stalls_and_service() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_lru_stable_test",
        &[
            "singleton_registered_output",
            "stalled_head_and_three_lane_fairness",
        ],
    )
}

#[test]
fn round_robin_flow_mux_wraparound_and_preemption() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_rr_test",
        &[
            "singleton_passes_ready_while_idle",
            "wrapped_readiness_and_stalled_preemption",
        ],
    )
}

#[test]
fn stable_round_robin_flow_mux_stalls_and_service() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_rr_stable_test",
        &[
            "singleton_stall_and_drain",
            "round_robin_admission_and_stalled_head",
        ],
    )
}

#[test]
fn fixed_burst_mux_strict_priority_and_ownership() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_burst_mux_fixed_test",
        &[
            "singleton_reset_during_gap",
            "fixed_priority_and_burst_ownership",
        ],
    )
}

#[test]
fn stable_fixed_burst_mux_buffers_last_and_data() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_burst_mux_fixed_stable_test",
        &[
            "singleton_stall_and_drain",
            "fixed_priority_and_buffered_burst",
        ],
    )
}

#[test]
fn stable_round_robin_burst_mux_advances_on_admission() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_burst_mux_rr_stable_test",
        &[
            "singleton_back_to_back_beats",
            "round_robin_burst_admission_and_wrap",
        ],
    )
}

#[test]
fn stable_lru_burst_mux_orders_sparse_starts() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_burst_mux_lru_stable_test",
        &["singleton_gap_and_drain", "sparse_lru_burst_admission"],
    )
}

#[test]
fn lru_burst_mux_sparse_starts_and_ownership() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_burst_mux_lru_test",
        &["singleton_reset_during_gap", "sparse_starts_and_held_tail"],
    )
}

#[test]
fn round_robin_burst_mux_preemption_and_ownership() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_burst_mux_rr_test",
        &[
            "singleton_passthrough",
            "stalled_preemption_and_burst_ownership",
        ],
    )
}

#[test]
fn fixed_crossbar_priority_and_replacement() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_xbar_fixed_test",
        &[
            "repeated_winner_and_idle_ready",
            "crosspoint_preemption_and_replacement",
        ],
    )
}

#[test]
fn lru_crossbar_priority_and_admission() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_xbar_lru_test",
        &[
            "sparse_service_and_stalled_preemption",
            "crosspoint_replacement_and_mux_admission",
        ],
    )
}

#[test]
fn round_robin_crossbar_contention_and_replacement() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_xbar_rr_test",
        &[
            "independent_priority_and_stalled_preemption",
            "crosspoint_replacement_and_reset",
        ],
    )
}

#[test]
fn weighted_lru_flow_mux_stalls_and_service() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_weighted_lru_test",
        &[
            "singleton_always_routes_data",
            "stalled_preemption_and_eight_competing_pops",
        ],
    )
}

#[test]
fn weighted_flow_mux_stalled_and_accepted_words() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "flow_mux_weighted_rr_test",
        &["stalled_offer_is_preempted_and_each_accepted_word_is_routed"],
    )
}

#[test]
fn ecc_sed_decoder_captures_a_pending_codeword_on_reset() -> Result<(), Box<dyn std::error::Error>>
{
    run_clocked_tests(
        "ecc_sed_decoder_test",
        &["reset_flushes_valid_while_the_pending_word_advances"],
    )
}

#[test]
fn staging_buffer_preserves_order_when_reservations_wrap() -> Result<(), Box<dyn std::error::Error>>
{
    run_clocked_tests(
        "fifo_staging_buffer_test",
        &["read_before_two_bypasses", "two_reads_before_bypass"],
    )
}

/// Runs a clocked BX fixture and checks that every expected test executed.
fn run_clocked_tests(module: &str, expected: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/{module}.bx"));
    run_clocked_tests_at_path(&path, expected)
}

/// A block can carry its own clocked examples and invariants alongside the
/// implementation.
fn run_clocked_tests_at_path(
    path: &Path,
    expected: &[&str],
) -> Result<(), Box<dyn std::error::Error>> {
    let module = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .ok_or("missing BX module name")?;
    let source = std::fs::read_to_string(path)?;
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_bx_stdlib::modules_dir()],
        ..Default::default()
    }
    .with_source_parent(path);
    let report = run_tests_with_options(
        &source,
        path,
        empty_package(module),
        ResetBehavior::default(),
        &imports,
        true,
        BxTestOptions {
            cross_check_backend: Some(BlockBackend::Vastly),
            // Keep the RTL cross-check corpus fixed and independent of the
            // default trial budget for interactive runs.
            quickcheck: QuickCheckOptions {
                trials: NonZeroUsize::new(100).unwrap(),
                seed: 0,
                cross_check_vastly: false,
            },
            ..Default::default()
        },
    )?;
    let names: Vec<_> = report.tests.iter().map(|test| test.name.as_str()).collect();
    assert_eq!(names, expected);
    for test in report.tests {
        assert_eq!(test.failure, None, "{}", test.name);
    }
    Ok(())
}

#[test]
fn ecc_secded_decoder_clocked_errors_and_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "ecc_secded_decoder_test",
        &["back_to_back_errors_and_reset_capture"],
    )
}

#[test]
fn ecc_secded_encoder_clocked_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "ecc_secded_encoder_test",
        &["reset_captures_pending_codeword_and_clears_valid"],
    )
}
