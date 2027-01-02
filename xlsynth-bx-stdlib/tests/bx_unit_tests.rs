// SPDX-License-Identifier: Apache-2.0

//! Runs clocked BX examples against the library blocks.

use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_bx::{BlockBackend, BxTestOptions, ImportOptions, QuickCheckOptions, run_test_file};

#[test]
fn csr_demux_routes_to_memory_and_translates_at_delivery() -> Result<(), Box<dyn std::error::Error>>
{
    run_clocked_tests("csr_demux_test")
}

#[test]
fn csr_mem_interface_abort_and_reset_edges() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("csr_mem_interface_test")
}

#[test]
fn weighted_lru_reaches_its_service_bound() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_weighted_lru_test")
}

#[test]
fn ram_initializer_aborts_and_restarts() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("ram_initializer_test")
}

#[test]
fn tracker_reorder_buffer_flops_survives_overwrite() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("tracker_reorder_buffer_flops_test")
}

#[test]
fn tracker_reorder_buffer_survives_overwrite() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("tracker_reorder_buffer_ctrl_1r1w_test")
}

#[test]
fn tracker_reorder_retires_in_allocation_order() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("tracker_reorder_test")
}

#[test]
fn tracker_sequence_wraps_and_retires_in_order() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("tracker_sequence_test")
}

#[test]
fn tracker_freelist_recycles_and_stages_ids() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("tracker_freelist_test")
}

#[test]
fn tracker_linked_list_ctrl_preserves_append_order() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("tracker_linked_list_ctrl_test")
}

#[test]
fn multi_xfer_distributor_rr_routes_partial_batches() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("multi_xfer_distributor_rr_test")
}

#[test]
fn multi_xfer_reg_fwd_preserves_partial_batches() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("multi_xfer_reg_fwd_test")
}

#[test]
fn flow_lockstep_handshakes() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_lockstep_test")
}

#[test]
fn flow_fork_select_multihot_pending_handshakes() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_fork_select_multihot_pending_test")
}

#[test]
fn flow_buffer_modes_and_defaults() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_buffer_test")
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
    run_clocked_tests("typed_payload_test")
}

#[test]
fn flop_fifo_preserves_capacity_and_pop_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("fifo_flops_test")
}

#[test]
fn flop_fifo_credit_delivery_and_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("fifo_flops_push_credit_test")
}

#[test]
fn credit_sender_grant_and_reset_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("credit_sender_test")
}

#[test]
fn credit_sender_vc_drives_external_arbiters() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("credit_sender_vc_test")
}

#[test]
fn credit_receiver_delays_sender_outputs() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("credit_receiver_test")
}

#[test]
fn push_credit_fifo_checks_credit_and_reset_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("fifo_ctrl_1r1w_push_credit_test")
}

#[test]
fn shared_pop_credit_lru_contention_and_resets() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("fifo_shared_pop_ctrl_credit_test")
}

#[test]
fn shared_pop_credit_bank_contention_and_tags() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("fifo_shared_pop_ctrl_credit_ext_arbiter_test")
}

#[test]
fn delay_lines_bypass_and_reset_during_traffic() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("delay_test")
}

#[test]
fn delay_shift_reg_shifts_the_new_load() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("delay_shift_reg_test")
}

#[test]
fn delay_valid_nr_clocked_bubbles() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests_at_path(xlsynth_bx_stdlib::delay_valid_nr_block_path())
}

#[test]
fn grant_holder_clocked_tests() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_grant_hold_test")
}

#[test]
fn priority_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_pri_rr_test")
}

#[test]
fn lru_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_lru_test")
}

#[test]
fn multi_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_multi_rr_test")
}

#[test]
fn weighted_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_weighted_rr_test")
}

#[test]
fn lru_flow_mux_idle_readiness_and_stalls() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_lru_test")
}

#[test]
fn flow_serdes_partial_word_stalls_and_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_serdes_test")
}

#[test]
fn flow_demux_select_handles_independent_backpressure() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_demux_select_test")
}

#[test]
fn flow_mux_select_changes_under_backpressure() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_select_test")
}

#[test]
fn fixed_flow_mux_stalls_and_preemption() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_fixed_test")
}

#[test]
fn stable_lru_flow_mux_stalls_and_service() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_lru_stable_test")
}

#[test]
fn round_robin_flow_mux_wraparound_and_preemption() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_rr_test")
}

#[test]
fn stable_round_robin_flow_mux_stalls_and_service() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_rr_stable_test")
}

#[test]
fn fixed_burst_mux_strict_priority_and_ownership() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_burst_mux_fixed_test")
}

#[test]
fn stable_fixed_burst_mux_buffers_last_and_data() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_burst_mux_fixed_stable_test")
}

#[test]
fn stable_round_robin_burst_mux_advances_on_admission() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_burst_mux_rr_stable_test")
}

#[test]
fn stable_lru_burst_mux_orders_sparse_starts() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_burst_mux_lru_stable_test")
}

#[test]
fn lru_burst_mux_sparse_starts_and_ownership() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_burst_mux_lru_test")
}

#[test]
fn round_robin_burst_mux_preemption_and_ownership() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_burst_mux_rr_test")
}

#[test]
fn fixed_crossbar_priority_and_replacement() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_xbar_fixed_test")
}

#[test]
fn lru_crossbar_priority_and_admission() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_xbar_lru_test")
}

#[test]
fn round_robin_crossbar_contention_and_replacement() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_xbar_rr_test")
}

#[test]
fn weighted_lru_flow_mux_stalls_and_service() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_weighted_lru_test")
}

#[test]
fn weighted_flow_mux_stalled_and_accepted_words() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("flow_mux_weighted_rr_test")
}

#[test]
fn ecc_sed_decoder_captures_a_pending_codeword_on_reset() -> Result<(), Box<dyn std::error::Error>>
{
    run_clocked_tests("ecc_sed_decoder_test")
}

#[test]
fn staging_buffer_preserves_order_when_reservations_wrap() -> Result<(), Box<dyn std::error::Error>>
{
    run_clocked_tests("fifo_staging_buffer_test")
}

/// Runs all tests declared in the named BX fixture.
fn run_clocked_tests(module: &str) -> Result<(), Box<dyn std::error::Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/{module}.bx"));
    run_clocked_tests_at_path(&path)
}

/// A block can carry its own clocked examples and invariants alongside the
/// implementation.
fn run_clocked_tests_at_path(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_bx_stdlib::modules_dir()],
        ..Default::default()
    };
    let options = BxTestOptions {
        cross_check_backend: Some(BlockBackend::Vastly),
        // Keep the RTL cross-check corpus fixed and independent of the
        // default trial budget for interactive runs.
        quickcheck: QuickCheckOptions {
            trials: NonZeroUsize::new(100).unwrap(),
            seed: 0,
            cross_check_vastly: false,
        },
        ..Default::default()
    };
    run_test_file(path, &imports, options)?
        .require_all_passed()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

#[test]
fn ecc_secded_decoder_clocked_errors_and_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("ecc_secded_decoder_test")
}

#[test]
fn ecc_secded_encoder_clocked_reset() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("ecc_secded_encoder_test")
}
