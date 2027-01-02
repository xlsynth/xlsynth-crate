// SPDX-License-Identifier: Apache-2.0

//! Proves DSLX properties and transition contracts with Bitwuzla.

use std::path::Path;

#[test]
fn demux_addr_decode_matches_intervals_and_rebases_addresses() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/demux_addr_decode_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn csr_demux_routes_requests_and_merges_replies() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/csr_demux_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn csr_mem_interface_decodes_accesses_and_times_responses() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/csr_mem_interface_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn counter_decr_modes_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::counter_decr_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn counter_incr_modes_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/counter_incr_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn counter_update_modes_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/counter_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ecc_secded_encoder_preserves_message_and_has_zero_syndrome() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ecc_secded_encoder_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ecc_secded_decoder_corrects_single_and_detects_double_errors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ecc_secded_decoder_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ecc_sed_encoder_preserves_data_and_has_even_parity() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ecc_sed_encoder_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ram_addr_decoder_routes_each_tile() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ram_addr_decoder_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ram_data_rd_pipe_joins_tile_words() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ram_data_rd_pipe_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ram_flops_reads_and_writes_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ram_flops_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ram_initializer_fills_an_arbitrary_array() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ram_initializer_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn ram_flops_tile_masked_writes_and_reads_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ram_flops_tile_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn fifo_flops_queue_transitions_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fifo_flops_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn fifo_flops_push_credit_transitions_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("fifo_flops_push_credit_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn fifo_staging_buffer_transitions_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fifo_staging_buffer_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn fifo_ctrl_1r1w_transitions_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fifo_ctrl_1r1w_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn fifo_ctrl_1r1w_push_credit_transitions_prove() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fifo_ctrl_1r1w_push_credit_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn shared_pop_credit_routes_and_debits_accepted_heads() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("fifo_shared_pop_ctrl_credit_ext_arbiter_contract.x"),
        &[xlsynth_bx_stdlib::modules_dir(), &tests],
    );
}

#[test]
fn arb_fixed_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::arb_fixed_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn arb_grant_hold_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::arb_grant_hold_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn arb_rr_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::arb_rr_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn arb_pri_rr_orders_requests_and_advances_highest_priority_contenders() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("arb_pri_rr_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn arb_lru_preserves_total_order_and_advances_waiting_requesters() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("arb_lru_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn arb_weighted_lru_preserves_order_and_serves_weighted_shares() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("arb_weighted_lru_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn arb_multi_rr_grants_match_circular_order() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/arb_multi_rr_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn arb_weighted_rr_grants_and_balances_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/arb_weighted_rr_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn flow_fork_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_fork_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_fork_lockstep_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_fork_lockstep_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_fork_select_multihot_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_fork_select_multihot_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_fork_select_multihot_pending_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_fork_select_multihot_pending_ctrl_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_valve_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_valve_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn lru_flow_mux_readiness_preemption_and_progress_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_mux_lru_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_serdes_slice_transitions_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/flow_serdes_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn flow_demux_select_unstable_broadcasts_data_and_routes_valid() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_demux_select_unstable_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_demux_select_matches_one_fifo_per_lane() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/flow_demux_select_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn flow_mux_select_unstable_decodes_each_lane() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_mux_select_unstable_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_mux_select_matches_a_one_entry_fifo() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/flow_mux_select_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn fixed_flow_mux_priority_and_buffering_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_mux_fixed_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn stable_lru_flow_mux_queue_and_service_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_mux_lru_stable_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn round_robin_flow_mux_readiness_preemption_and_progress_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_mux_rr_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn stable_round_robin_flow_mux_queue_and_service_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_mux_rr_stable_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn burst_mux_handshakes_ownership_and_fixed_priority_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_burst_mux_fixed_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn stable_burst_mux_priority_ownership_and_queue_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_burst_mux_stable_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn burst_mux_handshakes_ownership_and_round_robin_order_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_burst_mux_rr_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn burst_mux_handshakes_ownership_and_lru_order_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_burst_mux_lru_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn crossbars_conserve_words_and_follow_each_service_policy() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_xbar_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn weighted_lru_flow_mux_preserves_handshakes_and_weighted_service() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("flow_mux_weighted_lru_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn weighted_flow_mux_handshake_and_arbitration_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/flow_mux_weighted_rr_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn flow_join_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_join_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_join_lockstep_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_join_lockstep_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_join_select_multihot_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_join_select_multihot_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn tracker_reorder_preserves_ownership_and_cursor_range() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tracker_reorder_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn tracker_reorder_buffer_ctrl_1r1w_preserves_order_and_read_credits() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("tracker_reorder_buffer_ctrl_1r1w_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn tracker_reorder_buffer_flops_refines_queue_from_arbitrary_payloads() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("tracker_reorder_buffer_flops_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn tracker_sequence_allocates_distinct_free_ids_in_order() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/tracker_sequence_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn tracker_linked_list_ctrl_queue_transitions_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("tracker_linked_list_ctrl_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn tracker_freelist_selection_and_bitmap_updates_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("tracker_freelist_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn multi_xfer_distributor_rr_matches_circular_delivery() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("multi_xfer_distributor_rr_contract.x"),
        &[&tests, xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn multi_xfer_reg_fwd_queue_transitions_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/multi_xfer_reg_fwd_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn flow_reg_fwd_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_reg_fwd_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_reg_rev_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_reg_rev_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_reg_none_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_reg_none_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn flow_reg_both_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::flow_reg_both_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn demux_bin_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::demux_bin_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn mux_bin_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::mux_bin_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn mux_bin_array_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::mux_bin_array_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn mux_onehot_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::mux_onehot_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn demux_onehot_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::demux_onehot_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn bin2onehot_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::bin2onehot_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn onehot2bin_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::onehot2bin_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn countones_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::countones_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn priority_encoder_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::priority_encoder_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn shift_left_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::shift_left_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn shift_right_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::shift_right_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn shift_rotate_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::shift_rotate_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn clz_variant_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::clz_variants_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn add_variant_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::add_variants_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn mul_variant_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::mul_variants_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn add_seq_variant_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::add_seq_variants_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn mul_seq_variant_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::mul_seq_variants_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn ecc_sed_decoder_reports_odd_errors_and_forwards_received_data() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/ecc_sed_decoder_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn delay_taps_match_input_history_and_reset_fill() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/delay_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn delay_shift_reg_selects_the_source_word_for_each_stage() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/delay_shift_reg_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn delay_valid_quickchecks_prove() {
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        xlsynth_bx_stdlib::delay_valid_path(),
        &[xlsynth_bx_stdlib::modules_dir()],
    );
}

#[test]
fn credit_sender_admission_and_accounting_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("credit_sender_contract.x"),
        &[xlsynth_bx_stdlib::modules_dir(), &tests],
    );
}

#[test]
fn credit_sender_vc_admission_and_routing_prove() {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(
        &tests.join("credit_sender_vc_contract.x"),
        &[xlsynth_bx_stdlib::modules_dir(), &tests],
    );
}

#[test]
fn credit_receiver_transitions_prove() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/credit_receiver_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}

#[test]
fn credit_counter_accounting_proves() {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/credit_counter_contract.x");
    xlsynth_test_helpers::assert_dslx_quickchecks_prove(&path, &[xlsynth_bx_stdlib::modules_dir()]);
}
