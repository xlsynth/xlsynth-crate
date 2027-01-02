// SPDX-License-Identifier: Apache-2.0

//! Checks clocked library blocks against inductive BX invariants with Bitwuzla.

use std::error::Error;
use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_bx::invariant_prover::{
    InvariantMode, InvariantReport, InvariantResult, check_invariant_suite, prove_invariant_file,
};
use xlsynth_bx::{
    ImportOptions, ResetBehavior, empty_package, prepare_block_assertion_proof,
    prepare_validity_proof,
};
use xlsynth_prover::prover::{SolverChoice, prover_for_choice};

#[test]
fn csr_demux_conserves_transactions_across_retimed_paths() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "csr_demux_invariant",
        &["onehot", "decode_miss", "decode_default"],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn csr_demux_ignores_invalid_payloads_and_unstrobed_bytes() -> Result<(), Box<dyn Error>> {
    prove_validity(
        "csr_demux_validity",
        &["paths"],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn csr_mem_interface_holds_requests_and_accounts_for_aborts() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "csr_mem_interface_invariant",
        &["all_modes"],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn csr_mem_interface_ignores_invalid_and_unstrobed_bytes() -> Result<(), Box<dyn Error>> {
    prove_validity(
        "csr_mem_interface_validity",
        &["byte_lanes"],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn counter_decr_tracks_qualified_decrements_and_loads() -> Result<(), Box<dyn Error>> {
    prove_invariants_at_path(
        xlsynth_bx_stdlib::counter_decr_block_path(),
        &[
            "default_decrement",
            "wrapping_decrement",
            "saturating_decrement",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn counter_incr_tracks_qualified_increments_and_loads() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "counter_incr_invariant",
        &["default_increment", "saturating_load_only"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn counter_tracks_qualified_changes_and_loads() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "counter_invariant",
        &["default_counter", "six_values", "nine_values"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn pipeline_check_matches_fixed_latency_transactions() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "pipeline_check_invariant",
        &["same_cycle", "two_cycle_contract", "three_stage_decoder"],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn ecc_secded_decoder_pipelines_received_words_and_errors() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ecc_secded_decoder_invariant",
        &[
            "default_bypass",
            "input_register",
            "syndrome_register",
            "output_register",
            "input_and_syndrome_registers",
            "input_and_output_registers",
            "syndrome_and_output_registers",
            "all_registers",
            "registered_channel",
        ],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn ecc_secded_encoder_pipelines_codewords_and_slices() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ecc_secded_encoder_invariant",
        &[
            "default_bypass",
            "input_register",
            "output_register",
            "both_registers",
        ],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn ecc_sed_encoder_pipelines_codewords() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ecc_sed_encoder_invariant",
        &[
            "default_bypass",
            "input_register",
            "output_register",
            "both_registers",
        ],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn ram_addr_decoder_pipelines_qualified_transactions() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ram_addr_decoder_invariant",
        &["one_stage_address_only", "three_stage_address_and_data"],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn ram_data_rd_pipe_returns_delayed_responses() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ram_data_rd_pipe_invariant",
        &[
            "default_passthrough",
            "single_row_width_stage",
            "depth_stage",
            "width_and_depth_stages",
        ],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn ram_flops_preserves_the_last_write_to_each_row() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ram_flops_invariant",
        &["depth2_width1", "depth3_width5"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn ram_flops_tile_preserves_each_initialized_subword() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ram_flops_tile_invariant",
        &["single_entry", "full_write", "masked_writes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn ram_initializer_fills_each_row_in_order() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ram_initializer_invariant",
        &[
            "depth2_width1",
            "depth3_width5",
            "depth4_width65",
            "depth5_width8",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn credit_counter_tracks_accepted_credits() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "credit_counter_invariant",
        &[
            "default_counter",
            "unit_withhold",
            "unit_without_withhold",
            "unit_nonzero_increment",
            "multi_decrement",
            "wide_counter",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn credit_sender_spends_on_acceptance_and_delivers_each_word() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "credit_sender_invariant",
        &[
            "unit",
            "registered_unit",
            "multiple_flows",
            "registered_flows",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn credit_sender_vc_tracks_each_balance_and_the_shared_pop() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "credit_sender_vc_invariant",
        &["two_vcs", "three_vcs", "four_vcs"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn credit_receiver_conserves_credits_and_forwards_all_flows() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "credit_receiver_invariant",
        &[
            "unit",
            "registered_unit",
            "multiple_flows",
            "registered_flows",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_lockstep_fork_and_join_preserve_the_handshake() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_lockstep_invariant",
        &["single_lane", "three_lanes", "eight_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_fork_select_multihot_pending_delivers_exactly_once() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_fork_select_multihot_pending_invariant",
        &["single_lane", "three_lanes", "eight_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_buffers_implement_an_ordered_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_buffer_invariant",
        &[
            "passthrough",
            "one_none",
            "one_fwd",
            "one_rev",
            "two_none",
            "two_fwd",
            "two_rev",
            "two_both",
            "three_bypass",
            "three_registered",
            "four_bypass",
            "four_registered",
            "five_bypass",
            "five_registered",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn typed_flow_registers_match_width_based_stages() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_reg_typed_invariant",
        &["one_bit", "byte"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn bypass_flow_register_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_reg_none_invariant",
        &["one_bit_queue", "byte_queue", "public_handshake"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn multi_xfer_distributor_rr_preserves_order_and_bounds_waiting() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "multi_xfer_distributor_rr_invariant",
        &["two_flows", "three_of_five", "four_of_four"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn multi_xfer_reg_fwd_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "multi_xfer_reg_fwd_invariant",
        &["two_symbols", "three_symbols", "four_symbols"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn forward_flow_register_satisfies_handshake() -> Result<(), Box<dyn Error>> {
    prove_invariants("flow_reg_fwd_invariant", &["handshake"], NonZeroUsize::MIN)
}

#[test]
fn reverse_flow_register_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_reg_rev_invariant",
        &["default_width", "byte_width"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn combined_flow_register_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_reg_both_invariant",
        &["one_bit_queue", "byte_queue", "registered_handshake"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn ecc_sed_decoder_pipelines_codewords_and_errors() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "ecc_sed_decoder_invariant",
        &[
            "default_bypass",
            "input_register",
            "output_register",
            "both_registers",
        ],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn delay_taps_follow_the_input_history() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "delay_invariant",
        &[
            "default_bypass",
            "one_stage",
            "three_stages",
            "three_stages_nr",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn delay_shift_reg_tracks_loads_and_shifts() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "delay_shift_reg_invariant",
        &[
            "one_stage",
            "three_bytes",
            "const_defaults",
            "const_three_bytes",
            "const_wide",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn delay_valid_taps_follow_the_pipeline() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "delay_valid_invariant",
        &[
            "zero_stage_bypass",
            "gated_first_stage",
            "ungated_first_stage",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn delay_valid_nr_taps_follow_the_pipeline() -> Result<(), Box<dyn Error>> {
    prove_invariants_at_path(
        xlsynth_bx_stdlib::delay_valid_nr_block_path(),
        &[
            "zero_stage_bypass",
            "gated_first_stage",
            "ungated_first_stage",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn grant_holder_preserves_grants_and_masks_updates() -> Result<(), Box<dyn Error>> {
    prove_invariants_at_path(
        xlsynth_bx_stdlib::arb_grant_hold_block_path(),
        &[
            "held_grant_is_stable",
            "held_grant_masks_priority_update",
            "disabled_update_preserves_hold",
        ],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn grant_holder_inline_assertions_hold_for_bounded_and_unbounded_traces()
-> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/arb_grant_hold_assertions.bx");
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_bx_stdlib::modules_dir()],
        ..Default::default()
    };
    let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
    for (mode, expected) in [
        (InvariantMode::Bmc, InvariantResult::Bounded { cycles: 4 }),
        (
            InvariantMode::Induction,
            InvariantResult::Proved { depth: 1 },
        ),
    ] {
        for top in ["grant_holder_3", "checked_grant_holder"] {
            let suite = prepare_block_assertion_proof(
                include_str!("arb_grant_hold_assertions.bx"),
                &path,
                empty_package("arbiter"),
                ResetBehavior::default(),
                &imports,
                true,
                top,
            )?;
            let mut results =
                check_invariant_suite(suite, prover.as_ref(), mode, NonZeroUsize::new(4).unwrap())?;
            let case = results.next().ok_or("missing grant holder proof")?;
            assert_eq!(case.name, top);
            assert_eq!(case.result?, expected, "{top}");
            assert!(results.next().is_none());
        }
    }
    Ok(())
}

#[test]
fn lru_tracks_order_and_bounds_enabled_losses() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "arb_lru_invariant",
        &[
            "single_requester",
            "two_requesters",
            "five_requesters",
            "six_requesters",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn round_robin_tracks_enabled_grants() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "arb_rr_invariant",
        &["single_requester", "grant_order_and_hold", "bounded_wait"],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn priority_round_robin_bounds_highest_priority_losses() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "arb_pri_rr_invariant",
        &["two_requesters", "five_requesters", "five_priorities"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn multi_round_robin_tracks_order_and_bounds_waiting() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "arb_multi_rr_invariant",
        &["two_requesters", "partial_width", "full_width"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn weighted_lru_tracks_order_and_credits_and_bounds_enabled_losses() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "arb_weighted_lru_invariant",
        &["single_requester", "three_requesters", "weighted_shares"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn weighted_round_robin_tracks_credits_and_bounds_waiting() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "arb_weighted_rr_invariant",
        &[
            "single_requester",
            "unrolled_grant_and_credits",
            "pairwise_grant_and_credits",
            "unrolled_bounded_service",
            "pairwise_bounded_service",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn lru_flow_mux_tracks_offers_and_bounds_competing_pops() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_lru_invariant",
        &["single_lane", "three_lanes", "five_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn idle_lanes_cannot_affect_observable_flow_mux_outputs() -> Result<(), Box<dyn Error>> {
    prove_validity(
        "flow_mux_validity",
        &["single_lane", "three_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_serdes_idle_payloads_cannot_affect_transfers() -> Result<(), Box<dyn Error>> {
    prove_validity(
        "flow_serdes_validity",
        &["serializer", "serializer_ready", "deserializer"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_serdes_preserve_slice_order_and_stalled_offers() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_serdes_invariant",
        &["pass_through", "three_slices", "four_bytes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_serdes_round_trip_preserves_meaningful_slices() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_serdes_roundtrip",
        &["pass_through", "three_slices", "four_bytes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_demux_select_preserves_independent_output_queues() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_demux_select_invariant",
        &["single_lane", "three_lanes", "four_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn flow_mux_select_routes_ready_and_holds_accepted_words() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_select_invariant",
        &["single_lane", "three_lanes", "four_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn fixed_flow_mux_preserves_priority_and_order() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_fixed_invariant",
        &["single_lane", "three_lanes", "five_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn stable_lru_flow_mux_orders_words_and_bounds_competing_pushes() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_lru_stable_invariant",
        &["single_lane", "forward", "registered_ready"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn round_robin_flow_mux_bounds_competing_pops_across_stalls() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_rr_invariant",
        &["single_lane", "three_lanes", "five_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn stable_round_robin_flow_mux_orders_words_and_bounds_waiting() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_rr_stable_invariant",
        &["single_lane", "forward", "registered_ready"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn burst_muxes_hold_the_owner_and_follow_each_policy() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_burst_mux_invariant",
        &["single_lane", "three_lanes", "five_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn stable_burst_muxes_track_priority_ownership_and_queued_beats() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_burst_mux_stable_invariant",
        &["single_lane", "forward", "registered_ready"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn burst_mux_ignores_idle_last_and_data() -> Result<(), Box<dyn Error>> {
    prove_validity(
        "flow_burst_mux_validity",
        &["idle_lanes"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn crossbars_track_each_destination_independently() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_xbar_invariant",
        &[
            "default_passthrough",
            "direct",
            "demux_only",
            "pop_only",
            "both",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn crossbars_ignore_idle_words_and_destinations() -> Result<(), Box<dyn Error>> {
    prove_validity("flow_xbar_validity", &["idle_sources"], NonZeroUsize::MIN)
}

#[test]
fn weighted_lru_flow_mux_counts_only_accepted_transfers() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "flow_mux_weighted_lru_invariant",
        &["single_lane", "handshake_and_service", "weighted_shares"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn weighted_flow_mux_routes_handshakes_and_preserves_stalled_priority() -> Result<(), Box<dyn Error>>
{
    prove_invariants(
        "flow_mux_weighted_rr_invariant",
        &[
            "single_lane_handshake",
            "unrolled_handshake_and_stall",
            "pairwise_handshake_and_stall",
        ],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn flop_fifos_preserve_the_queue_and_guard_invalid_data() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_flops_invariant",
        &[
            "depth2_width1_bypass",
            "depth2_width1_buffered",
            "depth2_width5_bypass",
            "depth2_width5_buffered",
            "depth5_width5_bypass",
            "depth5_width5_buffered",
            "depth2_width1_bypass_registered",
            "depth2_width1_buffered_registered",
            "depth2_width5_bypass_registered",
            "depth2_width5_buffered_registered",
            "depth5_width5_bypass_registered",
            "depth5_width5_buffered_registered",
            "depth4_width5_bypass_registered",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn push_credit_flop_fifo_conserves_credits_and_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_flops_push_credit_invariant",
        &[
            "bypass",
            "bypass_registered_push",
            "bypass_registered_pop",
            "bypass_registered_both",
            "buffered",
            "buffered_registered_push",
            "buffered_registered_pop",
            "buffered_registered_both",
            "without_withhold",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn fifo_staging_buffer_orders_reads_and_bypasses() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_staging_buffer_invariant",
        &[
            "cut_through",
            "flow_register",
            "single_slot",
            "registered_single_slot",
            "registered_delayed_slot",
            "registered_ram_slot",
            "ring",
            "ring_ram",
            "ring_delayed",
            "ring_registered",
            "ring_registered_ram",
            "ring_narrow",
            "registered_wrap",
            "registered_wrap_delayed",
            "default_admission",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn external_ram_fifo_preserves_the_queue_and_accesses_live_rows() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_ctrl_1r1w_invariant",
        &[
            "direct",
            "direct_ram",
            "registered",
            "registered_ram",
            "one_cycle",
            "one_cycle_ram",
            "one_cycle_registered",
            "one_cycle_registered_ram",
            "two_cycles",
            "two_cycles_ram",
            "two_cycles_registered",
            "two_cycles_registered_ram",
            "three_cycles_registered",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn push_credit_fifo_conserves_credits_and_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_ctrl_1r1w_push_credit_invariant",
        &[
            "direct",
            "direct_ram",
            "registered_cut_through",
            "one_cycle",
            "one_cycle_ram",
            "registered_single_slot",
            "two_cycles_ram",
            "registered_ring",
            "registered_ram",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn shared_pop_credit_tracks_independent_lru_orders() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_shared_pop_ctrl_credit_invariant",
        &["direct", "banked", "four_ports"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn shared_pop_credit_tracks_reads_and_deallocations() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "fifo_shared_pop_ctrl_credit_ext_arbiter_invariant",
        &["direct", "banked", "delayed_grants"],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn tracker_freelist_preserves_ownership_order_and_progress() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tracker_freelist_invariant",
        &[
            "default_single",
            "single_bypass",
            "single_direct",
            "registered",
            "registered_early_count",
            "registered_bypass",
            "direct",
            "direct_bypass",
        ],
        NonZeroUsize::new(2).unwrap(),
    )
}

#[test]
fn tracker_linked_list_ctrl_preserves_fifo_order_and_ram_links() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tracker_linked_list_ctrl_invariant",
        &[
            "default_single",
            "single_chained",
            "interleaved_direct",
            "interleaved_one_cycle",
            "interleaved_chained",
            "three_lists",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn tracker_reorder_preserves_ownership_order_and_cursor_range() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tracker_reorder_invariant",
        &[
            "default_ring",
            "odd_ring",
            "even_ring",
            "wide_ids",
            "default_range",
            "odd_range",
            "even_range",
            "wide_range",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn tracker_reorder_buffer_preserves_response_order_across_id_reuse() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tracker_reorder_buffer_ctrl_1r1w_invariant",
        &[
            "default_bypass",
            "direct_registered",
            "one_cycle_bypass",
            "one_cycle_registered",
            "two_cycle_bypass",
            "two_cycle_registered",
            "early_reuse",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn tracker_reorder_buffer_flops_preserves_stalled_responses_across_id_reuse()
-> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tracker_reorder_buffer_flops_invariant",
        &[
            "default_bypass",
            "default_registered",
            "wide_bypass",
            "wide_registered",
        ],
        NonZeroUsize::MIN,
    )
}

#[test]
fn tracker_sequence_preserves_ordered_ownership_and_counts() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tracker_sequence_invariant",
        &[
            "default_single",
            "wide_ids",
            "odd_full_ring",
            "even_full_ring",
        ],
        NonZeroUsize::MIN,
    )
}

/// Proves each named two-copy contract with independent idle payloads.
fn prove_validity(
    module: &str,
    expected: &[&str],
    max_depth: NonZeroUsize,
) -> Result<(), Box<dyn Error>> {
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let path = tests.join(format!("{module}.bx"));
    let source = std::fs::read_to_string(&path)?;
    let imports = ImportOptions {
        additional_search_paths: vec![&tests, xlsynth_bx_stdlib::modules_dir()],
        ..Default::default()
    };
    let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
    for &top in expected {
        let suite = prepare_validity_proof(
            &source,
            &path,
            empty_package(module),
            ResetBehavior::default(),
            &imports,
            true,
            Some(top),
        )?;
        let results =
            check_invariant_suite(suite, prover.as_ref(), InvariantMode::Induction, max_depth)?;
        InvariantReport {
            properties: results.collect(),
        }
        .require_all_proved(&[top])?;
    }
    Ok(())
}

/// Proves every named clocked contract in a BX fixture by induction.
fn prove_invariants(
    module: &str,
    expected: &[&str],
    max_depth: NonZeroUsize,
) -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/{module}.bx"));
    prove_invariants_at_path(&path, expected, max_depth)
}

fn prove_invariants_at_path(
    path: &Path,
    expected: &[&str],
    max_depth: NonZeroUsize,
) -> Result<(), Box<dyn Error>> {
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_bx_stdlib::modules_dir()],
        ..Default::default()
    };
    let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
    prove_invariant_file(path, &imports, prover.as_ref(), max_depth)?
        .require_all_proved(expected)?;
    Ok(())
}
