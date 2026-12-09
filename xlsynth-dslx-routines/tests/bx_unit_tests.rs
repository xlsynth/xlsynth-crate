// SPDX-License-Identifier: Apache-2.0

use std::path::Path;

use xlsynth_bx::{ImportOptions, ResetBehavior, empty_package, run_tests};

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
fn credit_sender_grant_and_reset_timing() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "credit_sender_test",
        &["ready_without_request", "registered_grants_and_reset"],
    )
}

#[test]
fn credit_receiver_delays_sender_outputs() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests(
        "credit_receiver_test",
        &["registered_credit_survives_new_stall_or_sender_reset"],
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
fn delay_valid_nr_clocked_bubbles() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests_at_path(
        xlsynth_dslx_routines::delay_valid_nr_block_path(),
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
fn multi_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_multi_rr_test", &["wrap_hold_and_reset"])
}

#[test]
fn weighted_round_robin_clocked_grants() -> Result<(), Box<dyn std::error::Error>> {
    run_clocked_tests("arb_weighted_rr_test", &["idle_lane_refill_hold_and_reset"])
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
        additional_search_paths: vec![xlsynth_dslx_routines::dslx_dir()],
        ..Default::default()
    };
    let report = run_tests(
        &source,
        path,
        empty_package(module),
        ResetBehavior::default(),
        &imports,
        true,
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
