// SPDX-License-Identifier: Apache-2.0

use std::error::Error;
use std::num::NonZeroUsize;
use std::path::Path;

use xlsynth_bx::ImportOptions;
use xlsynth_bx::invariant_prover::prove_invariant_file;
use xlsynth_prover::prover::{SolverChoice, prover_for_choice};

#[test]
fn credit_counter_tracks_accepted_credits() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/credit_counter_invariant.bx",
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
fn forward_flow_register_satisfies_handshake() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/flow_reg_fwd_invariant.bx",
        &["handshake"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn reverse_flow_register_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/flow_reg_rev_invariant.bx",
        &["default_width", "byte_width"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn combined_flow_register_preserves_the_queue() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/flow_reg_both_invariant.bx",
        &["one_bit_queue", "byte_queue", "registered_handshake"],
        NonZeroUsize::MIN,
    )
}

#[test]
fn delay_valid_taps_follow_the_pipeline() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/delay_valid_invariant.bx",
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
    prove_invariants(
        "src/dslx/arb_grant_hold_block.bx",
        &[
            "held_grant_is_stable",
            "held_grant_masks_priority_update",
            "disabled_update_preserves_hold",
        ],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn round_robin_tracks_enabled_grants() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/arb_rr_invariant.bx",
        &["single_requester", "grant_order_and_hold", "bounded_wait"],
        NonZeroUsize::new(3).unwrap(),
    )
}

#[test]
fn flop_fifos_preserve_the_queue_and_guard_invalid_data() -> Result<(), Box<dyn Error>> {
    prove_invariants(
        "tests/fifo_flops_invariant.bx",
        &[
            "depth2_width1_bypass",
            "depth2_width1_buffered",
            "depth2_width5_bypass",
            "depth2_width5_buffered",
            "depth5_width5_bypass",
            "depth5_width5_buffered",
        ],
        NonZeroUsize::MIN,
    )
}

/// Proves every named clocked contract in a BX fixture by induction.
fn prove_invariants(
    relative_path: &str,
    expected: &[&str],
    max_depth: NonZeroUsize,
) -> Result<(), Box<dyn Error>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_path);
    let imports = ImportOptions {
        additional_search_paths: vec![xlsynth_dslx_routines::dslx_dir()],
        ..Default::default()
    };
    let prover = prover_for_choice(SolverChoice::Bitwuzla, None);
    prove_invariant_file(&path, &imports, prover.as_ref(), max_depth)?
        .require_all_proved(expected)?;
    Ok(())
}
