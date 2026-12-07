// SPDX-License-Identifier: Apache-2.0

import counter;

/// Transition for Bedrock's br_counter_decr. V and D are the minimum widths
/// of max_value and the maximum decrement, with 1 <= max_decrement <= max_value.
/// The latter bound constrains valid inputs but does not enter the arithmetic.
/// Supply initial_value <= max_value. When decr_valid, supply decr <= max_decrement.
///
/// Reinit selects initial_value, optionally applying a valid decrement to it.
/// Underflow wraps modulo max_value + 1 unless SATURATE selects a floor of zero.
/// Returns the visible ports and the stored result. Synchronous reset overrides
/// only storage, not the current count or its combinational projection.
pub fn counter_decr_step<V: u32, D: u32, REINIT_AND_DECR: bool = {true}, SATURATE: bool = {false}>
    (max_value: bits[V], value: bits[V], rst: bool, reinit: bool, initial_value: bits[V],
     decr_valid: bool, decr: bits[D]) -> (counter::Output<V>, bits[V]) {
    const_assert!(D >= 1 && D <= V);

    let base = if reinit { initial_value } else { value };
    let apply = decr_valid && (!reinit || REINIT_AND_DECR);
    let amount = if apply { decr as bits[V] } else { 0 };
    let difference = base - amount;

    // Unlike br_counter, only a borrow triggers correction. An unused high
    // count can still be visible on the reset cycle. The V-bit period is zero
    // for a full-width modulus, where the subtraction already wraps naturally.
    let value_next = if amount <= base {
        difference
    } else if SATURATE {
        0
    } else {
        difference + (max_value + 1)
    };

    // Keep the explicit hold so synthesis can infer the register enable.
    let load = rst || reinit || decr_valid;
    let data = if rst { initial_value } else { value_next };
    let next = if load { data } else { value };
    (counter::Output<V> { value, value_next }, next)
}

// Use a signed reference difference. Even the unused encoding 7 must pass
// through unchanged when idle. Reset can load a different value than either
// visible port. Check the register hold separately from the projection.
fn matches<APPLY: bool, SATURATE: bool>
    (value: u3, rst: bool, reinit: bool, initial_value: u3, decr_valid: bool, decr: u2) -> bool {
    let base = if reinit { initial_value } else { value };
    let difference = (base as s4) - (decr as s4);
    let projected = if !decr_valid || (reinit && !APPLY) {
        base
    } else if difference >= 0 {
        difference as u3
    } else if SATURATE {
        0
    } else {
        (s4:7 + difference) as u3
    };
    let stored = if rst {
        initial_value
    } else if reinit || decr_valid {
        projected
    } else {
        value
    };
    let (ports, after) = counter_decr_step<3, 2, APPLY, SATURATE>(
        6, value, rst, reinit, initial_value, decr_valid, decr);
    ports.value == value && ports.value_next == projected && after == stored
}

#[quickcheck(exhaustive)]
fn qc_decrement_modes
    (value: u3, rst: bool, reinit: bool, initial_value: u3, decr_valid: bool, decr: u2) -> bool {
    matches<true, false>(value, rst, reinit, initial_value, decr_valid, decr) &&
    matches<false, false>(value, rst, reinit, initial_value, decr_valid, decr) &&
    matches<true, true>(value, rst, reinit, initial_value, decr_valid, decr) &&
    matches<false, true>(value, rst, reinit, initial_value, decr_valid, decr)
}
