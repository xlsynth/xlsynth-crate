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
