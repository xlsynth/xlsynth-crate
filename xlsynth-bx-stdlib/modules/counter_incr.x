// SPDX-License-Identifier: Apache-2.0

import counter;

/// Increment-only transition for Bedrock's br_counter_incr. V and I are
/// the minimum widths of max_value and max_increment, respectively, with
/// 1 <= max_increment <= max_value. Supply initial_value <= max_value
/// when loading it, and incr <= max_increment whenever incr_valid is high.
///
/// Reinit selects initial_value as the base. REINIT_AND_INCR allows a valid
/// increment to apply to that base. The default wraps modulo max_value + 1.
/// Enabling SATURATE defaults WRAP to false. With both disabled, the caller
/// must prevent overflow. Returns the combinational outputs and the
/// after-state. Synchronous reset loads initial_value while value_next
/// still exposes the projected count.
pub fn counter_incr_step
    <V: u32, I: u32, REINIT_AND_INCR: bool = {true}, SATURATE: bool = {false},
     WRAP: bool = {!SATURATE}>
    (max_value: bits[V], max_increment: bits[I], value: bits[V], rst: bool, reinit: bool,
     initial_value: bits[V], incr_valid: bool, incr: bits[I]) -> (counter::Output<V>, bits[V]) {
    counter::counter_step<V, I, WRAP, REINIT_AND_INCR, SATURATE>(
        max_value, max_increment, value, rst, reinit, initial_value, incr_valid, incr, false, 0)
}
