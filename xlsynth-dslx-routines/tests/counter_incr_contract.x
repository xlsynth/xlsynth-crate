// SPDX-License-Identifier: Apache-2.0

import counter;
import counter_incr;

/// Compare both ports and the stored result. Reset samples initial_value.
/// An idle cycle holds the register even if the projection corrects an unused encoding.
fn matches
    (result: (counter::Output<3>, u3), value: u3, projected: u3, rst: bool, load: bool,
     initial_value: u3) -> bool {
    let (ports, after) = result;
    let stored = if rst {
        initial_value
    } else if load {
        projected
    } else {
        value
    };
    ports.value == value && ports.value_next == projected && after == stored
}

/// Check the public policy defaults and the raw mode at a non-power-of-two
/// period, including the unused count 7 and unused increment 3.
#[quickcheck(exhaustive)]
fn qc_increment_modes
    (value: u3, rst: bool, reinit: bool, initial_value: u3, incr_valid: bool, incr: u2) -> bool {
    let base = if reinit { initial_value } else { value };
    let sum = (base as u4) + (if incr_valid { incr as u4 } else { 0 });
    let load = reinit || incr_valid;
    let wrapped = counter_incr::counter_incr_step(
        u3:6, u2:2, value, rst, reinit, initial_value, incr_valid, incr);
    let saturated = counter_incr::counter_incr_step<3, 2, false, true>(
        6, 2, value, rst, reinit, initial_value, incr_valid, incr);
    let raw = counter_incr::counter_incr_step<3, 2, true, false, false>(
        6, 2, value, rst, reinit, initial_value, incr_valid, incr);
    let saturating_sum = if reinit { initial_value as u4 } else { sum };
    let capped = if saturating_sum > 6 { 6 } else { saturating_sum as u3 };
    matches(wrapped, value, (sum % 7) as u3, rst, load, initial_value) &&
    matches(saturated, value, capped, rst, load, initial_value) &&
    matches(raw, value, sum as u3, rst, load, initial_value)
}
