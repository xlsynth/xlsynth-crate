// SPDX-License-Identifier: Apache-2.0

import counter_decr;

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
    let (ports, after) = counter_decr::counter_decr_step<3, 2, APPLY, SATURATE>(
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
