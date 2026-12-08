// SPDX-License-Identifier: Apache-2.0

import std;

/// Handshake outputs of a combinational join, with one ready bit per push lane.
pub struct Output<N: u32> { push_ready: bits[N], pop_valid_unstable: bool }

/// Matches Bedrock RTL's br_flow_join_select_multihot. Selected inputs transfer
/// together. Changing the selection under backpressure can withdraw pop valid.
///
/// By default an empty selection suppresses pop valid. With ALLOW_EMPTY_SELECT
/// false, the caller must select at least one lane: the RTL omits that guard.
pub fn flow_join_select_multihot<N: u32, ALLOW_EMPTY_SELECT: bool = {true}>
    (select_multihot: bits[N], push_valid: bits[N], pop_ready: bool) -> Output<N> {
    const_assert!(N >= 1);
    let missing = select_multihot & !push_valid;
    let push_ready = for (i, ready): (u32, bits[N]) in 0..N {
        // A lane waits for the other selected inputs, never for its own valid.
        let other_missing = bit_slice_update(missing, i, false);
        let accept = pop_ready && select_multihot[i+:u1] && other_missing == 0;
        bit_slice_update(ready, i, accept)
    }(bits[N]:0);
    let pop_valid_unstable = missing == 0 && (!ALLOW_EMPTY_SELECT || select_multihot != 0);
    Output<N> { push_ready, pop_valid_unstable }
}

/// When the consumer is ready, either all selected lanes can transfer, a
/// single missing lane can complete the join, or no lane can complete it.
fn matches_join<N: u32>(selected: bits[N], valid: bits[N], ready: bool) -> bool {
    let guarded = flow_join_select_multihot(selected, valid, ready);
    let unguarded = flow_join_select_multihot<N, false>(selected, valid, ready);
    let complete = (selected & valid) == selected;
    let absent = selected & !valid;
    let expected_ready = if !ready {
        0
    } else if complete {
        selected
    } else if std::is_pow2(absent) {
        absent
    } else {
        0
    };
    guarded.push_ready == expected_ready && unguarded.push_ready == expected_ready &&
    guarded.pop_valid_unstable == (complete && selected != 0) &&
    unguarded.pop_valid_unstable == complete
}

#[quickcheck(exhaustive)]
fn qc_join_one(selected: u1, valid: u1, ready: bool) -> bool {
    matches_join(selected, valid, ready)
}

#[quickcheck(exhaustive)]
fn qc_join_two(selected: u2, valid: u2, ready: bool) -> bool {
    matches_join(selected, valid, ready)
}

#[quickcheck(exhaustive)]
fn qc_join_five(selected: u5, valid: u5, ready: bool) -> bool {
    matches_join(selected, valid, ready)
}

#[quickcheck]
fn qc_join_wide(selected: u32, valid: u32, ready: bool) -> bool {
    matches_join(selected, valid, ready)
}
