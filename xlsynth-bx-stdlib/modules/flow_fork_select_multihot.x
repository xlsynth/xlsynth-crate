// SPDX-License-Identifier: Apache-2.0

import std;

/// Handshake outputs of a combinational fork, with one valid bit per pop lane.
pub struct Output<N: u32> { push_ready: bool, pop_valid_unstable: bits[N] }

/// Matches Bedrock RTL's br_flow_fork_select_multihot. An empty selection
/// accepts the push without sending it anywhere. Otherwise all selected lanes
/// transfer together. A lane can lose valid if a different selected lane stalls.
pub fn flow_fork_select_multihot<N: u32>
    (push_valid: bool, push_select_multihot: bits[N], pop_ready: bits[N]) -> Output<N> {
    const_assert!(N >= 1);
    let stalled = push_select_multihot & !pop_ready;
    let pop_valid_unstable = for (i, valid): (u32, bits[N]) in 0..N {
        // Exclude this lane before reducing so its ready cannot feed its own valid.
        let other_stalls = bit_slice_update(stalled, i, false);
        let offer = push_valid && push_select_multihot[i+:u1] && other_stalls == 0;
        bit_slice_update(valid, i, offer)
    }(bits[N]:0);
    Output<N> { push_ready: stalled == 0, pop_valid_unstable }
}

/// For a valid push, only a sole stalled lane sees valid during backpressure.
/// With two or more stalls no lane sees valid.
fn matches_offers<N: u32>(valid: bool, selected: bits[N], ready: bits[N]) -> bool {
    let result = flow_fork_select_multihot(valid, selected, ready);
    let all_ready = (ready & selected) == selected;
    let blocked = selected & !ready;
    let offers = if !valid {
        0
    } else if all_ready {
        selected
    } else if std::is_pow2(blocked) {
        blocked
    } else {
        0
    };
    result.push_ready == all_ready && result.pop_valid_unstable == offers
}

#[quickcheck(exhaustive)]
fn qc_fork_one(valid: bool, selected: u1, ready: u1) -> bool {
    matches_offers(valid, selected, ready)
}

#[quickcheck(exhaustive)]
fn qc_fork_two(valid: bool, selected: u2, ready: u2) -> bool {
    matches_offers(valid, selected, ready)
}

#[quickcheck(exhaustive)]
fn qc_fork_five(valid: bool, selected: u5, ready: u5) -> bool {
    matches_offers(valid, selected, ready)
}

#[quickcheck]
fn qc_fork_wide(valid: bool, selected: u32, ready: u32) -> bool {
    matches_offers(valid, selected, ready)
}
