// SPDX-License-Identifier: Apache-2.0

import arb_weighted_rr as arb;
import flow_mux_weighted_rr as mux;
import std;

/// A single lane offers its live word even while invalid, but only a transfer
/// asserts ready. The singleton has no priority history to advance.
#[quickcheck(exhaustive)]
fn qc_singleton_live_word(rst: bool, weight: u2, valid: bool, data: u4, ready: bool) -> bool {
    let state = arb::arb_weighted_rr_init<1, 7>();
    let weights = [std::max(weight, 1)];
    let (output, next) = mux::flow_mux_weighted_rr_step<1, 4, 3, 7, false>(
        state, rst, weights, valid, [data], ready);
    let pairwise =
        mux::flow_mux_weighted_rr_step<1, 4, 3, 7, true>(state, rst, weights, valid, [data], ready);
    (output, next) == pairwise && next == state && output.push_ready == (valid && ready) &&
    output.pop_valid_unstable == valid && output.pop_data_unstable == data
}

/// Compare the winner and accepted transition to the weighted arbiter. Check
/// each lane's offered word even when stalled, and vary every payload while
/// holding the controls fixed to check that arbitration is data-independent.
fn routes_weighted_winner<PAIRWISE: bool>
    (state: arb::State<3, 7>, rst: bool, weights: u2[3], valid: u3, data: u8[3], other_data: u8[3],
     ready: bool) -> bool {
    let transfer = valid != 0 && ready;
    let (winner, expected_next) =
        arb::arb_weighted_rr_step<3, 3, 7, PAIRWISE>(state, rst, transfer, valid, weights);
    let (output, next) = mux::flow_mux_weighted_rr_step<3, 8, 3, 7, PAIRWISE>(
        state, rst, weights, valid, data, ready);
    let (other, other_next) = mux::flow_mux_weighted_rr_step<3, 8, 3, 7, PAIRWISE>(
        state, rst, weights, valid, other_data, ready);
    let selected_word = for (i, ok): (u32, bool) in 0..3 {
        ok && (!winner[i+:u1] || output.pop_data_unstable == data[i])
    }(valid != 0 || output.pop_data_unstable == 0);
    let pushes = output.push_ready & valid;
    let one_push_per_pop = std::popcount(pushes) == transfer as u3;
    let holds_or_resets =
        if rst { next == arb::arb_weighted_rr_init<3, 7>() } else { transfer || next == state };
    output.push_ready == (if ready { winner } else { 0 }) &&
    output.pop_valid_unstable == (valid != 0) && selected_word && one_push_per_pop &&
    next == expected_next && holds_or_resets && output.push_ready == other.push_ready &&
    output.pop_valid_unstable == other.pop_valid_unstable && next == other_next
}

#[quickcheck]
fn qc_three_lanes_weighted_handshake
    (previous: u2, balances: u3[3], rst: bool, weight_seed: u2[3], valid: u3, data: u8[3],
     other_data: u8[3], ready: bool) -> bool {
    let state =
        arb::State<3, 7> { last_grant: u3:1 << (previous % 3), accumulated_weight: balances };
    let weights = for (i, weights): (u32, u2[3]) in 0..3 {
        update(weights, i, std::max(weight_seed[i], 1))
    }(weight_seed);
    routes_weighted_winner<false>(state, rst, weights, valid, data, other_data, ready) &&
    routes_weighted_winner<true>(state, rst, weights, valid, data, other_data, ready)
}
