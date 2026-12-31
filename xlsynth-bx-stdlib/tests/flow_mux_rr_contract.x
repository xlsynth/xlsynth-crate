// SPDX-License-Identifier: Apache-2.0

import arb_rr_model as model;
import flow_arb_rr as arb;
import flow_mux_rr as mux;
import std;

#[quickcheck(exhaustive)]
fn qc_singleton(valid: bool, data: u8, ready: bool) -> bool {
    let (control, cursor) = arb::transfer<1>(1, valid, ready);
    let (ports, next) = mux::transfer<1, 8>(1, valid, [data], ready);
    control.push_ready == ready && control.pop_valid_unstable == valid && cursor == 1 &&
    ports.push_ready == ready && ports.pop_valid_unstable == valid &&
    ports.pop_data_unstable == data && next == 1
}

/// Each ready bit is independent of its own valid, even before reset
/// when last_grant need not be one-hot. In that case a request can
/// assert pop_valid_unstable without producing a grant.
#[quickcheck(exhaustive)]
fn qc_ready_independent_of_own_valid(last: u3, valid: u3, ready: bool) -> bool {
    let data = zero!<u1[3]>();
    let (control, cursor) = arb::transfer(last, valid, ready);
    let (base, next) = mux::transfer<3, 1>(last, valid, data, ready);
    let agree = control.push_ready == base.push_ready && cursor == next &&
                control.pop_valid_unstable == (valid != 0) &&
                base.pop_valid_unstable == control.pop_valid_unstable;
    for (i, ok): (u32, bool) in 0..3 {
        let toggled = valid ^ (u3:1 << i);
        let (other, _) = mux::transfer<3, 1>(last, toggled, data, ready);
        ok && base.push_ready[i+:u1] == other.push_ready[i+:u1]
    }(agree)
}

/// From a one-hot cursor, compare every ready bit and the current offer
/// with a circular scan. Only an accepted word moves the cursor.
fn matches<N: u32, W: u32>(previous: u32, valid: bits[N], data: bits[W][N], ready: bool) -> bool {
    let last = bits[N]:1 << previous;
    let (control, cursor) = arb::transfer(last, valid, ready);
    let (ports, next) = mux::transfer<N, W>(last, valid, data, ready);
    let winner = model::winner(last, valid);
    let expected_ready = if ready { model::eligible(last, valid) } else { 0 };
    let pop = ready && valid != 0;
    let accepted = ports.push_ready & valid;
    let handshake = control.push_ready == expected_ready &&
                    control.pop_valid_unstable == (valid != 0) &&
                    ports.push_ready == control.push_ready &&
                    ports.pop_valid_unstable == control.pop_valid_unstable &&
                    accepted == (if pop { winner } else { 0 }) &&
                    std::popcount(accepted) == pop as bits[N];
    let order = cursor == next && next == (if pop { winner } else { last });
    for (i, ok): (u32, bool) in 0..N {
        // A competing pop strictly reduces the number of positions
        // before a waiting lane. There are at most N - 1 to begin with.
        let lost = pop && valid[i+:u1] && !accepted[i+:u1];
        let progress = !lost || model::ahead(next, i) < model::ahead(last, i);
        ok && progress && (!winner[i+:u1] || ports.pop_data_unstable == data[i])
    }(handshake && order && (valid != 0 || ports.pop_data_unstable == 0))
}

#[quickcheck(exhaustive)]
fn qc_three(previous: u2, valid: u3, data: u2[3], ready: bool) -> bool {
    matches<3, 2>((previous as u32) % 3, valid, data, ready)
}

#[quickcheck]
fn qc_five(previous: u3, valid: u5, data: u8[5], ready: bool) -> bool {
    matches<5, 8>((previous as u32) % 5, valid, data, ready)
}

/// A new lane can preempt a stalled offer even on the first ready cycle.
/// If the old winner persists, only new arrivals can outrank it.
#[quickcheck(exhaustive)]
fn qc_stalled_preemption(previous: u2, valid: u3, arrivals: u3, ready: bool) -> bool {
    let last = u3:1 << (previous % 3);
    let tags: u3[3] = [1, 2, 4];
    let (stalled, held) = mux::transfer<3, 3>(last, valid, tags, false);
    let (current, _) = mux::transfer<3, 3>(held, valid | arrivals, tags, ready);
    let old = model::winner(last, valid);
    let offered = model::winner(last, old | (arrivals & !valid));
    held == last && stalled.push_ready == 0 && stalled.pop_data_unstable == old &&
    current.pop_data_unstable == offered &&
    ((valid | arrivals) & current.push_ready) == (if ready { offered } else { 0 })
}
