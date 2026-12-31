// SPDX-License-Identifier: Apache-2.0

import flow_burst_mux_fixed as mux;
import flow_mux_fixed_contract as model;
import std;

/// Start with any one-hot owner or an empty hold. Unlike the ordinary
/// fixed mux, idle lanes ahead of the winner must not see ready.
fn matches<N: u32, W: u32>
    (hold: bits[N], valid: bits[N], last: bits[N], data: bits[W][N], ready: bool) -> bool {
    let (ports, next) = mux::transfer(hold, valid, last, data, ready);
    let owner = if hold != 0 { hold } else { valid & model::eligible(valid) };
    let offer = (owner & valid) != 0;
    let pop = offer && ready;
    let accepted = valid & ports.push_ready;
    let handshake = ports.push_ready == (if ready { owner } else { 0 }) &&
                    ports.pop_valid_unstable == offer && std::popcount(accepted) == pop as bits[N];

    // Even a paused owner drives last and data. A singleton always
    // passes both through, including when there is no owner.
    let tail = if N == 1 { last as bool } else { (owner & last) != 0 };
    let payload = ports.pop_last_unstable == tail &&
                  ports.pop_data_unstable == model::offered_word(owner, data);
    let after = if pop { if tail { bits[N]:0 } else { owner } } else { hold };
    handshake && payload && next == after
}

#[quickcheck(exhaustive)]
fn qc_singleton(busy: bool, valid: bool, last: bool, data: u8, ready: bool) -> bool {
    matches(busy, valid, last, [data], ready)
}

// An index outside the lane range represents an empty hold.
#[quickcheck(exhaustive)]
fn qc_three(index: u2, valid: u3, last: u3, data: u1[3], ready: bool) -> bool {
    matches(u3:1 << index, valid, last, data, ready)
}

#[quickcheck]
fn qc_five(index: u3, valid: u5, last: u5, data: u8[5], ready: bool) -> bool {
    matches(u5:1 << index, valid, last, data, ready)
}
