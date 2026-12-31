// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as model;
import flow_burst_mux_lru as mux;
import std;

/// Model a burst with a permutation of ranks and one busy bit. The lane
/// at rank zero started the most recent burst, so it owns any remaining beats.
fn matches<N: u32, W: u32>
    (rank: bits[model::width(N)][N], busy: bool, valid: bits[N], last: bits[N], data: bits[W][N],
     ready: bool) -> bool {
    let before = if model::valid(rank) { rank } else { model::initial<N>() };
    let hold = for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, busy && before[i] == 0)
    }(0);
    let state = mux::State<N> { priority: model::pairs(before), hold };
    let (ports, next) = mux::transfer<N, W>(state, valid, last, data, ready);
    let (winner, after) = model::step(before, ready && !busy, valid);
    let owner = if busy { hold } else { winner };
    let offer = (owner & valid) != 0;
    let pop = offer && ready;
    let accepted = valid & ports.push_ready;
    let handshake = ports.push_ready == (if ready { owner } else { 0 }) &&
                    ports.pop_valid_unstable == offer && std::popcount(accepted) == pop as bits[N];
    let select = if N == 1 { bits[N]:1 } else { owner };
    let payload = ports.pop_data_unstable == one_hot_sel(select, data) &&
                  ports.pop_last_unstable == ((select & last) != 0);
    let order = model::valid(after) && next.priority == model::pairs(after) &&
                next.hold == (if pop { owner & !last } else { hold });

    // Only a winning start can lower a lane's rank. Every competing
    // start while it requests service raises it, even across request gaps.
    for (i, ok): (u32, bool) in 0..N {
        let progress = if !pop || busy {
            after[i] == before[i]
        } else if accepted[i+:u1] {
            after[i] == 0
        } else if valid[i+:u1] {
            after[i] > before[i]
        } else {
            after[i] >= before[i]
        };
        ok && progress
    }(handshake && payload && order)
}

#[quickcheck(exhaustive)]
fn qc_singleton(busy: bool, valid: bool, last: bool, data: u8, ready: bool) -> bool {
    matches<1, 8>(model::initial<1>(), busy, valid, last, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three(rank: u2[3], busy: bool, valid: u3, last: u3, data: u1[3], ready: bool) -> bool {
    matches<3, 1>(rank, busy, valid, last, data, ready)
}

#[quickcheck]
fn qc_five(rank: u3[5], busy: bool, valid: u5, last: u5, data: u8[5], ready: bool) -> bool {
    matches<5, 8>(rank, busy, valid, last, data, ready)
}
