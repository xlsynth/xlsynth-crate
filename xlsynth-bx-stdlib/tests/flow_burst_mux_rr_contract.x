// SPDX-License-Identifier: Apache-2.0

import arb_rr_model as model;
import flow_burst_mux_rr as mux;
import flow_mux_rr_stable;
import std;

/// Model each burst with just the last winning lane and whether it owes
/// another beat. Allow arbitrary valid gaps, payload changes and stalls.
fn matches<N: u32, W: u32>
    (previous: u32, busy: bool, valid: bits[N], last: bits[N], data: bits[W][N], ready: bool)
    -> bool {
    const C = flow_mux_rr_stable::cursor_width(N);
    let cursor = bits[N]:1 << (previous % N);
    let state =
        mux::State<N> { last_grant: cursor as bits[C], hold: if busy { cursor } else { 0 } };
    let (ports, next) = mux::transfer<N, W>(state, valid, last, data, ready);
    let owner = if busy { cursor } else { model::winner(cursor, valid) };
    let offer = (owner & valid) != 0;
    let pop = offer && ready;
    let accepted = ports.push_ready & valid;
    let handshake = ports.push_ready == (if ready { owner } else { 0 }) &&
                    ports.pop_valid_unstable == offer && std::popcount(accepted) == pop as bits[N];
    let select = if N == 1 { bits[N]:1 } else { owner };
    let payload = ports.pop_data_unstable == one_hot_sel(select, data) &&
                  ports.pop_last_unstable == ((select & last) != 0);
    let after = if pop { owner } else { cursor };
    let held = if pop { (owner & last) == 0 } else { busy };
    let order = next.last_grant == after as bits[C] && next.hold == (if held { after } else { 0 });

    // A waiting lane gets closer on every competing burst start, not on
    // every beat. A burst can pause or continue indefinitely.
    for (i, ok): (u32, bool) in 0..N {
        let lost = pop && !busy && valid[i+:u1] && !accepted[i+:u1];
        ok && (!lost || model::ahead(after, i) < model::ahead(cursor, i))
    }(handshake && payload && order)
}

#[quickcheck(exhaustive)]
fn qc_singleton(busy: bool, valid: bool, last: bool, data: u8, ready: bool) -> bool {
    matches<1, 8>(0, busy, valid, last, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three(previous: u2, busy: bool, valid: u3, last: u3, data: u1[3], ready: bool) -> bool {
    matches<3, 1>(previous as u32, busy, valid, last, data, ready)
}

#[quickcheck]
fn qc_five(previous: u3, busy: bool, valid: u5, last: u5, data: u8[5], ready: bool) -> bool {
    matches<5, 8>(previous as u32, busy, valid, last, data, ready)
}
