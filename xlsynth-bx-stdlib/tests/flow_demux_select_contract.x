// SPDX-License-Identifier: Apache-2.0

import flow_demux_select as demux;
import mux_bin;

/// Scan for the destination. Spare codes match none; a singleton ignores select.
pub fn decode<N: u32>(select: bits[mux_bin::select_width(N)]) -> bits[N] {
    for (i, lane): (u32, bits[N]) in 0..N {
        if N == 1 || i == (select as u32) { bits[N]:1 << i } else { lane }
    }(0)
}

/// Retire all popping heads first. Only the selected free slot can be
/// filled, and all other slots retain their data, even when invalid.
pub fn model<N: u32, W: u32>
    (occupied: bits[N], heads: bits[W][N], lane: bits[N], valid: bool, data: bits[W], ready: bits[N])
    -> (bool, demux::State<N, W>) {
    let kept = occupied & !ready;
    let space = (lane & !kept) != 0;
    let push = if space && valid { lane } else { bits[N]:0 };
    let words = for (i, words): (u32, bits[W][N]) in 0..N {
        if push[i+:u1] { update(words, i, data) } else { words }
    }(heads);
    (space, demux::State<N, W> { valid: kept | push, data: words })
}

fn matches_fifos<N: u32, W: u32>
    (state: demux::State<N, W>, select: bits[mux_bin::select_width(N)], valid: bool, data: bits[W],
     ready: bits[N]) -> bool {
    let (ports, next) = demux::transfer<N, W>(state, select, valid, data, ready);
    let (space, expected) = model(state.valid, state.data, decode<N>(select), valid, data, ready);
    ports.push_ready == space && ports.pop_valid == state.valid && ports.pop_data == state.data &&
    next == expected
}

#[quickcheck(exhaustive)]
fn qc_single(state: demux::State<1, 2>, select: u1, valid: bool, data: u2, ready: bool) -> bool {
    matches_fifos(state, select, valid, data, ready)
}

#[quickcheck(exhaustive)]
fn qc_three(state: demux::State<3, 1>, select: u2, valid: bool, data: u1, ready: u3) -> bool {
    matches_fifos(state, select, valid, data, ready)
}

#[quickcheck]
fn qc_four(state: demux::State<4, 73>, select: u2, valid: bool, data: bits[73], ready: u4) -> bool {
    matches_fifos(state, select, valid, data, ready)
}
