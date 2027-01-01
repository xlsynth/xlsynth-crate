// SPDX-License-Identifier: Apache-2.0

import flow_mux_select;
import flow_reg_fwd as fwd;
import mux_bin;

/// Scan the lanes for the ready destination and offered word, including
/// idle lanes. A spare code matches none; a singleton ignores select.
pub fn decode<N: u32, W: u32>
    (select: bits[mux_bin::select_width(N)], data: bits[W][N]) -> (bits[N], bits[W]) {
    for (i, result): (u32, (bits[N], bits[W])) in 0..N {
        if N == 1 || i == (select as u32) { (bits[N]:1 << i, data[i]) } else { result }
    }((0, 0))
}

/// Retire the old head first. Only an accepted lane can change the
/// payload, even when a pop leaves the stage empty.
fn matches_fifo<N: u32, W: u32>
    (state: fwd::State<W>, select: bits[mux_bin::select_width(N)], valid: bits[N], data: bits[W][N],
     ready: bool) -> bool {
    let (ports, next) = flow_mux_select::transfer<N, W>(state, select, valid, data, ready);
    let (lane, word) = decode(select, data);
    let kept = state.valid && !ready;
    let mask = if kept { 0 } else { lane };
    let push = (mask & valid) != 0;
    ports.push_ready == mask && ports.pop_valid == state.valid && ports.pop_data == state.data &&
    next.valid == (kept || push) && next.data == (if push { word } else { state.data })
}

#[quickcheck(exhaustive)]
fn qc_single(state: fwd::State<2>, select: u1, valid: bool, data: u2, ready: bool) -> bool {
    matches_fifo(state, select, valid, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three(state: fwd::State<1>, select: u2, valid: u3, data: u1[3], ready: bool) -> bool {
    matches_fifo(state, select, valid, data, ready)
}

#[quickcheck]
fn qc_four(state: fwd::State<73>, select: u2, valid: u4, data: bits[73][4], ready: bool) -> bool {
    matches_fifo(state, select, valid, data, ready)
}
