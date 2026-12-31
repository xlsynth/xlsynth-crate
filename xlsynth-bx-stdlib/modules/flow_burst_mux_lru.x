// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import flow_burst_mux_core as core;

/// One priority bit per pair of lanes and a one-hot or empty burst owner.
pub struct State<N: u32> { priority: bits[arb_lru::pair_count(N)], hold: bits[N] }

/// Returns (outputs, state_after). The first accepted beat moves the winner
/// behind all peers. Continuing beats leave their relative order unchanged.
pub fn transfer<N: u32, W: u32>
    (state: State<N>, push_valid: bits[N], push_last: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (core::Output<N, W>, State<N>) {
    let candidate = push_valid & arb_lru::can_grant<N>(state.priority, push_valid);
    let (output, hold, start) =
        core::transfer(state.hold, candidate, push_valid, push_last, push_data, pop_ready);
    let priority =
        if start { arb_lru::demote<N>(state.priority, candidate) } else { state.priority };
    (output, State<N> { priority, hold })
}
