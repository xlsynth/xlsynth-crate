// SPDX-License-Identifier: Apache-2.0

import flow_burst_mux_core_stable as core;
import flow_burst_mux_rr as live;
import flow_mux_core_stable;
import flow_mux_rr_stable;

/// A singleton omits the cursor but still holds its grant across gaps.
pub struct State<N: u32, W: u32, REGISTER_POP_READY: bool> {
    last_grant: bits[flow_mux_rr_stable::cursor_width(N)],
    hold: bits[N],
    buffer: flow_mux_core_stable::State<{W + 1}, REGISTER_POP_READY>,
}

/// Returns (outputs, state_after). Admission to either slot advances
/// priority on the first beat and releases the owner on the last beat.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool = {false}>
    (state: State<N, W, REGISTER_POP_READY>, push_valid: bits[N], push_last: bits[N],
     push_data: bits[W][N], pop_ready: bool)
    -> (core::Output<N, W>, State<N, W, REGISTER_POP_READY>) {
    let ready = flow_mux_core_stable::ready(state.buffer, pop_ready);
    let arb = live::State<N> { last_grant: state.last_grant, hold: state.hold };
    let (offer, next) = live::transfer(arb, push_valid, push_last, push_data, ready);
    let (output, buffer) = core::transfer<N, W, REGISTER_POP_READY>(
        state.buffer, offer.push_ready, offer.pop_valid_unstable, offer.pop_last_unstable,
        offer.pop_data_unstable, pop_ready);
    let after =
        State<N, W, REGISTER_POP_READY> { last_grant: next.last_grant, hold: next.hold, buffer };
    (output, after)
}
