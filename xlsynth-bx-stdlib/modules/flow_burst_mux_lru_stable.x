// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import flow_burst_mux_core_stable as core;
import flow_burst_mux_lru as live;
import flow_mux_core_stable;

/// One priority bit per pair of lanes. The hold tracks the input burst,
/// which can differ from the burst at the head of the buffer.
pub struct State<N: u32, W: u32, REGISTER_POP_READY: bool> {
    priority: bits[arb_lru::pair_count(N)],
    hold: bits[N],
    buffer: flow_mux_core_stable::State<{W + 1}, REGISTER_POP_READY>,
}

/// Returns (outputs, state_after). Admitting a first beat to either slot
/// moves its lane behind all peers. Admitting the last beat releases it.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool = {false}>
    (state: State<N, W, REGISTER_POP_READY>, push_valid: bits[N], push_last: bits[N],
     push_data: bits[W][N], pop_ready: bool)
    -> (core::Output<N, W>, State<N, W, REGISTER_POP_READY>) {
    let ready = flow_mux_core_stable::ready(state.buffer, pop_ready);
    let arb = live::State<N> { priority: state.priority, hold: state.hold };
    let (offer, next) = live::transfer(arb, push_valid, push_last, push_data, ready);
    let (output, buffer) = core::transfer<N, W, REGISTER_POP_READY>(
        state.buffer, offer.push_ready, offer.pop_valid_unstable, offer.pop_last_unstable,
        offer.pop_data_unstable, pop_ready);
    let after =
        State<N, W, REGISTER_POP_READY> { priority: next.priority, hold: next.hold, buffer };
    (output, after)
}
