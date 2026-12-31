// SPDX-License-Identifier: Apache-2.0

import flow_burst_mux_core_stable as core;
import flow_burst_mux_fixed as live;
import flow_mux_core_stable;

/// The hold tracks the input burst. Each occupied buffer slot stores
/// the last bit alongside its word, even after the owner has changed.
pub struct State<N: u32, W: u32, REGISTER_POP_READY: bool> {
    hold: bits[N],
    buffer: flow_mux_core_stable::State<{W + 1}, REGISTER_POP_READY>,
}

/// A valid head stays stable until it pops or reset empties the buffer.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid: bool,
    pop_last: bool,
    pop_data: bits[W],
}

/// Returns (outputs, state_after). Accepting a last beat into either
/// slot releases the owner without waiting for that beat to pop.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool = {false}>
    (state: State<N, W, REGISTER_POP_READY>, push_valid: bits[N], push_last: bits[N],
     push_data: bits[W][N], pop_ready: bool) -> (Output<N, W>, State<N, W, REGISTER_POP_READY>) {
    let ready = flow_mux_core_stable::ready(state.buffer, pop_ready);
    let (offer, hold) = live::transfer(state.hold, push_valid, push_last, push_data, ready);
    let (ports, buffer) = core::transfer<N, W, REGISTER_POP_READY>(
        state.buffer, offer.push_ready, offer.pop_valid_unstable, offer.pop_last_unstable,
        offer.pop_data_unstable, pop_ready);

    // Preserve the public fixed-priority output type for existing callers.
    let output = Output<N, W> {
        push_ready: ports.push_ready,
        pop_valid: ports.pop_valid,
        pop_last: ports.pop_last,
        pop_data: ports.pop_data,
    };
    (output, State<N, W, REGISTER_POP_READY> { hold, buffer })
}
