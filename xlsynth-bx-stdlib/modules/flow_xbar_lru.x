// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import flow_mux_lru;
import flow_xbar_core as core;
import mux_bin;

/// Each destination has its own LRU order, an optional slot per source
/// before arbitration and an optional slot after it. Absent slots use no bits.
pub struct State<P: u32, Q: u32, W: u32, REGISTER_DEMUX_OUTPUTS: bool, REGISTER_POP_OUTPUTS: bool> {
    priority: bits[arb_lru::pair_count(P)][Q],
    demux_valid: bits[P * (REGISTER_DEMUX_OUTPUTS as u32)][Q],
    demux_data: bits[W * (REGISTER_DEMUX_OUTPUTS as u32)][P][Q],
    pop_valid: bits[Q * (REGISTER_POP_OUTPUTS as u32)],
    pop_data: bits[W * (REGISTER_POP_OUTPUTS as u32)][Q],
}

/// Ready follows the selected destination even when the source is idle.
pub struct Output<P: u32, Q: u32, W: u32> {
    push_ready: bits[P],
    pop_valid: bits[Q],
    pop_data: bits[W][Q],
}

/// Reset orders all sources by index, with source zero first.
pub fn initial_priority<P: u32, Q: u32>() -> bits[arb_lru::pair_count(P)][Q] {
    [!bits[arb_lru::pair_count(P)]:0, ...]
}

/// Returns (outputs, state_after) for br_flow_xbar_lru. A mux moves its
/// winner behind all peers when it hands off the word, including admission
/// to an empty pop register while the consumer is stalled.
pub fn transfer
    <P: u32, Q: u32, W: u32, REGISTER_DEMUX_OUTPUTS: bool = {false},
     REGISTER_POP_OUTPUTS: bool = {false}>
    (state: State<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>, push_valid: bits[P],
     push_data: bits[W][P], push_dest_id: bits[mux_bin::select_width(Q)][P], pop_ready: bits[Q])
    -> (Output<P, Q, W>, State<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>) {
    type B = core::Buffers<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>;
    type O = core::Output<P, Q, W>;
    const C = arb_lru::pair_count(P);
    let buffers = B {
        demux_valid: state.demux_valid,
        demux_data: state.demux_data,
        pop_valid: state.pop_valid,
        pop_data: state.pop_data,
    };
    let (ports, after, priority) =
        for (j, (ports, next, orders)): (u32, (O, B, bits[C][Q])) in 0..Q {
            let route = core::route(buffers, j, push_valid, push_data, push_dest_id, pop_ready);
            let (offer, order) = flow_mux_lru::transfer<P, W>(
                state.priority[j], route.requests, route.words, route.ready);
            let (ports, next) = core::advance(
                ports, next, j, route, push_data, offer.push_ready, offer.pop_valid_unstable,
                offer.pop_data_unstable);
            (ports, next, update(orders, j, order))
        }((zero!<O>(), buffers, state.priority));
    let output = Output<P, Q, W> {
        push_ready: ports.push_ready,
        pop_valid: ports.pop_valid,
        pop_data: ports.pop_data,
    };
    let next = State<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS> {
        priority,
        demux_valid: after.demux_valid,
        demux_data: after.demux_data,
        pop_valid: after.pop_valid,
        pop_data: after.pop_data,
    };
    (output, next)
}
