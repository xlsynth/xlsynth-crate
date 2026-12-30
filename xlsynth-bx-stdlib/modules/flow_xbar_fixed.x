// SPDX-License-Identifier: Apache-2.0

import flow_mux_fixed;
import flow_xbar_core as core;
import mux_bin;

/// Returns (outputs, buffers_after) for br_flow_xbar_fixed. Each mux
/// selects its lowest-index requester, regardless of previous winners.
/// With registered demux outputs it arbitrates among stored words.
pub fn transfer
    <P: u32, Q: u32, W: u32, REGISTER_DEMUX_OUTPUTS: bool = {false},
     REGISTER_POP_OUTPUTS: bool = {false}>
    (buffers: core::Buffers<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>,
     push_valid: bits[P], push_data: bits[W][P], push_dest_id: bits[mux_bin::select_width(Q)][P],
     pop_ready: bits[Q])
    -> (core::Output<P, Q, W>, core::Buffers<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>) {
    type B = core::Buffers<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>;
    type O = core::Output<P, Q, W>;
    for (j, (ports, next)): (u32, (O, B)) in 0..Q {
        let route = core::route(buffers, j, push_valid, push_data, push_dest_id, pop_ready);
        let offer = flow_mux_fixed::transfer(route.requests, route.words, route.ready);
        core::advance(
            ports, next, j, route, push_data, offer.push_ready, offer.pop_valid_unstable,
            offer.pop_data_unstable)
    }((zero!<O>(), buffers))
}
