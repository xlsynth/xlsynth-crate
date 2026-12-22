// SPDX-License-Identifier: Apache-2.0

import flow_mux_core_stable as core;
import flow_mux_fixed;

/// Accept the lowest valid lane whenever the buffer has room. A higher
/// priority arrival cannot displace a word that has already been accepted.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool = {false}>
    (state: core::State<W, REGISTER_POP_READY>, push_valid: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (core::Output<N, W>, core::State<W, REGISTER_POP_READY>) {
    let offer = flow_mux_fixed::transfer(push_valid, push_data, core::ready(state, pop_ready));
    core::transfer(
        state, offer.push_ready, offer.pop_valid_unstable, offer.pop_data_unstable, pop_ready)
}
