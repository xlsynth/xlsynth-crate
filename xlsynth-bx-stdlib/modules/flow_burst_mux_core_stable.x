// SPDX-License-Identifier: Apache-2.0

import flow_mux_core_stable as core;

/// A valid head stays stable until it pops or reset empties the buffer.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid: bool,
    pop_last: bool,
    pop_data: bits[W],
}

/// Buffer a live burst offer as a single word. The ready mask belongs to
/// the current owner, but the registered head can belong to an older burst.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool>
    (buffer: core::State<{W + 1}, REGISTER_POP_READY>, push_ready: bits[N], valid: bool, last: bool,
     data: bits[W], pop_ready: bool) -> (Output<N, W>, core::State<{W + 1}, REGISTER_POP_READY>) {
    let (ports, next) = core::transfer(buffer, push_ready, valid, last ++ data, pop_ready);
    let output = Output<N, W> {
        push_ready: ports.push_ready,
        pop_valid: ports.pop_valid,
        pop_last: ports.pop_data[W+:u1],
        pop_data: ports.pop_data as bits[W],
    };
    (output, next)
}
