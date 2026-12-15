// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import flow_mux_lru;
import flow_reg_both;
import flow_reg_fwd;

/// The output always holds a registered head. Registering the return path
/// adds a skid slot, occupied when buffer_ready is low.
pub struct State<N: u32, W: u32, REGISTER_POP_READY: bool> {
    priority: bits[arb_lru::pair_count(N)],
    pop_valid: bool,
    pop_data: bits[W],
    buffer_ready: bits[REGISTER_POP_READY as u32],
    skid_data: bits[W * (REGISTER_POP_READY as u32)],
}

/// While pop_valid is high, the head stays valid and unchanged until it
/// pops or reset empties the buffer. Idle lanes can be ready, as in flow_mux_lru.
pub struct Output<N: u32, W: u32> { push_ready: bits[N], pop_valid: bool, pop_data: bits[W] }

/// Returns (outputs, state_after). LRU service occurs on admission to the
/// buffer. With combinational ready, a push can replace a popping head.
/// With registered ready, a stalled head can accept a second word, but a
/// full buffer only reopens for pushes on the step after a pop.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool = {false}>
    (state: State<N, W, REGISTER_POP_READY>, push_valid: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (Output<N, W>, State<N, W, REGISTER_POP_READY>) {
    let ready = if REGISTER_POP_READY {
        state.buffer_ready as bool
    } else {
        flow_reg_fwd::push_ready(state.pop_valid, pop_ready)
    };
    let (offer, priority) =
        flow_mux_lru::transfer<N, W>(state.priority, push_valid, push_data, ready);
    let valid = offer.pop_valid_unstable;
    let data = offer.pop_data_unstable;
    let next = if REGISTER_POP_READY {
        let buffer = flow_reg_both::State<W> {
            push_ready: ready,
            skid_data: state.skid_data as bits[W],
            pop_valid: state.pop_valid,
            pop_data: state.pop_data,
        };
        let (_, after) = flow_reg_both::transfer(buffer, valid, data, pop_ready);
        State<N, W, REGISTER_POP_READY> {
            priority,
            pop_valid: after.pop_valid,
            pop_data: after.pop_data,
            buffer_ready: after.push_ready as bits[REGISTER_POP_READY as u32],
            skid_data: after.skid_data as bits[W * (REGISTER_POP_READY as u32)],
        }
    } else {
        let head = flow_reg_fwd::State<W> { valid: state.pop_valid, data: state.pop_data };
        let (_, after) = flow_reg_fwd::transfer(head, valid, data, pop_ready);
        State<N, W, REGISTER_POP_READY> {
            priority,
            pop_valid: after.valid,
            pop_data: after.data,
            ..state
        }
    };
    let output = Output<N, W> {
        push_ready: offer.push_ready,
        pop_valid: state.pop_valid,
        pop_data: state.pop_data,
    };
    (output, next)
}
