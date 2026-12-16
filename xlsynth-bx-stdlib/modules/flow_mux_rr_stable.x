// SPDX-License-Identifier: Apache-2.0

import flow_mux_rr;
import flow_reg_both;
import flow_reg_fwd;

/// A singleton needs no arbitration state, but still buffers its output.
pub fn cursor_width(n: u32) -> u32 { if n == 1 { 0 } else { n } }

/// The one-hot cursor records the last admission, not the last pop.
/// The optional skid slot holds a second word when buffer_ready is low.
pub struct State<N: u32, W: u32, REGISTER_POP_READY: bool> {
    last_grant: bits[cursor_width(N)],
    pop_valid: bool,
    pop_data: bits[W],
    buffer_ready: bits[REGISTER_POP_READY as u32],
    skid_data: bits[W * (REGISTER_POP_READY as u32)],
}

/// An idle lane can be ready. Once valid, the registered head stays valid
/// and unchanged until the consumer accepts it or reset empties the buffer.
pub struct Output<N: u32, W: u32> { push_ready: bits[N], pop_valid: bool, pop_data: bits[W] }

/// Returns (outputs, state_after). Arbitrate for space in the output buffer.
/// A forward stage can replace a popping head. Registering ready allows a
/// push behind a stalled head, but a full buffer cannot accept on the pop cycle.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool = {false}>
    (state: State<N, W, REGISTER_POP_READY>, push_valid: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (Output<N, W>, State<N, W, REGISTER_POP_READY>) {
    const_assert!(N >= 1 && W >= 1);
    let ready = if REGISTER_POP_READY {
        state.buffer_ready as bool
    } else {
        flow_reg_fwd::push_ready(state.pop_valid, pop_ready)
    };
    let last = if N == 1 { bits[N]:1 } else { state.last_grant as bits[N] };
    let (offer, next_last) = flow_mux_rr::transfer<N, W>(last, push_valid, push_data, ready);
    let last_grant = next_last as bits[cursor_width(N)];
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
            last_grant,
            pop_valid: after.pop_valid,
            pop_data: after.pop_data,
            buffer_ready: after.push_ready as bits[REGISTER_POP_READY as u32],
            skid_data: after.skid_data as bits[W * (REGISTER_POP_READY as u32)],
        }
    } else {
        let head = flow_reg_fwd::State<W> { valid: state.pop_valid, data: state.pop_data };
        let (_, after) = flow_reg_fwd::transfer(head, valid, data, pop_ready);
        State<N, W, REGISTER_POP_READY> {
            last_grant,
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
