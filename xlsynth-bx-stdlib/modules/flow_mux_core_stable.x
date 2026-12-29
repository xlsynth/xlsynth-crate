// SPDX-License-Identifier: Apache-2.0

import flow_reg_both;
import flow_reg_fwd;

/// The stable output stage has no arbitration state. A low registered
/// buffer_ready means the skid slot behind the head is occupied.
pub struct State<W: u32, REGISTER_POP_READY: bool> {
    pop_valid: bool,
    pop_data: bits[W],
    buffer_ready: bits[REGISTER_POP_READY as u32],
    skid_data: bits[W * (REGISTER_POP_READY as u32)],
}

/// The ready mask reflects the current offer, but the consumer sees the
/// registered head until it pops or reset empties the buffer.
pub struct Output<N: u32, W: u32> { push_ready: bits[N], pop_valid: bool, pop_data: bits[W] }

/// Feed this readiness to the live mux instead of downstream pop_ready.
/// Admission, including a push to the skid slot, is what advances priority.
pub fn ready<W: u32, REGISTER_POP_READY: bool>
    (state: State<W, REGISTER_POP_READY>, pop_ready: bool) -> bool {
    if REGISTER_POP_READY {
        state.buffer_ready as bool
    } else {
        flow_reg_fwd::push_ready(state.pop_valid, pop_ready)
    }
}

/// Buffer the live mux's offer. A forward stage can replace a popping
/// head immediately. A full registered-ready stage reopens one cycle later.
pub fn transfer<N: u32, W: u32, REGISTER_POP_READY: bool>
    (state: State<W, REGISTER_POP_READY>, push_ready: bits[N], valid: bool, data: bits[W],
     pop_ready: bool) -> (Output<N, W>, State<W, REGISTER_POP_READY>) {
    const_assert!(N >= 1 && W >= 1);
    let next = if REGISTER_POP_READY {
        let buffer = flow_reg_both::State<W> {
            push_ready: state.buffer_ready as bool,
            skid_data: state.skid_data as bits[W],
            pop_valid: state.pop_valid,
            pop_data: state.pop_data,
        };
        let (_, after) = flow_reg_both::transfer(buffer, valid, data, pop_ready);
        State<W, REGISTER_POP_READY> {
            pop_valid: after.pop_valid,
            pop_data: after.pop_data,
            buffer_ready: after.push_ready as bits[REGISTER_POP_READY as u32],
            skid_data: after.skid_data as bits[W * (REGISTER_POP_READY as u32)],
        }
    } else {
        let head = flow_reg_fwd::State<W> { valid: state.pop_valid, data: state.pop_data };
        let (_, after) = flow_reg_fwd::transfer(head, valid, data, pop_ready);
        State<W, REGISTER_POP_READY> { pop_valid: after.valid, pop_data: after.data, ..state }
    };
    let output = Output<N, W> { push_ready, pop_valid: state.pop_valid, pop_data: state.pop_data };
    (output, next)
}
