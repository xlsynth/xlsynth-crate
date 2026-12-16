// SPDX-License-Identifier: Apache-2.0

import ram_flops;
import tracker_reorder_buffer_ctrl_1r1w as ctrl;

/// ID-indexed flop array and zero-latency controller with a two-entry response FIFO.
pub struct State<N: u32, W: u32, REGISTER_POP: bool> {
    ctrl: ctrl::State<N, W, 0, REGISTER_POP>,
    mem: bits[W][N],
}

/// Allocation offers an ID. The pop offer carries only the oldest response's data.
pub struct Output<ID_WIDTH: u32, W: u32> {
    alloc_valid: bool,
    alloc_entry_id: bits[ID_WIDTH],
    reordered_resp_pop_valid: bool,
    reordered_resp_pop_data: bits[W],
    resp_pending: bool,
}

/// Discard outstanding work while preserving payload updates, including array writes.
pub fn reset_control<N: u32, W: u32, REGISTER_POP: bool>
    (proposed: State<N, W, REGISTER_POP>) -> State<N, W, REGISTER_POP> {
    State<N, W, REGISTER_POP> { ctrl: ctrl::reset_control(proposed.ctrl), ..proposed }
}

/// Finish the controller's read_request using the addressed before-state
/// word. The read strobe also qualifies the response at zero latency.
pub fn transfer_with_read<N: u32, ID_WIDTH: u32, W: u32, REGISTER_POP: bool>
    (state: State<N, W, REGISTER_POP>, issue: bool, sender_credit: u2, alloc_ready: bool,
     push_valid: bool, push_id: bits[ID_WIDTH], push_data: bits[W], pop_ready: bool)
    -> (Output<ID_WIDTH, W>, State<N, W, REGISTER_POP>) {
    let (ram, mem) = ram_flops::transfer<N, W>(
        state.mem, push_valid, push_id as bits[ceillog2(N)], push_data, issue,
        state.ctrl.tracker.retire_id);
    let (ports, next) = ctrl::transfer_with_read<N, ID_WIDTH, W, 0, REGISTER_POP>(
        state.ctrl, issue, sender_credit, alloc_ready, push_valid, push_id, push_data, pop_ready,
        ram.rd_data, ram.rd_data_valid);
    let output = Output<ID_WIDTH, W> {
        alloc_valid: ports.alloc_valid,
        alloc_entry_id: ports.alloc_entry_id,
        reordered_resp_pop_valid: ports.reordered_resp_pop_valid,
        reordered_resp_pop_data: ports.reordered_resp_pop_data,
        resp_pending: ports.resp_pending,
    };
    (output, State<N, W, REGISTER_POP> { ctrl: next, mem })
}

/// Each valid push completes a previously allocated, unfinished ID.
/// A read frees the ID and moves its payload into the response FIFO or
/// directly to the consumer. Later writes to that ID cannot change the offer.
pub fn transfer<N: u32, ID_WIDTH: u32, W: u32, REGISTER_POP: bool = {false}>
    (state: State<N, W, REGISTER_POP>, alloc_ready: bool, push_valid: bool, push_id: bits[ID_WIDTH],
     push_data: bits[W], pop_ready: bool) -> (Output<ID_WIDTH, W>, State<N, W, REGISTER_POP>) {
    let (issue, balance) = ctrl::read_request(state.ctrl);
    transfer_with_read<N, ID_WIDTH, W, REGISTER_POP>(
        state, issue, balance, alloc_ready, push_valid, push_id, push_data, pop_ready)
}
