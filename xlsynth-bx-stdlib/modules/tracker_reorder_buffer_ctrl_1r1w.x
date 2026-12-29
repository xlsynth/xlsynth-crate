// SPDX-License-Identifier: Apache-2.0

import credit_receiver;
import credit_sender;
import delay;
import fifo_flops;
import fifo_flops_push_credit;
import tracker_reorder;
import tracker_sequence;

/// Live IDs, read credits, the last L read strobes (newest at bit zero)
/// and the response FIFO. The ID-indexed RAM belongs to the caller.
pub struct State<N: u32, W: u32, L: u32, REGISTER_POP: bool> {
    tracker: tracker_reorder::State<N>,
    sender_credit: bits[ceillog2(L + 3)],
    reads: bits[L],
    fifo: fifo_flops_push_credit::State<{L + 2}, W, {fifo_flops::ram_depth(
        L + 2, true, REGISTER_POP)}, REGISTER_POP, {L + 2}>,
}

/// Reordered responses carry only data. Both RAM addresses use the minimum ID width.
pub struct Output<N: u32, ID_WIDTH: u32, W: u32> {
    alloc_valid: bool,
    alloc_entry_id: bits[ID_WIDTH],
    reordered_resp_pop_valid: bool,
    reordered_resp_pop_data: bits[W],
    resp_pending: bool,
    ram_wr_addr: bits[ceillog2(N)],
    ram_wr_valid: bool,
    ram_wr_data: bits[W],
    ram_rd_addr: bits[ceillog2(N)],
    ram_rd_addr_valid: bool,
}

/// Clear control and restore the receiver's L + 2 credits. Preserve enabled
/// updates to the FIFO's unreset flop array and optional pop payload.
pub fn reset_control<N: u32, W: u32, L: u32, REGISTER_POP: bool>
    (proposed: State<N, W, L, REGISTER_POP>) -> State<N, W, L, REGISTER_POP> {
    const D = L + 2;
    let seq = tracker_sequence::State<N> { next_id: 0, free_count: N as bits[ceillog2(N + 1)] };
    let receiver = credit_receiver::State<D, 1> {
        credit_count: D as bits[ceillog2(D + 1)],
        push_credit: false,
    };
    let fifo = fifo_flops_push_credit::State {
        fifo: fifo_flops::reset_control(proposed.fifo.fifo),
        receiver,
    };
    State<N, W, L, REGISTER_POP> {
        tracker: tracker_reorder::State<N> { seq, retire_id: 0, pending: 0 },
        sender_credit: 0,
        reads: 0,
        fifo,
    }
}

/// Decide whether to read state.tracker.retire_id and compute the new
/// sender balance. A credit released on the previous step is spendable now.
/// Neither the current RAM response nor the consumer's readiness affects issue.
pub fn read_request<N: u32, W: u32, L: u32, REGISTER_POP: bool>
    (state: State<N, W, L, REGISTER_POP>) -> (bool, bits[ceillog2(L + 3)]) {
    const D = L + 2;
    let sender = credit_sender::State<1, D> { credit_count: state.sender_credit, lowest_prio: 1 };
    let complete = tracker_reorder::head_complete(state.tracker);
    let (admission, next) = credit_sender::transfer<1, D, 1, false>(
        sender, complete, state.fifo.receiver.push_credit, 0);
    (complete && admission.push_ready, next.credit_count)
}

/// Finish a step using the issue decision and balance from read_request.
/// The clocked block can inhibit reads independently of writes and pops.
pub fn transfer_with_read<N: u32, ID_WIDTH: u32, W: u32, L: u32, REGISTER_POP: bool>
    (state: State<N, W, L, REGISTER_POP>, issue: bool, sender_credit: bits[ceillog2(L + 3)],
     alloc_ready: bool, push_valid: bool, push_id: bits[ID_WIDTH], push_data: bits[W],
     pop_ready: bool, ram_rd_data: bits[W], ram_rd_data_valid: bool)
    -> (Output<N, ID_WIDTH, W>, State<N, W, L, REGISTER_POP>) {
    const D = L + 2;
    let (ids, tracker) = tracker_reorder::transfer<N, ID_WIDTH>(
        state.tracker, alloc_ready, push_valid, push_id, issue);
    let (queue, fifo) = fifo_flops_push_credit::transfer<D, W, true, D, true, REGISTER_POP, false>(
        state.fifo, false, ram_rd_data_valid, ram_rd_data, pop_ready, 0);
    let (pipe, reads) = delay::transfer<1, L>(state.reads, issue);
    let ports = Output<N, ID_WIDTH, W> {
        alloc_valid: ids.alloc_valid,
        alloc_entry_id: ids.alloc_entry_id,
        reordered_resp_pop_valid: queue.pop_valid,
        reordered_resp_pop_data: queue.pop_data,
        resp_pending: ids.allocated_entry_count != 0 || pipe.out_stages != 0 || queue.pop_valid,
        ram_wr_addr: push_id as bits[ceillog2(N)],
        ram_wr_valid: push_valid,
        ram_wr_data: push_data,
        ram_rd_addr: state.tracker.retire_id,
        ram_rd_addr_valid: issue,
    };
    (ports, State<N, W, L, REGISTER_POP> { tracker, sender_credit, reads, fifo })
}

/// Accept a response for a previously allocated, unfinished ID. Retire the
/// oldest completed ID on RAM read issue. The RAM must return the word sampled
/// at issue exactly L steps later, even if the ID has since been reused.
pub fn transfer<N: u32, ID_WIDTH: u32, W: u32, L: u32 = {0}, REGISTER_POP: bool = {false}>
    (state: State<N, W, L, REGISTER_POP>, alloc_ready: bool, push_valid: bool,
     push_id: bits[ID_WIDTH], push_data: bits[W], pop_ready: bool, ram_rd_data: bits[W],
     ram_rd_data_valid: bool) -> (Output<N, ID_WIDTH, W>, State<N, W, L, REGISTER_POP>) {
    let (issue, sender_credit) = read_request(state);
    transfer_with_read<N, ID_WIDTH, W, L, REGISTER_POP>(
        state, issue, sender_credit, alloc_ready, push_valid, push_id, push_data, pop_ready,
        ram_rd_data, ram_rd_data_valid)
}
