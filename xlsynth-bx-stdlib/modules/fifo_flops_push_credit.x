// SPDX-License-Identifier: Apache-2.0

import credit_receiver;
import fifo_flops;

/// One unreset flop array, FIFO control and the receiver's credit pool.
pub struct State<D: u32, W: u32, R: u32, REGISTER_POP: bool, MAX_CREDIT: u32> {
    fifo: fifo_flops::State<D, W, R, REGISTER_POP>,
    receiver: credit_receiver::State<MAX_CREDIT, 1>,
}

/// Credit/valid push, ready/valid pop and current and projected FIFO status.
pub struct Output<D: u32, W: u32, MAX_CREDIT: u32> {
    push_receiver_in_reset: bool,
    push_credit: bool,
    pop_valid: bool,
    pop_data: bits[W],
    full: bool,
    full_next: bool,
    slots: bits[ceillog2(D + 1)],
    slots_next: bits[ceillog2(D + 1)],
    credit_count_push: bits[credit_receiver::credit_width(MAX_CREDIT)],
    credit_available_push: bits[credit_receiver::credit_width(MAX_CREDIT)],
    empty: bool,
    empty_next: bool,
    items: bits[ceillog2(D + 1)],
    items_next: bits[ceillog2(D + 1)],
}

/// Compute the outputs and proposed state for a single-tile FIFO with zero
/// RAM latency. Each push spends a previously delivered credit. Each pop
/// returns one to the pool, where it can fund a new release immediately.
/// Stall and withholding limit releases, leaving funded pushes unaffected.
/// BX supplies the local reset indication, which is false here.
pub fn transfer
    <D: u32, W: u32, BYPASS: bool = {true}, MAX_CREDIT: u32 = {D}, REGISTER_PUSH: bool = {false},
     REGISTER_POP: bool = {false}, WITHHOLD: bool = {true},
     R: u32 = {fifo_flops::ram_depth(D, BYPASS, REGISTER_POP)}>
    (state: State<D, W, R, REGISTER_POP, MAX_CREDIT>, push_credit_stall: bool, push_valid: bool,
     push_data: bits[W], pop_ready: bool,
     credit_withhold_push: bits[credit_receiver::credit_width(MAX_CREDIT)])
    -> (Output<D, W, MAX_CREDIT>, State<D, W, R, REGISTER_POP, MAX_CREDIT>) {
    const_assert!(MAX_CREDIT >= D);
    let (queue, fifo) = fifo_flops::transfer<D, W, BYPASS, REGISTER_POP, R>(
        state.fifo, push_valid, push_data, pop_ready);
    let (credit, receiver) = credit_receiver::transfer<
        1, W, MAX_CREDIT, 1, 1, REGISTER_PUSH, WITHHOLD>(
        state.receiver, push_credit_stall, push_valid, [push_data], queue.pop_valid && pop_ready,
        credit_withhold_push);
    let ports = Output<D, W, MAX_CREDIT> {
        push_receiver_in_reset: credit.push_receiver_in_reset,
        push_credit: credit.push_credit,
        pop_valid: queue.pop_valid,
        pop_data: queue.pop_data,
        full: queue.full,
        full_next: queue.full_next,
        slots: queue.slots,
        slots_next: queue.slots_next,
        credit_count_push: credit.credit_count,
        credit_available_push: credit.credit_available,
        empty: queue.empty,
        empty_next: queue.empty_next,
        items: queue.items,
        items_next: queue.items_next,
    };
    (ports, State<D, W, R, REGISTER_POP, MAX_CREDIT> { fifo, receiver })
}
