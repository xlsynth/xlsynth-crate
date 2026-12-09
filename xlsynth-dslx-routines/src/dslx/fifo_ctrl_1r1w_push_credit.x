// SPDX-License-Identifier: Apache-2.0

import credit_receiver;
import fifo_ctrl_1r1w;
import ram_addr_decoder;

/// FIFO control and staging, plus the pool of unissued push credits.
/// The backing RAM and its response pipeline belong to the caller.
pub struct State<D: u32, W: u32, RAM_DEPTH: u32, LATENCY: u32, REGISTER_POP: bool, MAX_CREDIT: u32> {
    fifo: fifo_ctrl_1r1w::State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP>,
    receiver: credit_receiver::State<MAX_CREDIT, 1>,
}

/// push_credit delivers one credit to the sender. pop_valid and ram_wr_valid
/// qualify the payloads on the pop and external RAM write interfaces.
pub struct Output<D: u32, W: u32, RAM_DEPTH: u32, MAX_CREDIT: u32> {
    push_receiver_in_reset: bool,
    push_credit: bool,
    pop_valid: bool,
    pop_data: bits[W],
    full: bool,
    full_next: bool,
    slots: bits[ceillog2(D + 1)],
    slots_next: bits[ceillog2(D + 1)],
    empty: bool,
    empty_next: bool,
    items: bits[ceillog2(D + 1)],
    items_next: bits[ceillog2(D + 1)],
    credit_count_push: bits[credit_receiver::credit_width(MAX_CREDIT)],
    credit_available_push: bits[credit_receiver::credit_width(MAX_CREDIT)],
    ram_wr_valid: bool,
    ram_wr_addr: bits[ram_addr_decoder::addr_width(RAM_DEPTH)],
    ram_wr_data: bits[W],
    ram_rd_addr_valid: bool,
    ram_rd_addr: bits[ram_addr_decoder::addr_width(RAM_DEPTH)],
}

/// Normal transfer. The caller gates pushes and stalls new credit releases
/// when flushing. Pops, RAM reads and payload updates still run.
pub fn transfer
    <D: u32, W: u32, RAM_DEPTH: u32 = {D}, LATENCY: u32 = {0}, BYPASS: bool = {true},
     REGISTER_POP: bool = {false}, MAX_CREDIT: u32 = {D}, REGISTER_PUSH: bool = {false},
     WITHHOLD: bool = {true}>
    (state: State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT>, push_credit_stall: bool,
     push_valid: bool, push_data: bits[W], pop_ready: bool,
     credit_withhold_push: bits[credit_receiver::credit_width(MAX_CREDIT)], ram_rd_data_valid: bool,
     ram_rd_data: bits[W])
    -> (
        Output<D, W, RAM_DEPTH, MAX_CREDIT>,
        State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT>
    ) {
    const_assert!(MAX_CREDIT >= D);

    let (ports, fifo) = fifo_ctrl_1r1w::fifo_ctrl_1r1w_step<
        D, W, RAM_DEPTH, LATENCY, BYPASS, REGISTER_POP>(
        state.fifo, false, push_valid, push_data, pop_ready, ram_rd_data_valid, ram_rd_data);
    let (credit, receiver) = credit_receiver::credit_receiver_step<
        1, W, MAX_CREDIT, 1, 1, REGISTER_PUSH, WITHHOLD>(
        state.receiver, false, false, push_credit_stall, push_valid, [push_data],
        ports.pop_valid && pop_ready, 0, credit_withhold_push);
    let output = Output<D, W, RAM_DEPTH, MAX_CREDIT> {
        push_receiver_in_reset: credit.push_receiver_in_reset,
        push_credit: credit.push_credit,
        pop_valid: ports.pop_valid,
        pop_data: ports.pop_data,
        full: ports.full,
        full_next: ports.full_next,
        slots: ports.slots,
        slots_next: ports.slots_next,
        empty: ports.empty,
        empty_next: ports.empty_next,
        items: ports.items,
        items_next: ports.items_next,
        credit_count_push: credit.credit_count,
        credit_available_push: credit.credit_available,
        ram_wr_valid: ports.ram_wr_valid,
        ram_wr_addr: ports.ram_wr_addr,
        ram_wr_data: ports.ram_wr_data,
        ram_rd_addr_valid: ports.ram_rd_addr_valid,
        ram_rd_addr: ports.ram_rd_addr,
    };
    (output, State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT> { fifo, receiver })
}

/// Empty the FIFO and reload the credit pool, keeping the proposed payloads.
pub fn reset_control
    <D: u32, W: u32, RAM_DEPTH: u32, LATENCY: u32, REGISTER_POP: bool, MAX_CREDIT: u32>
    (proposed: State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT>,
     initial: bits[credit_receiver::credit_width(MAX_CREDIT)], receiver_in_reset: bool)
    -> State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT> {
    State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT> {
        fifo: fifo_ctrl_1r1w::reset_control(proposed.fifo),
        receiver: credit_receiver::State<MAX_CREDIT, 1> {
            credit_count: initial,
            push_credit: false,
            push_receiver_in_reset: receiver_in_reset,
        },
    }
}

/// Transition for Bedrock's br_fifo_ctrl_1r1w_push_credit. Returns the outputs
/// for the before-state and inputs, then the after-state. Each pop returns one
/// credit to the receiver, which can release it immediately. The sender must
/// have a previously delivered credit to push. A full FIFO rejects a push
/// even when it pops. A credit stall stops new releases only.
///
/// Either reset gates off pushes, empties the FIFO and reloads the credit pool.
/// Current pops and read requests remain live. The RAM must flush pending reads
/// on either reset and obey the fixed-latency contract of fifo_ctrl_1r1w.
/// REGISTER_PUSH delays credit delivery and the local reset indication by one
/// cycle. The initial allocation must fit D even if MAX_CREDIT is larger.
/// WITHHOLD=false requires credit_withhold_push to be zero.
pub fn fifo_ctrl_1r1w_push_credit_step
    <D: u32, W: u32, RAM_DEPTH: u32 = {D}, LATENCY: u32 = {0}, BYPASS: bool = {true},
     REGISTER_POP: bool = {false}, MAX_CREDIT: u32 = {D}, REGISTER_PUSH: bool = {false},
     WITHHOLD: bool = {true}>
    (state: State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT>, rst: bool,
     push_sender_in_reset: bool, push_credit_stall: bool, push_valid: bool, push_data: bits[W],
     pop_ready: bool, credit_initial_push: bits[credit_receiver::credit_width(MAX_CREDIT)],
     credit_withhold_push: bits[credit_receiver::credit_width(MAX_CREDIT)], ram_rd_data_valid: bool,
     ram_rd_data: bits[W])
    -> (
        Output<D, W, RAM_DEPTH, MAX_CREDIT>,
        State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP, MAX_CREDIT>
    ) {
    let flush = rst || push_sender_in_reset;
    let (ports, proposed) = transfer<
        D, W, RAM_DEPTH, LATENCY, BYPASS, REGISTER_POP, MAX_CREDIT, REGISTER_PUSH, WITHHOLD>(
        state, push_credit_stall || flush, push_valid && !flush, push_data, pop_ready,
        credit_withhold_push, ram_rd_data_valid, ram_rd_data);
    let output = Output<D, W, RAM_DEPTH, MAX_CREDIT> {
        push_receiver_in_reset: if REGISTER_PUSH { ports.push_receiver_in_reset } else { rst },
        ..ports
    };
    let next = if flush {
        reset_control(proposed, credit_initial_push, REGISTER_PUSH && rst)
    } else {
        proposed
    };
    (output, next)
}
