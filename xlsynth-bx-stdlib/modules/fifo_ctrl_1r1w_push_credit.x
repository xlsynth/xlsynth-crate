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

/// Returns current outputs and proposed state. Each pop replenishes the
/// credit pool and can fund an immediate release. Each push needs a credit
/// delivered earlier. A full FIFO rejects a push even when it pops.
/// WITHHOLD=false requires credit_withhold_push to be zero.
///
/// On either reset the BX block gates pushes and stalls new releases. Pops,
/// read requests and payload updates remain live. BX empties the FIFO and
/// reloads the pool with an allocation of at most D. The external RAM must
/// discard pending reads and obey the fixed latency of fifo_ctrl_1r1w.
/// REGISTER_PUSH delays credit delivery by one cycle. BX fills in the
/// local reset indication with the same delay. The transfer leaves it low.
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

    let (ports, fifo) = fifo_ctrl_1r1w::transfer<D, W, RAM_DEPTH, LATENCY, BYPASS, REGISTER_POP>(
        state.fifo, push_valid, push_data, pop_ready, ram_rd_data_valid, ram_rd_data);
    let (credit, receiver) = credit_receiver::transfer<
        1, W, MAX_CREDIT, 1, 1, REGISTER_PUSH, WITHHOLD>(
        state.receiver, push_credit_stall, push_valid, [push_data], ports.pop_valid && pop_ready,
        credit_withhold_push);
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
