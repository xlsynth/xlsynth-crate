// SPDX-License-Identifier: Apache-2.0

import fifo_ctrl_1r1w as fifo;

/// With bypass, the registered head takes the place of one backing row.
pub fn ram_depth(d: u32, bypass: bool, register_pop: bool) -> u32 {
    if bypass && register_pop { d - 1 } else { d }
}

/// Control and optional pop stage, plus an unreset circular flop array.
pub struct State<D: u32, W: u32, R: u32, REGISTER_POP: bool> {
    ctrl: fifo::State<D, W, R, 0, REGISTER_POP>,
    mem: bits[W][R],
}

/// Ready/valid interfaces and current and projected status. The projections
/// count this cycle's accepted transfers even when rst is asserted.
pub struct Output<D: u32, W: u32> {
    push_ready: bool,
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
}

/// Empty the queue while preserving all enabled payload writes.
pub fn reset_control<D: u32, W: u32, R: u32, REGISTER_POP: bool>
    (proposed: State<D, W, R, REGISTER_POP>) -> State<D, W, R, REGISTER_POP> {
    State<D, W, R, REGISTER_POP> { ctrl: fifo::reset_control(proposed.ctrl), ..proposed }
}

/// Compute interface outputs and proposed state for an untiled br_fifo_flops
/// with zero RAM latency. Full blocks a push even on a pop. Bypass skips
/// the array on an empty push when the consumer or pop register can take it.
/// REGISTER_POP adds one cycle of latency without changing the capacity D.
pub fn transfer
    <D: u32, W: u32, BYPASS: bool = {true}, REGISTER_POP: bool = {false},
     R: u32 = {ram_depth(D, BYPASS, REGISTER_POP)}>
    (state: State<D, W, R, REGISTER_POP>, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (Output<D, W>, State<D, W, R, REGISTER_POP>) {
    const_assert!(D >= 2 && W >= 1 && R == ram_depth(D, BYPASS, REGISTER_POP));

    // At zero latency the read request is independent of the response.
    // Obtain it first, then return the addressed before-state word in the
    // same transfer. Only the second call supplies next state.
    let (request, _) = fifo::transfer<D, W, R, 0, BYPASS, REGISTER_POP>(
        state.ctrl, push_valid, push_data, pop_ready, false, 0);
    let addr = request.ram_rd_addr;
    // Unused read encodings select row zero. Unused writes leave every row intact.
    let index = if (addr as u32) < R { addr } else { 0 };
    let (ports, ctrl) = fifo::transfer<D, W, R, 0, BYPASS, REGISTER_POP>(
        state.ctrl, push_valid, push_data, pop_ready, request.ram_rd_addr_valid, state.mem[index]);
    let mem = if ports.ram_wr_valid && (ports.ram_wr_addr as u32) < R {
        update(state.mem, ports.ram_wr_addr, ports.ram_wr_data)
    } else {
        state.mem
    };
    let output = Output<D, W> {
        push_ready: ports.push_ready,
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
    };
    (output, State<D, W, R, REGISTER_POP> { ctrl, mem })
}
