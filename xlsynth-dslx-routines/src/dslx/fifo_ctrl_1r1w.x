// SPDX-License-Identifier: Apache-2.0

import fifo_staging_buffer;
import ram_addr_decoder;

/// External RAM ring pointers, FIFO status and pop-side staging. The unstaged
/// path ignores stage. The backing RAM and its read pipeline belong to the caller.
pub struct State<D: u32, W: u32, RAM_DEPTH: u32, LATENCY: u32, REGISTER_POP: bool> {
    rd_addr: bits[ram_addr_decoder::addr_width(RAM_DEPTH)],
    wr_addr: bits[ram_addr_decoder::addr_width(RAM_DEPTH)],
    items: bits[ceillog2(D + 1)],
    slots: bits[ceillog2(D + 1)],
    empty: bool,
    full: bool,
    stage: fifo_staging_buffer::State<W, LATENCY, {LATENCY + 1}, REGISTER_POP>,
}

/// Current and projected FIFO status, handshakes and external 1R1W requests.
/// The projections count this cycle's transfers even when reset is asserted.
pub struct Output<D: u32, W: u32, RAM_DEPTH: u32> {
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
    ram_wr_valid: bool,
    ram_wr_addr: bits[ram_addr_decoder::addr_width(RAM_DEPTH)],
    ram_wr_data: bits[W],
    ram_rd_addr_valid: bool,
    ram_rd_addr: bits[ram_addr_decoder::addr_width(RAM_DEPTH)],
}

/// Empties the proposed FIFO after-state, preserving enabled staging payload
/// updates and all fields of the unused stage in the unstaged configuration.
pub fn reset_control<D: u32, W: u32, RAM_DEPTH: u32, LATENCY: u32, REGISTER_POP: bool>
    (proposed: State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP>)
    -> State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP> {
    let stage = if LATENCY != 0 || REGISTER_POP {
        fifo_staging_buffer::reset_control(proposed.stage)
    } else {
        proposed.stage
    };
    State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP> {
        rd_addr: 0,
        wr_addr: 0,
        items: 0,
        slots: D as bits[ceillog2(D + 1)],
        empty: true,
        full: false,
        stage,
    }
}

/// Computes the FIFO ports and proposed next state before any control reset.
pub fn transfer
    <D: u32, W: u32, RAM_DEPTH: u32 = {D}, LATENCY: u32 = {0}, BYPASS: bool = {true},
     REGISTER_POP: bool = {false}>
    (state: State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP>, push_valid: bool, push_data: bits[W],
     pop_ready: bool, ram_rd_data_valid: bool, ram_rd_data: bits[W])
    -> (Output<D, W, RAM_DEPTH>, State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP>) {
    const STAGED = LATENCY != 0 || REGISTER_POP;
    const S = LATENCY + 1;
    const MIN_RAM = if STAGED && BYPASS { D - S } else { D };
    const_assert!(D >= 2 && W >= 1 && D > S && RAM_DEPTH >= MIN_RAM);
    type Count = bits[ceillog2(D + 1)];
    type Addr = bits[ram_addr_decoder::addr_width(RAM_DEPTH)];

    let (pop_valid, pop_data, bypass_ready, ram_rd_addr_valid, stage) = if STAGED {
        let (ports, next) = fifo_staging_buffer::transfer<D, W, LATENCY, S, BYPASS, REGISTER_POP>(
            state.stage, state.items, BYPASS && push_valid, if BYPASS { push_data } else { 0 },
            true, ram_rd_data_valid, ram_rd_data, pop_ready);
        (ports.pop_valid, ports.pop_data, ports.bypass_ready, ports.ram_rd_addr_valid, next)
    } else {
        // A stalled head is reread until popped. An empty push that cannot
        // cut through to a ready consumer goes into the backing RAM.
        let bypass = BYPASS && state.empty;
        let valid = !state.empty || (bypass && push_valid);
        let data = if bypass { push_data } else { ram_rd_data };
        (valid, data, bypass && pop_ready, !state.empty, state.stage)
    };

    let push_ready = !state.full;
    let push = push_ready && push_valid;
    let pop = pop_valid && pop_ready;
    let ram_wr_valid = push && !bypass_ready;
    let advance_rd = ram_rd_addr_valid && (STAGED || pop_ready);
    let ram_rd_addr = if RAM_DEPTH == 1 { 0 } else { state.rd_addr };
    let ram_wr_addr = if RAM_DEPTH == 1 { 0 } else { state.wr_addr };
    let last = (RAM_DEPTH - 1) as Addr;

    // Bedrock wraps the incremented read address and checks the current
    // write address. The distinction matters for unused pointer encodings.
    let rd_addr = if RAM_DEPTH == 1 {
        0
    } else if advance_rd {
        let incremented = ram_rd_addr + 1;
        if incremented > last { incremented - (RAM_DEPTH as Addr) } else { incremented }
    } else {
        ram_rd_addr
    };
    let wr_addr = if RAM_DEPTH == 1 {
        0
    } else if ram_wr_valid {
        if ram_wr_addr == last { 0 } else { ram_wr_addr + 1 }
    } else {
        ram_wr_addr
    };

    let items_next = state.items + (push as Count) - (pop as Count);
    let slots_next = state.slots + (pop as Count) - (push as Count);
    let empty_next = items_next == 0;
    let full_next = slots_next == 0;
    let output = Output<D, W, RAM_DEPTH> {
        push_ready,
        pop_valid,
        pop_data,
        full: state.full,
        full_next,
        slots: state.slots,
        slots_next,
        empty: state.empty,
        empty_next,
        items: state.items,
        items_next,
        ram_wr_valid,
        ram_wr_addr,
        ram_wr_data: push_data,
        ram_rd_addr_valid,
        ram_rd_addr,
    };
    let next = State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP> {
        rd_addr,
        wr_addr,
        items: items_next,
        slots: slots_next,
        empty: if push || pop { empty_next } else { state.empty },
        full: if push || pop { full_next } else { state.full },
        stage,
    };
    (output, next)
}

/// Transition for Bedrock's single-clock br_fifo_ctrl_1r1w. Returns the
/// outputs for the before-state and inputs, then the after-state.
///
/// The RAM accepts every request. A read samples the addressed word on
/// issue, sees writes from the preceding cycle and returns exactly LATENCY
/// cycles later. Reset flushes pending responses and empties the FIFO.
/// It leaves the RAM write interface and staging payload enables active.
///
/// Full blocks a push even on a pop. With bypass, a push into an empty
/// FIFO reaches pop in REGISTER_POP cycles. Without bypass it takes
/// 1 + LATENCY + REGISTER_POP cycles. In that case !empty can precede pop_valid.
pub fn fifo_ctrl_1r1w_step
    <D: u32, W: u32, RAM_DEPTH: u32 = {D}, LATENCY: u32 = {0}, BYPASS: bool = {true},
     REGISTER_POP: bool = {false}>
    (state: State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP>, rst: bool, push_valid: bool,
     push_data: bits[W], pop_ready: bool, ram_rd_data_valid: bool, ram_rd_data: bits[W])
    -> (Output<D, W, RAM_DEPTH>, State<D, W, RAM_DEPTH, LATENCY, REGISTER_POP>) {
    let (output, proposed) = transfer<D, W, RAM_DEPTH, LATENCY, BYPASS, REGISTER_POP>(
        state, push_valid, push_data, pop_ready, ram_rd_data_valid, ram_rd_data);
    (output, if rst { reset_control(proposed) } else { proposed })
}
