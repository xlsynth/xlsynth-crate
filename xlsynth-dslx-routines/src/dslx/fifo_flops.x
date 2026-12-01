// SPDX-License-Identifier: Apache-2.0

/// State of the untiled flop FIFO. The pointers address a circular array of
/// unreset words. The push and pop interfaces each retain their count and flag.
pub struct State<D: u32, W: u32> {
    rd_addr: bits[ceillog2(D)],
    wr_addr: bits[ceillog2(D)],
    items: bits[ceillog2(D + 1)],
    slots: bits[ceillog2(D + 1)],
    empty: bool,
    full: bool,
    mem: bits[W][D],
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

/// Transition for Bedrock's br_fifo_flops with one RAM tile, zero RAM
/// pipeline stages, and unregistered pop outputs. D is at least two and W
/// is at least one. Returns the outputs for the before-state and the
/// after-state for the supplied inputs.
///
/// An empty bypassed transfer can leave without touching RAM. A stalled
/// empty bypass stores the accepted push. Full blocks a push even if a pop
/// is accepted. Reset restores the control state and keeps the RAM's ordinary
/// write enable active.
pub fn fifo_flops_step<D: u32, W: u32, BYPASS: bool = {true}>
    (state: State<D, W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (Output<D, W>, State<D, W>) {
    const_assert!(D >= 2 && W >= 1);
    type Count = bits[ceillog2(D + 1)];
    type Addr = bits[ceillog2(D)];
    let push_ready = !state.full;
    let bypass = BYPASS && state.empty;
    let pop_valid = !state.empty || (bypass && push_valid);
    let push = push_ready && push_valid;
    let pop = pop_ready && pop_valid;
    let write = push && !(bypass && pop_ready);
    let read = pop && !bypass;

    // Arbitrary before-states can have unused pointer encodings at
    // non-power-of-two depths. Invalid reads select word zero and invalid
    // writes hold the RAM. After reset both pointers stay in range.
    let rd_index = if (state.rd_addr as u32) < D { state.rd_addr } else { 0 };
    let pop_data = if bypass { push_data } else { state.mem[rd_index] };
    let mem = if write && (state.wr_addr as u32) < D {
        update(state.mem, state.wr_addr, push_data)
    } else {
        state.mem
    };
    let items_next = state.items + (push as Count) - (pop as Count);
    let slots_next = state.slots + (pop as Count) - (push as Count);
    let empty_next = items_next == 0;
    let full_next = slots_next == 0;
    let last = (D - 1) as Addr;
    let rd_addr = if rst {
        0
    } else if read {
        // Bedrock's read counter wraps the incremented value; the write
        // counter below reinitializes when its before-state equals last.
        let incremented = state.rd_addr + 1;
        if incremented > last { incremented - (D as Addr) } else { incremented }
    } else {
        state.rd_addr
    };
    let wr_addr = if rst {
        0
    } else if write {
        if state.wr_addr == last { 0 } else { state.wr_addr + 1 }
    } else {
        state.wr_addr
    };
    let output = Output<D, W> {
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
    };
    let next = State<D, W> {
        rd_addr,
        wr_addr,
        items: if rst {
            0
        } else if push || pop {
            items_next
        } else {
            state.items
        },
        slots: if rst {
            D as Count
        } else if push || pop {
            slots_next
        } else {
            state.slots
        },
        empty: rst || (if push || pop { empty_next } else { state.empty }),
        full: !rst && (if push || pop { full_next } else { state.full }),
        mem,
    };
    (output, next)
}
