// SPDX-License-Identifier: Apache-2.0

import fifo_ctrl_1r1w_push_credit as fifo;

/// Symbolic inputs for a five-entry FIFO with a wider credit counter.
struct Inputs {
    rst: bool,
    sender_reset: bool,
    stall: bool,
    valid: bool,
    word: u8,
    ready: bool,
    initial: u4,
    withhold: u4,
    response: bool,
    data: u8,
}

/// Check both sides of the transfer with no assumptions on inputs or state.
fn transfers<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (state: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs) -> bool {
    let (ports, next) = fifo::fifo_ctrl_1r1w_push_credit_step<
        5, 8, 5, L, B, REG_POP, 8, REG_PUSH, WITHHOLD>(
        state, x.rst, x.sender_reset, x.stall, x.valid, x.word, x.ready, x.initial, x.withhold,
        x.response, x.data);
    let reset = x.rst || x.sender_reset;
    // A full FIFO cannot accept a push even if a pop releases credit now.
    let push = x.valid && !reset && !state.fifo.full;
    let pop = ports.pop_valid && x.ready;
    let items = state.fifo.items + (push as u3) - (pop as u3);
    let slots = state.fifo.slots + (pop as u3) - (push as u3);
    let occupancy = ports.items_next == items && ports.slots_next == slots &&
                    (!ports.ram_wr_valid || push) && ports.ram_wr_data == x.word &&
                    next.fifo.items == (if reset { 0 } else { items }) &&
                    next.fifo.slots == (if reset { 5 } else { slots });

    // Every pop returns one credit. Debit on release, even with delayed delivery.
    let count = state.receiver.credit_count;
    let pool = count + (pop as u4);
    let available = pool - (if x.withhold < pool { x.withhold } else { pool });
    let funded = if WITHHOLD { available != 0 } else { count != 0 || pop };
    let release = funded && !reset && !x.stall;
    let credits = ports.credit_count_push == count && ports.credit_available_push == available &&
                  next.receiver.credit_count ==
                  (if reset { x.initial } else { pool - (release as u4) });
    let delivery = if REG_PUSH {
        ports.push_credit == state.receiver.push_credit &&
        ports.push_receiver_in_reset == state.receiver.push_receiver_in_reset &&
        next.receiver.push_credit == release && next.receiver.push_receiver_in_reset == x.rst
    } else {
        ports.push_credit == release && ports.push_receiver_in_reset == x.rst
    };

    // Zero idle payloads and compare all observations and the entire after-state.
    // Direct reads use address-valid as their data guard.
    let live = if L == 0 && !REG_POP { ports.ram_rd_addr_valid } else { x.response };
    let (other, after) = fifo::fifo_ctrl_1r1w_push_credit_step<
        5, 8, 5, L, B, REG_POP, 8, REG_PUSH, WITHHOLD>(
        state, x.rst, x.sender_reset, x.stall, x.valid, if x.valid && !reset { x.word } else { 0 },
        x.ready, x.initial, x.withhold, x.response, if live { x.data } else { 0 });
    let observed = fifo::Output<5, 8, 5, 8> {
        pop_data: if other.pop_valid { other.pop_data } else { ports.pop_data },
        ram_wr_data: if other.ram_wr_valid { other.ram_wr_data } else { ports.ram_wr_data },
        ..other
    };
    occupancy && credits && delivery && next == after && ports == observed
}

#[quickcheck]
fn qc_direct(state: fifo::State<5, 8, 5, 0, false, 8>, x: Inputs) -> bool {
    transfers<0, true, false, false, true>(state, x) &&
    transfers<0, false, false, true, false>(state, x)
}

#[quickcheck]
fn qc_registered_pop(state: fifo::State<5, 8, 5, 1, true, 8>, x: Inputs) -> bool {
    transfers<1, true, true, true, true>(state, x) &&
    transfers<1, false, true, false, false>(state, x)
}

#[quickcheck]
fn qc_ring(state: fifo::State<5, 8, 5, 2, false, 8>, x: Inputs) -> bool {
    transfers<2, true, false, true, false>(state, x) &&
    transfers<2, false, false, false, true>(state, x)
}
