// SPDX-License-Identifier: Apache-2.0

import std;
import fifo_ctrl_1r1w_push_credit as fifo;
import fifo_staging_buffer as stage;

type Direct = fifo::State<5, 8, 5, 0, false, 8>;
type Register = fifo::State<5, 8, 5, 0, true, 8>;
type SingleLane = fifo::State<5, 8, 5, 1, true, 8>;
type Ring = fifo::State<5, 8, 5, 2, false, 8>;
type RegisteredRing = fifo::State<5, 8, 5, 2, true, 8>;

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

fn step<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (state: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs)
    -> (fifo::Output<5, 8, 5, 8>, fifo::State<5, 8, 5, L, REG_POP, 8>) {
    fifo::fifo_ctrl_1r1w_push_credit_step<5, 8, 5, L, B, REG_POP, 8, REG_PUSH, WITHHOLD>(
        state, x.rst, x.sender_reset, x.stall, x.valid, x.word, x.ready, x.initial, x.withhold,
        x.response, x.data)
}

/// Check both sides of the transfer with no assumptions on inputs or state.
fn transfers<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (state: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs) -> bool {
    let (ports, next) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(state, x);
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
    let idle_zeroed = Inputs {
        word: if x.valid && !reset { x.word } else { 0 },
        data: if live { x.data } else { 0 },
        ..x
    };
    let (other, after) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(state, idle_zeroed);
    let observed = fifo::Output<5, 8, 5, 8> {
        pop_data: if other.pop_valid { other.pop_data } else { ports.pop_data },
        ram_wr_data: if other.ram_wr_valid { other.ram_wr_data } else { ports.ram_wr_data },
        ..other
    };
    occupancy && credits && delivery && next == after && ports == observed
}

#[quickcheck]
fn qc_direct(state: Direct, x: Inputs) -> bool {
    transfers<0, true, false, false, true>(state, x) &&
    transfers<0, false, false, true, false>(state, x)
}

#[quickcheck]
fn qc_registered_pop(state: SingleLane, x: Inputs) -> bool {
    transfers<1, true, true, true, true>(state, x) &&
    transfers<1, false, true, false, false>(state, x)
}

#[quickcheck]
fn qc_ring(state: Ring, x: Inputs) -> bool {
    transfers<2, true, false, true, false>(state, x) &&
    transfers<2, false, false, false, true>(state, x)
}

/// Equal active controls and live payloads suffice for identical future observations.
/// Unused fields and payloads whose valid bits have cleared can differ after reset.
fn related<L: u32, B: bool, REG_POP: bool>
    (a: fifo::State<5, 8, 5, L, REG_POP, 8>, b: fifo::State<5, 8, 5, L, REG_POP, 8>) -> bool {
    let control = a.receiver == b.receiver && a.fifo.rd_addr == b.fifo.rd_addr &&
                  a.fifo.wr_addr == b.fifo.wr_addr && a.fifo.items == b.fifo.items &&
                  a.fifo.slots == b.fifo.slots && a.fifo.empty == b.fifo.empty &&
                  a.fifo.full == b.fifo.full;
    let u = a.fifo.stage;
    let v = b.fifo.stage;
    let count = u.staged_items == v.staged_items && u.pop_empty == v.pop_empty;
    let pop = !REG_POP ||
              (u.output_reg.valid == v.output_reg.valid &&
              (!u.output_reg.valid || u.output_reg.data == v.output_reg.data));
    const N = stage::lanes(L + 1, REG_POP);
    let buffer = if L == 0 {
        true
    } else if N == 1 {
        u.inflight == v.inflight && u.buffer_bypass == v.buffer_bypass &&
        u.mem_valid == v.mem_valid && (u.mem_valid == 0 || u.mem == v.mem)
    } else {
        let rd = u.rd_ptr;
        let wr = u.wr_ptr;
        let pointers = std::popcount(rd) == 1 && std::popcount(wr) == 1 && rd == v.rd_ptr &&
                       wr == v.wr_ptr && u.maybe_full == v.maybe_full;
        // With bypass, read reservations carry a lane pointer until the response arrives.
        let pending = for (i, ok): (u32, bool) in 0..L {
            ok &&
            (!u.delay.valid[i+:bool] ||
            u.delay.data[(i * N)+:bits[N]] == v.delay.data[(i * N)+:bits[N]])
        }(u.delay.valid == v.delay.valid);
        // Without bypass, the filled lanes form the circular interval [rd, wr).
        let words = for (i, ok): (u32, bool) in 0..N {
            let lane = bits[N]:1 << i;
            let live = if B {
                u.mem_valid[i+:bool]
            } else if rd == wr {
                u.maybe_full
            } else if rd < wr {
                rd <= lane && lane < wr
            } else {
                rd <= lane || lane < wr
            };
            ok && (!live || u.mem[i] == v.mem[i])
        }(true);
        pointers && words && (!B || (pending && u.mem_valid == v.mem_valid))
    };
    control && ((L == 0 && !REG_POP) || (count && pop && buffer))
}

/// Either reset establishes the relation from two independent arbitrary states.
/// Thereafter each step preserves it and agrees on every port except invalid pop data.
fn reset_equivalence<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (a: fifo::State<5, 8, 5, L, REG_POP, 8>, b: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs)
    -> bool {
    let (oa, na) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(a, x);
    let (ob, nb) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(b, x);
    let reset = x.rst || x.sender_reset;
    let after = related<L, B, REG_POP>(na, nb);

    // A bypass ring may use a delayed pointer only for a read issued L cycles ago.
    // Reset flushes outstanding requests and needs no timing assumption.
    const RESERVES_LANES = B && stage::lanes(L + 1, REG_POP) >= 2;
    const TAPS = stage::delay_stages(L);
    let reads = a.fifo.stage.delay.valid;
    let expected = if reset { 0 } else { (reads ++ oa.ram_rd_addr_valid) as bits[TAPS] };
    let history = !RESERVES_LANES || na.fifo.stage.delay.valid == expected;
    let due = reads[(TAPS - 1)+:bool];
    let legal = reset || !RESERVES_LANES || !x.response || due;
    let observed = fifo::Output<5, 8, 5, 8> {
        pop_data: if ob.pop_valid { ob.pop_data } else { oa.pop_data },
        ..ob
    };
    let establishes = !reset || after;
    let preserves = !related<L, B, REG_POP>(a, b) || !legal || (after && oa == observed);
    history && establishes && preserves
}

#[quickcheck]
fn qc_reset_direct(a: Direct, b: Direct, x: Inputs) -> bool {
    reset_equivalence<0, true, false, true, true>(a, b, x) &&
    reset_equivalence<0, false, false, false, false>(a, b, x)
}

#[quickcheck]
fn qc_reset_register(a: Register, b: Register, x: Inputs) -> bool {
    reset_equivalence<0, true, true, true, true>(a, b, x) &&
    reset_equivalence<0, false, true, false, false>(a, b, x)
}

#[quickcheck]
fn qc_reset_single(a: SingleLane, b: SingleLane, x: Inputs) -> bool {
    reset_equivalence<1, true, true, true, true>(a, b, x) &&
    reset_equivalence<1, false, true, false, false>(a, b, x)
}

#[quickcheck]
fn qc_reset_ring(a: Ring, b: Ring, x: Inputs) -> bool {
    reset_equivalence<2, true, false, true, true>(a, b, x) &&
    reset_equivalence<2, false, false, false, false>(a, b, x)
}

#[quickcheck]
fn qc_reset_registered_ring(a: RegisteredRing, b: RegisteredRing, x: Inputs) -> bool {
    reset_equivalence<2, true, true, true, true>(a, b, x) &&
    reset_equivalence<2, false, true, false, false>(a, b, x)
}
