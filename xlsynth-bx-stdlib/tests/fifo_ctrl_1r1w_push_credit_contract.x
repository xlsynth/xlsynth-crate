// SPDX-License-Identifier: Apache-2.0

import std;
import fifo_ctrl_1r1w;
import fifo_ctrl_1r1w_push_credit as fifo;
import fifo_staging_buffer as stage;

type Direct = fifo::State<5, 8, 5, 0, false, 8>;
type Register = fifo::State<5, 8, 5, 0, true, 8>;
type SingleLane = fifo::State<5, 8, 5, 1, true, 8>;
type Ring = fifo::State<5, 8, 5, 2, false, 8>;
type RegisteredRing = fifo::State<5, 8, 5, 2, true, 8>;

/// Symbolic inputs for a five-entry FIFO with a wider credit counter.
struct Inputs {
    stall: bool,
    valid: bool,
    word: u8,
    ready: bool,
    withhold: u4,
    response: bool,
    data: u8,
}

fn step<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (state: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs)
    -> (fifo::Output<5, 8, 5, 8>, fifo::State<5, 8, 5, L, REG_POP, 8>) {
    fifo::transfer<5, 8, 5, L, B, REG_POP, 8, REG_PUSH, WITHHOLD>(
        state, x.stall, x.valid, x.word, x.ready, x.withhold, x.response, x.data)
}

/// Check both sides of the transfer with no assumptions on inputs or state.
fn transfers<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (state: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs) -> bool {
    let (ports, next) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(state, x);
    // A full FIFO cannot accept a push even if a pop releases credit now.
    let push = x.valid && !state.fifo.full;
    let pop = ports.pop_valid && x.ready;
    let items = state.fifo.items + (push as u3) - (pop as u3);
    let slots = state.fifo.slots + (pop as u3) - (push as u3);
    let occupancy = ports.items_next == items && ports.slots_next == slots &&
                    (!ports.ram_wr_valid || push) && ports.ram_wr_data == x.word &&
                    next.fifo.items == items && next.fifo.slots == slots;

    // Every pop returns one credit. Debit on release, even with delayed delivery.
    let count = state.receiver.credit_count;
    let pool = count + (pop as u4);
    let available = pool - (if x.withhold < pool { x.withhold } else { pool });
    let funded = if WITHHOLD { available != 0 } else { count != 0 || pop };
    let release = funded && !x.stall;
    let credits = ports.credit_count_push == count && ports.credit_available_push == available &&
                  next.receiver.credit_count == pool - (release as u4);
    let delivery = !ports.push_receiver_in_reset &&
                   ports.push_credit ==
                   (if REG_PUSH { state.receiver.push_credit } else { release }) &&
                   next.receiver.push_credit == (REG_PUSH && release);

    // Zero idle payloads and compare all observations and the entire after-state.
    // Direct reads use address-valid as their data guard.
    let live = if L == 0 && !REG_POP { ports.ram_rd_addr_valid } else { x.response };
    let idle_zeroed =
        Inputs { word: if x.valid { x.word } else { 0 }, data: if live { x.data } else { 0 }, ..x };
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
fn fifo_related<L: u32, B: bool, REG_POP: bool>
    (a: fifo_ctrl_1r1w::State<5, 8, 5, L, REG_POP>, b: fifo_ctrl_1r1w::State<5, 8, 5, L, REG_POP>)
    -> bool {
    let control = a.rd_addr == b.rd_addr && a.wr_addr == b.wr_addr && a.items == b.items &&
                  a.slots == b.slots && a.empty == b.empty && a.full == b.full;
    let u = a.stage;
    let v = b.stage;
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

/// Clearing control establishes the relation even for unrelated proposed FIFO
/// states. The BX invariant checks that either reset installs a common receiver
/// state from the live allocation, with no pending credit, and checks the reset indication.
fn reset_equivalence<L: u32, B: bool, REG_POP: bool, REG_PUSH: bool, WITHHOLD: bool>
    (a: fifo::State<5, 8, 5, L, REG_POP, 8>, b: fifo::State<5, 8, 5, L, REG_POP, 8>, x: Inputs)
    -> bool {
    let (oa, na) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(a, x);
    let (ob, nb) = step<L, B, REG_POP, REG_PUSH, WITHHOLD>(b, x);
    let before = a.receiver == b.receiver && fifo_related<L, B, REG_POP>(a.fifo, b.fifo);
    let after = na.receiver == nb.receiver && fifo_related<L, B, REG_POP>(na.fifo, nb.fifo);

    // BX can keep any proposed staging payload writes when it clears control.
    let cleared_a = fifo_ctrl_1r1w::reset_control(a.fifo);
    let cleared_b = fifo_ctrl_1r1w::reset_control(b.fifo);
    let establishes = fifo_related<L, B, REG_POP>(cleared_a, cleared_b);

    // A bypass ring uses a delayed pointer to store a RAM response.
    // The valid history records which reads are still pending.
    const RESERVES_LANES = B && stage::lanes(L + 1, REG_POP) >= 2;
    const TAPS = stage::delay_stages(L);
    let reads = a.fifo.stage.delay.valid;
    let expected = (reads ++ oa.ram_rd_addr_valid) as bits[TAPS];
    let history = !RESERVES_LANES ||
                  (na.fifo.stage.delay.valid == expected && cleared_a.stage.delay.valid == 0);
    let legal = !RESERVES_LANES || !x.response || reads[(TAPS - 1)+:bool];

    // Compare current outputs even on a flush with an unsolicited response.
    // Only retaining the proposed state requires a correctly timed response.
    let observed = fifo::Output<5, 8, 5, 8> {
        pop_data: if ob.pop_valid { ob.pop_data } else { oa.pop_data },
        ..ob
    };
    let preserves = !before || (oa == observed && (!legal || after));
    history && establishes && preserves && (!x.stall || !na.receiver.push_credit)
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
