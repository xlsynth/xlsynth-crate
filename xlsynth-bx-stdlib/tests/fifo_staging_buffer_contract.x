// SPDX-License-Identifier: Apache-2.0

import fifo_staging_buffer as stage;

/// Symbolic interface inputs for a five-entry FIFO.
struct Inputs {
    total: u3,
    bypass_valid: bool,
    bypass_data: u8,
    addr_ready: bool,
    data_valid: bool,
    data: u8,
    pop_ready: bool,
}

/// No reachability or RAM timing assumptions. Arbitrary changes to either
/// unaccepted payload must leave all after-state and every valid pop unchanged.
fn contract<L: u32, S: u32, R: bool, B: bool, I: bool>
    (state: stage::State<8, L, S, R>, x: Inputs, other_bypass: u8, other_ram: u8) -> bool {
    let (output, next) = stage::transfer<5, 8, L, S, B, R, I>(
        state, x.total, x.bypass_valid, x.bypass_data, x.addr_ready, x.data_valid, x.data,
        x.pop_ready);
    let issue = output.ram_rd_addr_valid && x.addr_ready;
    let bypass = output.bypass_ready && x.bypass_valid;
    let pop = output.pop_valid && x.pop_ready;
    let (alt, after) = stage::transfer<5, 8, L, S, B, R, I>(
        state, x.total, x.bypass_valid, if bypass { x.bypass_data } else { other_bypass },
        x.addr_ready, x.data_valid, if x.data_valid { x.data } else { other_ram }, x.pop_ready);
    let guarded = next == after && (alt.pop_valid == output.pop_valid) &&
                  (!output.pop_valid || output.pop_data == alt.pop_data);

    // Read/bypass eligibility is independent of both incoming handshakes.
    let (pending, _) = stage::transfer<5, 8, L, S, B, R, I>(
        state, x.total, false, other_bypass, false, x.data_valid, other_ram, x.pop_ready);
    let eligible = output.bypass_ready == pending.bypass_ready &&
                   output.ram_rd_addr_valid == pending.ram_rd_addr_valid &&
                   !(output.ram_rd_addr_valid && output.bypass_ready);
    let space = (state.staged_items as u32) < S || (x.pop_ready && (L == 0 || pending.pop_valid));
    let threshold = if I { S + (x.pop_ready as u32) } else { 1 };
    let can_bypass = B && (x.total as u32) < threshold;
    let reserved = if I { state.staged_items as u3 } else { 0 };
    let scheduling = output.bypass_ready == (space && can_bypass) &&
                     output.ram_rd_addr_valid == (space && !can_bypass && x.total > reserved);

    // A returned word already owns the slot reserved when the read was issued.
    let count = (state.staged_items as u32) + (issue as u32) + (bypass as u32) - (pop as u32);
    let occupancy = next.staged_items == (count as bits[stage::count_width(S)]) &&
                    output.pop_empty == state.pop_empty &&
                    next.pop_empty ==
                    (if issue || bypass || pop { next.staged_items == 0 } else { output.pop_empty });
    let reset = stage::reset_control(next);
    const N = S - (R as u32);
    let lanes_clear = if N == 0 {
        true
    } else if N == 1 {
        reset.mem_valid == 0 && !reset.buffer_bypass && reset.inflight == 0
    } else {
        reset.mem_valid == 0 && reset.rd_ptr == 1 && reset.wr_ptr == 1 && !reset.maybe_full &&
        reset.delay.valid == 0
    };
    let flush = lanes_clear && (!R || !reset.output_reg.valid) && reset.pop_empty &&
                reset.staged_items == 0 && reset.mem == next.mem &&
                reset.output_reg.data == next.output_reg.data &&
                reset.delay.data == next.delay.data;
    guarded && eligible && scheduling && occupancy && flush
}

#[quickcheck]
fn qc_stage_register(state: stage::State<8, 0, 1, true>, x: Inputs, a: u8, b: u8) -> bool {
    contract<0, 1, true, true, true>(state, x, a, b) &&
    contract<0, 1, true, false, false>(state, x, a, b)
}

#[quickcheck]
fn qc_stage_single(state: stage::State<8, 3, 2, true>, x: Inputs, a: u8, b: u8) -> bool {
    contract<3, 2, true, true, false>(state, x, a, b) &&
    contract<3, 2, true, false, true>(state, x, a, b)
}

#[quickcheck]
fn qc_stage_ring(state: stage::State<8, 2, 3, false>, x: Inputs, a: u8, b: u8) -> bool {
    contract<2, 3, false, true, true>(state, x, a, b) &&
    contract<2, 3, false, false, false>(state, x, a, b)
}

/// When all slots are reserved but the pop register is empty, the
/// returning word owns the register and the tail owns the shared lane.
#[quickcheck]
fn qc_stage_shared_lane(state: stage::State<8, 3, 3, true>, x: Inputs, a: u8, b: u8) -> bool {
    let (_, next) = stage::transfer<5, 8, 3, 3, true, true, false>(
        state, x.total, x.bypass_valid, x.bypass_data, x.addr_ready, x.data_valid, x.data,
        x.pop_ready);
    let shared = state.staged_items == 3 && !state.output_reg.valid;
    let preserved = next.mem == state.mem && next.mem_valid == state.mem_valid &&
                    next.output_reg.valid == x.data_valid &&
                    (!x.data_valid || (next.output_reg.data == x.data && next.maybe_full));
    contract<3, 3, true, true, false>(state, x, a, b) && (!shared || preserved)
}

/// Reserve a slot, then accept a bypass and the older RAM word together
/// while the consumer stalls. Both transfers must survive, in order.
fn simultaneous<R: bool>(older: u2, younger: u2) -> bool {
    let init = stage::fifo_staging_buffer_init<2, 1, 2, R>();
    let (read, reserved) =
        stage::transfer<3, 2, 1, 2, true, R, false>(init, 1, false, 0, true, false, 0, false);
    let (both, filled) = stage::transfer<3, 2, 1, 2, true, R, false>(
        reserved, 0, true, younger, true, true, older, false);
    let (first, left) =
        stage::transfer<3, 2, 1, 2, true, R, false>(filled, 0, false, 0, true, false, 0, true);
    let (second, empty) =
        stage::transfer<3, 2, 1, 2, true, R, false>(left, 0, false, 0, true, false, 0, true);
    read.ram_rd_addr_valid && both.bypass_ready && !both.pop_empty && first.pop_valid &&
    first.pop_data == older && second.pop_valid && second.pop_data == younger && empty.pop_empty
}

#[quickcheck(exhaustive)]
fn qc_stage_simultaneous(older: u2, younger: u2) -> bool {
    simultaneous<false>(older, younger) && simultaneous<true>(older, younger)
}
