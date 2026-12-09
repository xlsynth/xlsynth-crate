// SPDX-License-Identifier: Apache-2.0

import delay_valid;
import flow_reg_fwd;
import mux_onehot;

/// Reserve one representable lane even when the pop register is the whole buffer.
pub fn lanes(s: u32, register_pop: bool) -> u32 {
    if s <= 1 { 1 } else { s - (register_pop as u32) }
}

pub fn count_width(s: u32) -> u32 { if s == 0 { 1 } else { ceillog2(s + 1) } }

pub fn delay_stages(latency: u32) -> u32 { if latency == 0 { 1 } else { latency } }

pub fn inflight_width(s: u32, latency: u32) -> u32 {
    count_width(if s < latency { s } else { latency })
}

/// Staged items include reserved slots for outstanding reads and the optional
/// pop register. The internal flop array uses one-hot pointers when it has
/// multiple lanes. Single-lane mode uses mem_valid, buffer_bypass and inflight.
/// Fields unused by a specialization have no effect on its outputs.
pub struct State<W: u32, LATENCY: u32, S: u32, REGISTER_POP: bool> {
    staged_items: bits[count_width(S)],
    pop_empty: bool,
    rd_ptr: bits[lanes(S, REGISTER_POP)],
    wr_ptr: bits[lanes(S, REGISTER_POP)],
    maybe_full: bool,
    mem: bits[W][lanes(S, REGISTER_POP)],
    mem_valid: bits[lanes(S, REGISTER_POP)],
    delay: delay_valid::State<{lanes(S, REGISTER_POP)}, {delay_stages(LATENCY)}>,
    buffer_bypass: bool,
    inflight: bits[inflight_width(S, LATENCY)],
    output_reg: flow_reg_fwd::State<W>,
}

/// An outstanding read clears pop_empty even before its word can pop.
pub struct Output<W: u32> {
    bypass_ready: bool,
    ram_rd_addr_valid: bool,
    pop_valid: bool,
    pop_data: bits[W],
    pop_empty: bool,
}

/// Empty state with representative zero values for unreset payloads.
pub fn fifo_staging_buffer_init<W: u32, LATENCY: u32, S: u32, REGISTER_POP: bool>
    () -> State<W, LATENCY, S, REGISTER_POP> {
    State<W, LATENCY, S, REGISTER_POP> {
        pop_empty: true,
        rd_ptr: 1,
        wr_ptr: 1,
        ..zero!<State<W, LATENCY, S, REGISTER_POP>>()
    }
}

/// Resets the controls used by this configuration after the normal transition.
/// Payloads keep their enabled updates and fields for absent registers pass through.
pub fn reset_control<W: u32, LATENCY: u32, S: u32, REGISTER_POP: bool>
    (proposed: State<W, LATENCY, S, REGISTER_POP>) -> State<W, LATENCY, S, REGISTER_POP> {
    const N = S - (REGISTER_POP as u32);
    type Buffer = State<W, LATENCY, S, REGISTER_POP>;
    let output_reg = if REGISTER_POP {
        flow_reg_fwd::State<W> { valid: false, ..proposed.output_reg }
    } else {
        proposed.output_reg
    };
    let next = Buffer { staged_items: 0, pop_empty: true, output_reg, ..proposed };
    if N == 0 {
        next
    } else if N == 1 {
        Buffer { mem_valid: 0, buffer_bypass: false, inflight: 0, ..next }
    } else {
        let delay = delay_valid::State { valid: 0, ..proposed.delay };
        Buffer { rd_ptr: 1, wr_ptr: 1, maybe_full: false, mem_valid: 0, delay, ..next }
    }
}

fn advance<N: u32>(ptr: bits[N], step: bool) -> bits[N] {
    if step { (ptr << 1) | (ptr >> (N - 1)) } else { ptr }
}

/// Computes the staging ports and proposed next state before any control reset.
pub fn transfer
    <D: u32, W: u32, LATENCY: u32, S: u32, BYPASS: bool, REGISTER_POP: bool,
     INCLUSIVE: bool = {true}>
    (state: State<W, LATENCY, S, REGISTER_POP>, total_items: bits[ceillog2(D + 1)],
     bypass_valid: bool, bypass_data: bits[W], ram_rd_addr_ready: bool, ram_rd_data_valid: bool,
     ram_rd_data: bits[W], pop_ready: bool) -> (Output<W>, State<W, LATENCY, S, REGISTER_POP>) {
    const_assert!(D > S && W >= 1 && S >= 1 && S <= LATENCY + 1);
    const N = S - (REGISTER_POP as u32);
    type Count = bits[count_width(S)];
    type LaneMask = bits[lanes(S, REGISTER_POP)];
    type Buffer = State<W, LATENCY, S, REGISTER_POP>;

    // A younger bypassed word must wait for a pending read. In a ring,
    // mem_valid distinguishes a filled lane from an outstanding reservation.
    let waiting = BYPASS && state.inflight != 0;
    let blocked = waiting && state.buffer_bypass;
    let ring_empty = state.rd_ptr == state.wr_ptr && !state.maybe_full;

    // S reservations can wrap around N = S - 1 lanes while the pop
    // register is still empty. The oldest read is then pending and will
    // go straight to that register. Any word at rd_ptr belongs to the tail.
    const CAN_WRAP_BEFORE_RESPONSE = BYPASS && REGISTER_POP && N >= 2 && S <= LATENCY;
    let head_shares_lane =
        CAN_WRAP_BEFORE_RESPONSE && !state.output_reg.valid && state.staged_items == S as Count;
    let (head_valid, can_forward_bypass) = if N == 0 {
        (false, true)
    } else if N == 1 {
        (state.mem_valid != 0 && !blocked, !waiting)
    } else if BYPASS {
        (!head_shares_lane && (state.mem_valid & state.rd_ptr) != 0, ring_empty)
    } else {
        (!ring_empty, false)
    };
    let available = head_valid || ram_rd_data_valid;
    let ready = if REGISTER_POP {
        flow_reg_fwd::push_ready(state.output_reg.valid, pop_ready)
    } else {
        pop_ready
    };

    // Exclude the incoming bypass from the space calculation so bypass_ready
    // has no combinational dependence on bypass_valid.
    let existing = if REGISTER_POP { state.output_reg.valid } else { available };
    let space = (state.staged_items as u32) < S || (pop_ready && (LATENCY == 0 || existing));
    let total = total_items as u32;
    let can_bypass = if INCLUSIVE { total < S || (total == S && pop_ready) } else { total == 0 };
    let bypass_ready = BYPASS && space && can_bypass;
    let unstaged = if INCLUSIVE { total > (state.staged_items as u32) } else { total != 0 };
    let ram_rd_addr_valid = space && unstaged && !bypass_ready;
    let issue = ram_rd_addr_valid && ram_rd_addr_ready;
    let bypass = bypass_ready && bypass_valid;

    let input_data = if BYPASS && !ram_rd_data_valid { bypass_data } else { ram_rd_data };
    let valid = available || (bypass && can_forward_bypass);
    let data =
        if head_valid { mux_onehot::mux_onehot(state.rd_ptr, state.mem) } else { input_data };
    let (pop_valid, pop_data, output_reg) = if REGISTER_POP {
        let (_, next) = flow_reg_fwd::transfer(state.output_reg, valid, data, pop_ready);
        (state.output_reg.valid, state.output_reg.data, next)
    } else {
        (valid, data, state.output_reg)
    };

    let add = issue || bypass;
    let pop = pop_valid && pop_ready;
    let count = state.staged_items + (add as Count) - (pop as Count);
    let next = Buffer {
        staged_items: count,
        pop_empty: if add || pop { count == 0 } else { state.pop_empty },
        output_reg,
        ..state
    };
    let next = if N == 0 {
        next
    } else if N == 1 {
        // Forward an older response and save the bypass when both arrive.
        type Inflight = bits[inflight_width(S, LATENCY)];
        let filled = state.mem_valid != 0;
        let incoming = bypass || ram_rd_data_valid;
        let release = ready && !blocked;
        let keep = if filled {
            incoming || !release
        } else {
            (incoming && !ready) || (bypass && waiting)
        };
        let store = keep && (!filled || release);
        let word = if ready && !filled { bypass_data } else { input_data };
        Buffer {
            mem: if store { update(state.mem, u32:0, word) } else { state.mem },
            mem_valid: keep as LaneMask,
            buffer_bypass: if store { bypass } else { state.buffer_bypass },
            inflight: state.inflight + (issue as Inflight) - (ram_rd_data_valid as Inflight),
            ..next
        }
    } else {
        // With bypass, allocate on issue and delay the allocation pointer
        // alongside the RAM read. Two distinct lanes can be filled together.
        // Without bypass, allocate only if the response needs buffering.
        let (delayed, delay) = delay_valid::transfer(state.delay, issue, state.wr_ptr);
        let save_bypass = bypass && !(ring_empty && ready);
        let save_response = ram_rd_data_valid && (head_valid || !ready);
        let allocate = if BYPASS { issue || save_bypass } else { save_response };
        let consume = ready && (head_valid || (BYPASS && ram_rd_data_valid));
        let response_ptr = if BYPASS { delayed.out_data } else { state.wr_ptr };
        let responses = if save_response { response_ptr } else { 0 };
        let bypasses = if save_bypass { state.wr_ptr } else { 0 };

        // Advancing past the pending head preserves the tail in its
        // lane. All N lanes remain reserved when the pointers meet.
        let consumed = if consume && !head_shares_lane { state.rd_ptr } else { 0 };
        let maybe_full =
            if allocate == consume { state.maybe_full } else { allocate || head_shares_lane };
        let mem = for (i, mem): (u32, bits[W][lanes(S, REGISTER_POP)]) in 0..N {
            let word = if bypasses[i+:u1] {
                bypass_data
            } else if responses[i+:u1] {
                ram_rd_data
            } else {
                state.mem[i]
            };
            update(mem, i, word)
        }(state.mem);
        Buffer {
            mem,
            mem_valid: (state.mem_valid & !consumed) | responses | bypasses,
            rd_ptr: advance(state.rd_ptr, consume),
            wr_ptr: advance(state.wr_ptr, allocate),
            maybe_full,
            delay,
            ..next
        }
    };
    let output = Output<W> {
        bypass_ready,
        ram_rd_addr_valid,
        pop_valid,
        pop_data,
        pop_empty: state.pop_empty,
    };
    (output, next)
}

/// Transition for Bedrock's br_fifo_staging_buffer. S counts all staging
/// slots, including the optional pop register. INCLUSIVE selects whether
/// total_items also counts staged words. The RAM must return each accepted
/// read exactly LATENCY cycles later and discard pending reads on reset.
/// Bypass inputs need only be held for the cycle in which they are accepted.
/// Reset clears the control state while payloads retain their write enables.
pub fn fifo_staging_buffer_step
    <D: u32, W: u32, LATENCY: u32, S: u32, BYPASS: bool, REGISTER_POP: bool,
     INCLUSIVE: bool = {true}>
    (state: State<W, LATENCY, S, REGISTER_POP>, rst: bool, total_items: bits[ceillog2(D + 1)],
     bypass_valid: bool, bypass_data: bits[W], ram_rd_addr_ready: bool, ram_rd_data_valid: bool,
     ram_rd_data: bits[W], pop_ready: bool) -> (Output<W>, State<W, LATENCY, S, REGISTER_POP>) {
    let (output, proposed) = transfer<D, W, LATENCY, S, BYPASS, REGISTER_POP, INCLUSIVE>(
        state, total_items, bypass_valid, bypass_data, ram_rd_addr_ready, ram_rd_data_valid,
        ram_rd_data, pop_ready);
    (output, if rst { reset_control(proposed) } else { proposed })
}
