// SPDX-License-Identifier: Apache-2.0

import flow_reg_fwd;
import flow_reg_rev;

/// The downstream head is occupied when pop_valid is high. The upstream skid
/// slot holds the following word when push_ready is low.
pub struct State<W: u32> {
    push_ready: bool,
    skid_data: bits[W],
    pop_valid: bool,
    pop_data: bits[W],
}

/// The registered ready/valid interface and head payload before the transition.
pub struct Output<W: u32> { push_ready: bool, pop_valid: bool, pop_data: bits[W] }

/// Returns (outputs, state_after) for Bedrock's reverse stage feeding its forward stage.
/// All outputs come from the before-state. The first accepted word becomes visible
/// one cycle later. A stalled head can accept a second word into the skid slot.
/// Popping a full stage moves that second word to the head and reopens push_ready
/// for the following cycle. With one resident word, a push and pop can replace it
/// on the same transition.
///
/// Synchronous reset makes the after-state empty. Each payload register still
/// captures a word on its own transfer enable, including on a reset transition.
pub fn flow_reg_both_step<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (Output<W>, State<W>) {
    let internal_ready = flow_reg_fwd::push_ready(state.pop_valid, pop_ready);
    let rev = flow_reg_rev::State<W> { push_ready: state.push_ready, data: state.skid_data };
    let (transfer, rev_next) =
        flow_reg_rev::flow_reg_rev_step(rev, rst, push_valid, push_data, internal_ready);
    let fwd = flow_reg_fwd::State<W> { valid: state.pop_valid, data: state.pop_data };
    let (_, fwd_next) =
        flow_reg_fwd::flow_reg_fwd_step(fwd, rst, transfer.pop_valid, transfer.pop_data, pop_ready);
    let output = Output<W> {
        push_ready: state.push_ready,
        pop_valid: state.pop_valid,
        pop_data: state.pop_data,
    };
    let next = State<W> {
        push_ready: rev_next.push_ready,
        skid_data: rev_next.data,
        pop_valid: fwd_next.valid,
        pop_data: fwd_next.data,
    };
    (output, next)
}

/// Count accepted transfers and place the arriving word after any retained head.
/// Also exercise the unreachable encoding with an occupied skid slot and empty
/// head. Its only word moves to the head, and neither external transfer occurs.
fn matches_fifo<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool) -> bool {
    let (output, next) = flow_reg_both_step(state, rst, push_valid, push_data, pop_ready);
    let skid_valid = !state.push_ready;
    let count = (state.pop_valid as u2) + (skid_valid as u2);
    let popped = state.pop_valid && pop_ready;
    let pushed = state.push_ready && push_valid;
    let retained = count - (popped as u2);
    let next_count = if rst { 0 } else { retained + (pushed as u2) };
    let head = if skid_valid && (popped || !state.pop_valid) {
        state.skid_data
    } else if pushed && retained == 0 {
        push_data
    } else {
        state.pop_data
    };
    let tail = if pushed && retained == 1 { push_data } else { state.skid_data };
    output.push_ready == state.push_ready && output.pop_valid == state.pop_valid &&
    output.pop_data == state.pop_data && next.push_ready == (next_count < 2) &&
    next.pop_valid == (next_count != 0) && next.pop_data == head && next.skid_data == tail
}

#[quickcheck(exhaustive)]
fn qc_flow_reg_both_u2
    (state: State<2>, rst: bool, push_valid: bool, push_data: u2, pop_ready: bool) -> bool {
    matches_fifo(state, rst, push_valid, push_data, pop_ready)
}

#[quickcheck]
fn qc_flow_reg_both_u32
    (state: State<32>, rst: bool, push_valid: bool, push_data: u32, pop_ready: bool) -> bool {
    matches_fifo(state, rst, push_valid, push_data, pop_ready)
}
