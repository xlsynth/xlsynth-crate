// SPDX-License-Identifier: Apache-2.0

import flow_arb_fixed as arb;
import flow_mux_core_stable as core;
import flow_mux_fixed as live;
import flow_mux_fixed_stable as stable;

/// Subtracting one flips every bit through the lowest set bit. Those
/// lanes, including idle lanes before the winner, are eligible for ready.
pub fn eligible<N: u32>(valid: bits[N]) -> bits[N] { valid ^ (valid - 1) }

/// Scan from high to low so the lowest valid lane overwrites every rival.
/// The singleton forwards its word even when idle.
pub fn offered_word<N: u32, W: u32>(valid: bits[N], data: bits[W][N]) -> bits[W] {
    for (i, word): (u32, bits[W]) in 0..N {
        let lane = N - 1 - i;
        if valid[lane+:u1] { data[lane] } else { word }
    }(if N == 1 { data[0] } else { bits[W]:0 })
}

/// Check the live offer even under backpressure. Several lanes can be
/// ready, but exactly one push must be accepted for each pop.
pub fn live_matches<N: u32, W: u32>
    (valid: bits[N], data: bits[W][N], ready: bool, control: arb::Output<N>,
     ports: live::Output<N, W>) -> bool {
    let accepted = valid & control.push_ready;
    let pop = ready && valid != 0;
    let one_or_none = (accepted & (accepted - 1)) == 0;
    control.push_ready == (if ready { eligible(valid) } else { 0 }) &&
    control.pop_valid_unstable == (valid != 0) && (accepted != 0) == pop && one_or_none &&
    ports.push_ready == control.push_ready && ports.pop_valid_unstable == control.pop_valid_unstable &&
    ports.pop_data_unstable == offered_word(valid, data)
}

#[quickcheck(exhaustive)]
fn qc_ready_independent_of_own_valid(valid: u5, ready: bool) -> bool {
    let base = arb::transfer(valid, ready);
    for (i, ok): (u32, bool) in 0..5 {
        let toggled = arb::transfer(valid ^ (u5:1 << i), ready);
        ok && base.push_ready[i+:u1] == toggled.push_ready[i+:u1]
    }(true)
}

/// Compare with a FIFO of admitted winners from any legal occupancy.
/// In registered-ready mode a full queue cannot reuse a slot on the pop edge.
fn stable_matches<N: u32, W: u32, REGISTER_POP_READY: bool>
    (count: u2, head: bits[W], tail: bits[W], valid: bits[N], data: bits[W][N], ready: bool)
    -> bool {
    const R = REGISTER_POP_READY as u32;
    let count = if count <= 1 + (REGISTER_POP_READY as u2) { count } else { 0 };
    let state = core::State<W, REGISTER_POP_READY> {
        pop_valid: count != 0,
        pop_data: head,
        buffer_ready: (count < 2) as bits[R],
        skid_data: tail as bits[W * R],
    };
    let (ports, next) = stable::transfer<N, W, REGISTER_POP_READY>(state, valid, data, ready);
    let pop = count != 0 && ready;
    let kept = count - (pop as u2);
    let space = if REGISTER_POP_READY { count < 2 } else { kept == 0 };
    let push = space && valid != 0;
    let size = kept + (push as u2);
    let word = offered_word(valid, data);
    let new_head = if pop && count == 2 {
        tail
    } else if push && kept == 0 {
        word
    } else {
        head
    };
    let new_tail = if push && kept == 1 { word } else { tail };
    ports.push_ready == (if space { eligible(valid) } else { 0 }) && ports.pop_valid == (count != 0) &&
    ports.pop_data == head && next.pop_valid == (size != 0) && next.pop_data == new_head &&
    next.buffer_ready == ((size < 2) as bits[R]) && next.skid_data == (new_tail as bits[W * R])
}

fn matches<N: u32, W: u32>
    (count: u2, head: bits[W], tail: bits[W], valid: bits[N], data: bits[W][N], ready: bool)
    -> bool {
    let control = arb::transfer(valid, ready);
    let (shared, grant) = arb::transfer_with_grant(valid, ready);
    let ports = live::transfer(valid, data, ready);
    shared == control && grant == (valid & eligible(valid)) &&
    live_matches(valid, data, ready, control, ports) &&
    stable_matches<N, W, false>(count, head, tail, valid, data, ready) &&
    stable_matches<N, W, true>(count, head, tail, valid, data, ready)
}

#[quickcheck(exhaustive)]
fn qc_singleton(count: u2, head: u2, tail: u2, valid: bool, data: u2, ready: bool) -> bool {
    matches(count, head, tail, valid, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three(count: u2, head: u1, tail: u1, valid: u3, data: u1[3], ready: bool) -> bool {
    matches(count, head, tail, valid, data, ready)
}

#[quickcheck]
fn qc_five(count: u2, head: u8, tail: u8, valid: u5, data: u8[5], ready: bool) -> bool {
    matches(count, head, tail, valid, data, ready)
}
