// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as model;
import flow_mux_lru_stable as mux;
import std;

/// Start with any permutation of ranks and any queue that fits. The payload
/// bits are arbitrary even in empty slots. Pop the old head before appending
/// the accepted word, but decide admission from the pre-pop count in skid mode.
fn matches<N: u32, W: u32, REGISTER_POP_READY: bool>
    (rank: bits[model::width(N)][N], count: u2, head: bits[W], tail: bits[W], valid: bits[N],
     data: bits[W][N], ready: bool) -> bool {
    const R = REGISTER_POP_READY as u32;
    let rank = if model::valid(rank) { rank } else { model::initial<N>() };
    let count = if count <= 1 + (REGISTER_POP_READY as u2) { count } else { 0 };
    let state = mux::State<N, W, REGISTER_POP_READY> {
        priority: model::pairs(rank),
        pop_valid: count != 0,
        pop_data: head,
        buffer_ready: (count < 2) as bits[R],
        skid_data: tail as bits[W * R],
    };
    let (ports, next) = mux::transfer<N, W, REGISTER_POP_READY>(state, valid, data, ready);
    let pop = count != 0 && ready;
    let kept = count - (pop as u2);
    let space = if REGISTER_POP_READY { count < 2 } else { kept == 0 };
    let push = space && valid != 0;
    let (winner, after) = model::step(rank, push, valid);
    let accepted = valid & ports.push_ready;
    let handshakes = ports.push_ready == (if space { model::eligible<N>(rank, valid) } else { 0 }) &&
                     accepted == (if push { winner } else { 0 }) &&
                     std::popcount(accepted) == push as bits[N];

    let word = one_hot_sel(winner, data);
    let size = kept + (push as u2);
    let new_head = if pop && count == 2 {
        tail
    } else if push && kept == 0 {
        word
    } else {
        head
    };
    let new_tail = if push && kept == 1 { word } else { tail };
    let queue = ports.pop_valid == (count != 0) && ports.pop_data == head &&
                next.pop_valid == (size != 0) && next.pop_data == new_head &&
                next.buffer_ready == ((size < 2) as bits[R]) &&
                next.skid_data == (new_tail as bits[W * R]);

    // Every competing admission promotes a waiting lane. Stalls and
    // request gaps cannot lower its rank, which is bounded above by N - 1.
    let order = model::valid(after) && next.priority == model::pairs(after);
    for (i, ok): (u32, bool) in 0..N {
        let progress = if accepted[i+:u1] {
            after[i] == 0
        } else if push && valid[i+:u1] {
            after[i] > rank[i]
        } else {
            after[i] >= rank[i]
        };
        ok && progress
    }(handshakes && queue && order)
}

#[quickcheck(exhaustive)]
fn qc_singleton(count: u2, head: u2, tail: u2, valid: bool, data: u2, ready: bool) -> bool {
    matches<1, 2, false>([0], count, head, tail, valid, [data], ready) &&
    matches<1, 2, true>([0], count, head, tail, valid, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_two(rank: u2[2], count: u2, head: u1, tail: u1, valid: u2, data: u1[2], ready: bool) -> bool {
    matches<2, 1, false>(rank, count, head, tail, valid, data, ready) &&
    matches<2, 1, true>(rank, count, head, tail, valid, data, ready)
}

#[quickcheck]
fn qc_five
    (rank: u3[5], count: u2, head: u8, tail: u8, valid: u5, data: u8[5], ready: bool) -> bool {
    matches<5, 8, false>(rank, count, head, tail, valid, data, ready) &&
    matches<5, 8, true>(rank, count, head, tail, valid, data, ready)
}

/// A stall holds the head even with arbitrary priority bits. An incoming
/// word can change the skid slot, but cannot preempt the word on the port.
fn holds_head<REGISTER_POP_READY: bool>
    (state: mux::State<3, 8, REGISTER_POP_READY>, valid: u3, data: u8[3]) -> bool {
    let (ports, next) = mux::transfer<3, 8, REGISTER_POP_READY>(state, valid, data, false);
    !state.pop_valid ||
    (ports.pop_valid && ports.pop_data == state.pop_data && next.pop_valid &&
    next.pop_data == state.pop_data)
}

#[quickcheck]
fn qc_stalled_head
    (fwd: mux::State<3, 8, false>, both: mux::State<3, 8, true>, valid: u3, data: u8[3]) -> bool {
    holds_head<false>(fwd, valid, data) && holds_head<true>(both, valid, data)
}
