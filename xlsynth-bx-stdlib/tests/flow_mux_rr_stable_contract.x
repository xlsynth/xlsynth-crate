// SPDX-License-Identifier: Apache-2.0

import arb_rr_model as model;
import flow_mux_rr_stable as mux;
import std;

/// Compare one transition with a circular search feeding a FIFO. Start with
/// any legal cursor and occupancy, including arbitrary data in unused slots.
fn matches<N: u32, W: u32, REGISTER_POP_READY: bool>
    (previous: u32, count: u2, head: bits[W], tail: bits[W], valid: bits[N], data: bits[W][N],
     ready: bool) -> bool {
    const R = REGISTER_POP_READY as u32;
    const C = mux::cursor_width(N);
    let last = bits[N]:1 << (previous % N);
    let count = if count <= 1 + (REGISTER_POP_READY as u2) { count } else { 0 };
    let state = mux::State<N, W, REGISTER_POP_READY> {
        last_grant: last as bits[C],
        pop_valid: count != 0,
        pop_data: head,
        buffer_ready: (count < 2) as bits[R],
        skid_data: tail as bits[W * R],
    };
    let (ports, next) = mux::transfer<N, W, REGISTER_POP_READY>(state, valid, data, ready);

    // Only the forward mode can reuse a slot freed by this pop.
    let pop = count != 0 && ready;
    let kept = count - (pop as u2);
    let space = if REGISTER_POP_READY { count < 2 } else { kept == 0 };
    let push = space && valid != 0;
    let winner = model::winner(last, valid);
    let accepted = ports.push_ready & valid;
    let handshakes = ports.push_ready == (if space { model::eligible(last, valid) } else { 0 }) &&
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
    let stable = !ports.pop_valid || ready || (next.pop_valid && next.pop_data == ports.pop_data);

    // At most N - 1 positions precede a waiting lane. Every competing
    // admission shortens that distance, even when the head is stalled.
    let after = if push { winner } else { last };
    let cursor = next.last_grant == after as bits[C];
    for (i, ok): (u32, bool) in 0..N {
        let lost = push && valid[i+:u1] && !accepted[i+:u1];
        let distance = model::ahead(last, i);
        ok && distance < N && (!lost || model::ahead(after, i) < distance)
    }(handshakes && queue && stable && cursor)
}

#[quickcheck(exhaustive)]
fn qc_singleton(count: u2, head: u2, tail: u2, valid: bool, data: u2, ready: bool) -> bool {
    matches<1, 2, false>(0, count, head, tail, valid, [data], ready) &&
    matches<1, 2, true>(0, count, head, tail, valid, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three(last: u2, count: u2, head: u1, tail: u1, valid: u3, data: u1[3], ready: bool) -> bool {
    matches<3, 1, false>(last as u32, count, head, tail, valid, data, ready) &&
    matches<3, 1, true>(last as u32, count, head, tail, valid, data, ready)
}

#[quickcheck]
fn qc_five(last: u3, count: u2, head: u8, tail: u8, valid: u5, data: u8[5], ready: bool) -> bool {
    matches<5, 8, false>(last as u32, count, head, tail, valid, data, ready) &&
    matches<5, 8, true>(last as u32, count, head, tail, valid, data, ready)
}
