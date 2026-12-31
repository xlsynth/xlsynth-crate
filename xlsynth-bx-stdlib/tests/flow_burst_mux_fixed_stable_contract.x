// SPDX-License-Identifier: Apache-2.0

import flow_burst_mux_fixed_stable as mux;
import flow_mux_core_stable as core;
import flow_mux_fixed_contract as model;

/// Encode a FIFO of packed (last, data) beats. Even empty slots have
/// arbitrary contents, which must persist until the next enabled write.
fn queue<P: u32, REGISTER_POP_READY: bool>
    (count: u2, head: bits[P], tail: bits[P]) -> core::State<P, REGISTER_POP_READY> {
    const R = REGISTER_POP_READY as u32;
    core::State<P, REGISTER_POP_READY> {
        pop_valid: count != 0,
        pop_data: head,
        buffer_ready: (count < 2) as bits[R],
        skid_data: tail as bits[P * R],
    }
}

/// The outstanding burst and the queued beats are independent: a last
/// beat may still be buffered when a different lane starts the next burst.
fn matches<N: u32, W: u32, REGISTER_POP_READY: bool>
    (hold: bits[N], count: u2, head: bits[W + 1], tail: bits[W + 1], valid: bits[N], last: bits[N],
     data: bits[W][N], ready: bool) -> bool {
    let count = if count <= 1 + (REGISTER_POP_READY as u2) { count } else { 0 };
    let buffer = queue<{W + 1}, REGISTER_POP_READY>(count, head, tail);
    let state = mux::State<N, W, REGISTER_POP_READY> { hold, buffer };
    let (ports, next) = mux::transfer<N, W, REGISTER_POP_READY>(state, valid, last, data, ready);

    let pop = count != 0 && ready;
    let kept = count - (pop as u2);
    let space = if REGISTER_POP_READY { count < 2 } else { kept == 0 };
    let owner = if hold != 0 { hold } else { valid & model::eligible(valid) };
    let push = space && (owner & valid) != 0;
    let word = ((owner & last) != 0) ++ model::offered_word(owner, data);
    let after = if push { owner & !last } else { hold };

    let size = kept + (push as u2);
    let new_head = if pop && count == 2 {
        tail
    } else if push && kept == 0 {
        word
    } else {
        head
    };
    let new_tail = if push && kept == 1 { word } else { tail };
    ports.push_ready == (if space { owner } else { 0 }) && next.hold == after &&
    ports.pop_valid == (count != 0) && (ports.pop_last ++ ports.pop_data) == head &&
    next.buffer == queue<{W + 1}, REGISTER_POP_READY>(size, new_head, new_tail)
}

#[quickcheck(exhaustive)]
fn qc_singleton
    (busy: bool, count: u2, head: u2, tail: u2, valid: bool, last: bool, data: bool, ready: bool)
    -> bool {
    matches<1, 1, false>(busy, count, head, tail, valid, last, [data], ready) &&
    matches<1, 1, true>(busy, count, head, tail, valid, last, [data], ready)
}

// An index outside the lane range represents an empty hold.
#[quickcheck(exhaustive)]
fn qc_three
    (index: u2, count: u2, head: u2, tail: u2, valid: u3, last: u3, data: u1[3], ready: bool)
    -> bool {
    let hold = u3:1 << index;
    matches<3, 1, false>(hold, count, head, tail, valid, last, data, ready) &&
    matches<3, 1, true>(hold, count, head, tail, valid, last, data, ready)
}

#[quickcheck]
fn qc_five
    (index: u3, count: u2, head: u9, tail: u9, valid: u5, last: u5, data: u8[5], ready: bool)
    -> bool {
    let hold = u5:1 << index;
    matches<5, 8, false>(hold, count, head, tail, valid, last, data, ready) &&
    matches<5, 8, true>(hold, count, head, tail, valid, last, data, ready)
}
