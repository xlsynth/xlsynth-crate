// SPDX-License-Identifier: Apache-2.0

import arb_rr_model;
import flow_burst_mux_fixed_stable as fixed;
import flow_burst_mux_rr_stable as rr;
import flow_mux_core_stable as core;
import flow_mux_fixed_contract as model;
import flow_mux_rr_stable;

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
fn matches<N: u32, W: u32, REGISTER_POP_READY: bool, ROUND_ROBIN: bool>
    (cursor: bits[N], busy: bool, count: u2, head: bits[W + 1], tail: bits[W + 1], valid: bits[N],
     last: bits[N], data: bits[W][N], ready: bool) -> bool {
    const C = flow_mux_rr_stable::cursor_width(N);
    let hold = if busy { cursor } else { bits[N]:0 };
    let count = if count <= 1 + (REGISTER_POP_READY as u2) { count } else { 0 };
    let buffer = queue<{W + 1}, REGISTER_POP_READY>(count, head, tail);
    let (ports, next) = const if ROUND_ROBIN {
        let state =
            rr::State<N, W, REGISTER_POP_READY> { last_grant: cursor as bits[C], hold, buffer };
        rr::transfer<N, W, REGISTER_POP_READY>(state, valid, last, data, ready)
    } else {
        let state = fixed::State<N, W, REGISTER_POP_READY> { hold, buffer };
        fixed::transfer<N, W, REGISTER_POP_READY>(state, valid, last, data, ready)
    };

    let pop = count != 0 && ready;
    let kept = count - (pop as u2);
    let space = if REGISTER_POP_READY { count < 2 } else { kept == 0 };
    let owner = if busy {
        hold
    } else if ROUND_ROBIN {
        arb_rr_model::winner(cursor, valid)
    } else {
        valid & model::eligible(valid)
    };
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
    let order = const if ROUND_ROBIN {
        let previous = if push && !busy { owner } else { cursor };
        next.last_grant == previous as bits[C]
    } else {
        true
    };
    order && ports.push_ready == (if space { owner } else { 0 }) && next.hold == after &&
    ports.pop_valid == (count != 0) && (ports.pop_last ++ ports.pop_data) == head &&
    next.buffer == queue<{W + 1}, REGISTER_POP_READY>(size, new_head, new_tail)
}

fn both_policies<N: u32, W: u32, REGISTER_POP_READY: bool>
    (cursor: bits[N], busy: bool, count: u2, head: bits[W + 1], tail: bits[W + 1], valid: bits[N],
     last: bits[N], data: bits[W][N], ready: bool) -> bool {
    matches<N, W, REGISTER_POP_READY, false>(
        cursor, busy, count, head, tail, valid, last, data, ready) &&
    matches<N, W, REGISTER_POP_READY, true>(
        cursor, busy, count, head, tail, valid, last, data, ready)
}

#[quickcheck(exhaustive)]
fn qc_singleton
    (busy: bool, count: u2, head: u2, tail: u2, valid: bool, last: bool, data: bool, ready: bool)
    -> bool {
    both_policies<1, 1, false>(true, busy, count, head, tail, valid, last, [data], ready) &&
    both_policies<1, 1, true>(true, busy, count, head, tail, valid, last, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three
    (index: u2, busy: bool, count: u2, head: u2, tail: u2, valid: u3, last: u3, data: u1[3],
     ready: bool) -> bool {
    let cursor = u3:1 << (index % 3);
    both_policies<3, 1, false>(cursor, busy, count, head, tail, valid, last, data, ready) &&
    both_policies<3, 1, true>(cursor, busy, count, head, tail, valid, last, data, ready)
}

#[quickcheck]
fn qc_five
    (index: u3, busy: bool, count: u2, head: u9, tail: u9, valid: u5, last: u5, data: u8[5],
     ready: bool) -> bool {
    let cursor = u5:1 << (index % 5);
    both_policies<5, 8, false>(cursor, busy, count, head, tail, valid, last, data, ready) &&
    both_policies<5, 8, true>(cursor, busy, count, head, tail, valid, last, data, ready)
}
