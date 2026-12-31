// SPDX-License-Identifier: Apache-2.0

import arb_lru_model;
import arb_rr_model;
import flow_burst_mux_fixed_stable as fixed;
import flow_burst_mux_lru_stable as lru;
import flow_burst_mux_rr_stable as rr;
import flow_mux_core_stable as core;
import flow_mux_fixed_contract as model;
import flow_mux_rr_stable;

enum Policy : u2 {
    FIXED = 0,
    RR = 1,
    LRU = 2,
}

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
fn matches<N: u32, W: u32, REGISTER_POP_READY: bool, POLICY: Policy>
    (rank: bits[arb_lru_model::width(N)][N], busy: bool, count: u2, head: bits[W + 1],
     tail: bits[W + 1], valid: bits[N], last: bits[N], data: bits[W][N], ready: bool) -> bool {
    const C = flow_mux_rr_stable::cursor_width(N);

    // Rank zero identifies the most recent winner. Across permutations
    // this also covers every possible RR cursor and every held lane.
    let cursor = for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, rank[i] == 0)
    }(0);
    let hold = if busy { cursor } else { bits[N]:0 };
    let count = if count <= 1 + (REGISTER_POP_READY as u2) { count } else { 0 };
    let buffer = queue<{W + 1}, REGISTER_POP_READY>(count, head, tail);
    let (ports, next) = const match POLICY {
        Policy::FIXED => {
            let state = fixed::State<N, W, REGISTER_POP_READY> { hold, buffer };
            fixed::transfer<N, W, REGISTER_POP_READY>(state, valid, last, data, ready)
        },
        Policy::RR => {
            let state = rr::State<N, W, REGISTER_POP_READY> {
                last_grant: cursor as bits[C],
                hold,
                buffer,
            };
            rr::transfer<N, W, REGISTER_POP_READY>(state, valid, last, data, ready)
        },
        Policy::LRU => {
            let state = lru::State<N, W, REGISTER_POP_READY> {
                priority: arb_lru_model::pairs(rank),
                hold,
                buffer,
            };
            lru::transfer<N, W, REGISTER_POP_READY>(state, valid, last, data, ready)
        },
    };

    let pop = count != 0 && ready;
    let kept = count - (pop as u2);
    let space = if REGISTER_POP_READY { count < 2 } else { kept == 0 };
    let open = space && !busy;
    let (winner, order) = const match POLICY {
        Policy::FIXED => (valid & model::eligible(valid), true),
        Policy::RR => {
            let first = arb_rr_model::winner(cursor, valid);
            let previous = if open && first != 0 { first } else { cursor };
            (first, next.last_grant == previous as bits[C])
        },
        Policy::LRU => {
            let (first, after) = arb_lru_model::step(rank, open, valid);
            (first, arb_lru_model::valid(after) && next.priority == arb_lru_model::pairs(after))
        },
    };
    let owner = if busy { hold } else { winner };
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
    order && ports.push_ready == (if space { owner } else { 0 }) && next.hold == after &&
    ports.pop_valid == (count != 0) && (ports.pop_last ++ ports.pop_data) == head &&
    next.buffer == queue<{W + 1}, REGISTER_POP_READY>(size, new_head, new_tail)
}

fn all_policies<N: u32, W: u32, REGISTER_POP_READY: bool>
    (rank: bits[arb_lru_model::width(N)][N], busy: bool, count: u2, head: bits[W + 1],
     tail: bits[W + 1], valid: bits[N], last: bits[N], data: bits[W][N], ready: bool) -> bool {
    matches<N, W, REGISTER_POP_READY, Policy::FIXED>(
        rank, busy, count, head, tail, valid, last, data, ready) &&
    matches<N, W, REGISTER_POP_READY, Policy::RR>(
        rank, busy, count, head, tail, valid, last, data, ready) &&
    matches<N, W, REGISTER_POP_READY, Policy::LRU>(
        rank, busy, count, head, tail, valid, last, data, ready)
}

#[quickcheck(exhaustive)]
fn qc_singleton
    (busy: bool, count: u2, head: u2, tail: u2, valid: bool, last: bool, data: bool, ready: bool)
    -> bool {
    all_policies<1, 1, false>([0], busy, count, head, tail, valid, last, [data], ready) &&
    all_policies<1, 1, true>([0], busy, count, head, tail, valid, last, [data], ready)
}

#[quickcheck(exhaustive)]
fn qc_three
    (index: u3, busy: bool, count: u2, head: u2, tail: u2, valid: u3, last: u3, data: u1[3],
     ready: bool) -> bool {
    // Cover all six orders with just three bits of exhaustive input.
    let orders: u2[3][6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let rank = orders[index % 6];
    all_policies<3, 1, false>(rank, busy, count, head, tail, valid, last, data, ready) &&
    all_policies<3, 1, true>(rank, busy, count, head, tail, valid, last, data, ready)
}

#[quickcheck]
fn qc_five
    (rank: u3[5], busy: bool, count: u2, head: u9, tail: u9, valid: u5, last: u5, data: u8[5],
     ready: bool) -> bool {
    let rank = if arb_lru_model::valid(rank) { rank } else { arb_lru_model::initial<5>() };
    all_policies<5, 8, false>(rank, busy, count, head, tail, valid, last, data, ready) &&
    all_policies<5, 8, true>(rank, busy, count, head, tail, valid, last, data, ready)
}
