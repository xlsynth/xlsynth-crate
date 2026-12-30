// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as lru;
import arb_rr_model as rr;
import flow_mux_fixed_contract as fixed;
import flow_xbar_core as core;
import flow_xbar_fixed;
import flow_xbar_lru;
import flow_xbar_rr;

#[quickcheck(exhaustive)]
fn qc_default(valid: bool, data: bool, dest: u1, ready: bool) -> bool {
    let (fixed_out, _) = flow_xbar_fixed::transfer<1, 1, 1>(
        zero!<core::Buffers<1, 1, 1, false, false>>(), valid, [data], [dest], ready);
    let (rr_out, _) = flow_xbar_rr::transfer<1, 1, 1>(
        zero!<flow_xbar_rr::State<1, 1, 1, false, false>>(), valid, [data], [dest], ready);
    let (lru_out, _) = flow_xbar_lru::transfer<1, 1, 1>(
        zero!<flow_xbar_lru::State<1, 1, 1, false, false>>(), valid, [data], [dest], ready);
    let expected = (ready, valid, [data]);
    (fixed_out.push_ready, fixed_out.pop_valid, fixed_out.pop_data) == expected &&
    (rr_out.push_ready, rr_out.pop_valid, rr_out.pop_data) == expected &&
    (lru_out.push_ready, lru_out.pop_valid, lru_out.pop_data) == expected
}

/// With only one source even idle destinations see the broadcast word.
#[quickcheck(exhaustive)]
fn qc_one_source(valid: bool, data: u4, dest: u2, ready: u3) -> bool {
    let (fixed_out, _) = flow_xbar_fixed::transfer<1, 3, 4>(
        zero!<core::Buffers<1, 3, 4, false, false>>(), valid, [data], [dest], ready);
    let (rr_out, _) = flow_xbar_rr::transfer<1, 3, 4>(
        zero!<flow_xbar_rr::State<1, 3, 4, false, false>>(), valid, [data], [dest], ready);
    let (lru_out, _) = flow_xbar_lru::transfer<1, 3, 4>(
        zero!<flow_xbar_lru::State<1, 3, 4, false, false>>(), valid, [data], [dest], ready);
    let expected = (ready[dest+:u1], (valid as u3) << dest, [data, data, data]);
    (fixed_out.push_ready, fixed_out.pop_valid, fixed_out.pop_data) == expected &&
    (rr_out.push_ready, rr_out.pop_valid, rr_out.pop_data) == expected &&
    (lru_out.push_ready, lru_out.pop_valid, lru_out.pop_data) == expected
}

/// Count copies of an arbitrary word waiting for destination j, including
/// duplicates from different sources and a possible stalled output.
fn copies<D: bool, R: bool>(state: core::Buffers<3, 3, 8, D, R>, j: u32, word: u8) -> u32 {
    let head = (state.pop_valid as u3)[j+:u1] && (state.pop_data[j] as u8) == word;
    for (i, count): (u32, u32) in 0..3 {
        let occupied = (state.demux_valid[j] as u3)[i+:u1];
        count + ((occupied && (state.demux_data[j][i] as u8) == word) as u32)
    }(head as u32)
}

/// Every competing admission shortens the search to a waiting lane.
fn rr_service(last: u3, after: u3, requests: u3, space: bool) -> bool {
    let served = if space { rr::winner(last, requests) } else { u3:0 };
    for (i, ok): (u32, bool) in 0..3 {
        let lost = served != 0 && requests[i+:u1] && !served[i+:u1];
        ok && (!lost || rr::ahead(after, i) < rr::ahead(last, i))
    }(after == (if served != 0 { served } else { last }))
}

/// A competing admission increases the waiting lane's rank. Stalls and
/// gaps in its requests cannot reduce its rank before it wins.
fn lru_service(rank: u2[3], after: u3, requests: u3, space: bool) -> bool {
    let (winner, next) = lru::step(rank, space, requests);
    for (i, ok): (u32, bool) in 0..3 {
        let progress = if space && winner[i+:u1] {
            next[i] == 0
        } else if space && requests[i+:u1] {
            next[i] > rank[i]
        } else {
            next[i] >= rank[i]
        };
        ok && progress
    }(lru::valid(next) && after == lru::pairs(next))
}

struct Inputs { valid: u3, data: u8[3], dest: u2[3], ready: u3 }

/// Count transfers at the external ports, not internal register enables.
fn balanced<D: bool, R: bool>
    (state: core::Buffers<3, 3, 8, D, R>, next: core::Buffers<3, 3, 8, D, R>, x: Inputs, word: u8,
     push_ready: u3, pop_valid: u3, pop_data: u8[3]) -> bool {
    let spare = for (i, ok): (u32, bool) in 0..3 {
        ok && (x.dest[i] != 3 || !push_ready[i+:u1])
    }(true);
    for (j, ok): (u32, bool) in 0..3 {
        let pushes = for (i, count): (u32, u32) in 0..3 {
            let pushed = x.valid[i+:u1] && push_ready[i+:u1] && (x.dest[i] as u32) == j;
            count + ((pushed && x.data[i] == word) as u32)
        }(0);
        let pop = pop_valid[j+:u1] && x.ready[j+:u1] && pop_data[j] == word;
        ok && copies(state, j, word) + pushes == copies(next, j, word) + (pop as u32)
    }(spare)
}

/// Start all three crossbars with identical buffer contents but independent
/// arbitration histories. Each destination can have any legal order.
fn check<D: bool, R: bool>
    (state: core::Buffers<3, 3, 8, D, R>, previous: u2[3], ranks: u2[3][3], x: Inputs, word: u8)
    -> bool {
    type B = core::Buffers<3, 3, 8, D, R>;
    let last_grant = for (j, cursors): (u32, u3[3]) in 0..3 {
        update(cursors, j, u3:1 << (previous[j] % 3))
    }(zero!<u3[3]>());
    let ranks = for (j, legal): (u32, u2[3][3]) in 0..3 {
        update(legal, j, if lru::valid(ranks[j]) { ranks[j] } else { lru::initial<3>() })
    }(ranks);
    let priority = for (j, pairs): (u32, u3[3]) in 0..3 {
        update(pairs, j, lru::pairs(ranks[j]))
    }(zero!<u3[3]>());

    let rr_state = flow_xbar_rr::State<3, 3, 8, D, R> {
        last_grant,
        demux_valid: state.demux_valid,
        demux_data: state.demux_data,
        pop_valid: state.pop_valid,
        pop_data: state.pop_data,
    };
    let lru_state = flow_xbar_lru::State<3, 3, 8, D, R> {
        priority,
        demux_valid: state.demux_valid,
        demux_data: state.demux_data,
        pop_valid: state.pop_valid,
        pop_data: state.pop_data,
    };
    let (fixed_out, fixed_slots) =
        flow_xbar_fixed::transfer<3, 3, 8, D, R>(state, x.valid, x.data, x.dest, x.ready);
    let (rr_out, rr_next) =
        flow_xbar_rr::transfer<3, 3, 8, D, R>(rr_state, x.valid, x.data, x.dest, x.ready);
    let (lru_out, lru_next) =
        flow_xbar_lru::transfer<3, 3, 8, D, R>(lru_state, x.valid, x.data, x.dest, x.ready);
    let rr_slots = B {
        demux_valid: rr_next.demux_valid,
        demux_data: rr_next.demux_data,
        pop_valid: rr_next.pop_valid,
        pop_data: rr_next.pop_data,
    };
    let lru_slots = B {
        demux_valid: lru_next.demux_valid,
        demux_data: lru_next.demux_data,
        pop_valid: lru_next.pop_valid,
        pop_data: lru_next.pop_data,
    };
    let conserved = balanced(
                        state, fixed_slots, x, word, fixed_out.push_ready, fixed_out.pop_valid,
                        fixed_out.pop_data) &&
                    balanced(
                        state, rr_slots, x, word, rr_out.push_ready, rr_out.pop_valid,
                        rr_out.pop_data) &&
                    balanced(
                        state, lru_slots, x, word, lru_out.push_ready, lru_out.pop_valid,
                        lru_out.pop_data);
    for (j, ok): (u32, bool) in 0..3 {
        let incoming = for (i, mask): (u32, u3) in 0..3 {
            bit_slice_update(mask, i, x.valid[i+:u1] && (x.dest[i] as u32) == j)
        }(0);
        let requests = if D { state.demux_valid[j] as u3 } else { incoming };
        let space = x.ready[j+:u1] || (R && !(state.pop_valid as u3)[j+:u1]);

        // A full, stalled pop slot keeps its head. Otherwise the lowest
        // requester supplies the live offer or the next registered word.
        let (valid, offered) = if R {
            ((fixed_slots.pop_valid as u3)[j+:u1], fixed_slots.pop_data[j] as u8)
        } else {
            (fixed_out.pop_valid[j+:u1], fixed_out.pop_data[j])
        };
        let strict = if R && !space {
            valid && offered == (state.pop_data[j] as u8)
        } else {
            let words = const if D { state.demux_data[j] } else { x.data };
            valid == (requests != 0) && (!valid || offered == fixed::offered_word(requests, words))
        };
        ok && strict && rr_service(last_grant[j], rr_next.last_grant[j], requests, space) &&
        lru_service(ranks[j], lru_next.priority[j], requests, space)
    }(conserved)
}

#[quickcheck]
fn qc_direct(previous: u2[3], ranks: u2[3][3], x: Inputs, word: u8) -> bool {
    check(zero!<core::Buffers<3, 3, 8, false, false>>(), previous, ranks, x, word)
}

#[quickcheck]
fn qc_demux_only
    (state: core::Buffers<3, 3, 8, true, false>, previous: u2[3], ranks: u2[3][3], x: Inputs,
     word: u8) -> bool {
    check(state, previous, ranks, x, word)
}

#[quickcheck]
fn qc_pop_only
    (state: core::Buffers<3, 3, 8, false, true>, previous: u2[3], ranks: u2[3][3], x: Inputs,
     word: u8) -> bool {
    check(state, previous, ranks, x, word)
}

#[quickcheck]
fn qc_both
    (state: core::Buffers<3, 3, 8, true, true>, previous: u2[3], ranks: u2[3][3], x: Inputs,
     word: u8) -> bool {
    check(state, previous, ranks, x, word)
}
