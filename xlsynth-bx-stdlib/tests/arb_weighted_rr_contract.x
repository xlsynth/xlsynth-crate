// SPDX-License-Identifier: Apache-2.0

import arb_weighted_rr as arb;
import std;

/// Walk the lanes in circular order from the previous winner. Keep the first
/// active lane of each weight class, preferring the class with credit.
fn matches_weighted_step<N: u32, W: u32, A: u32>
    (previous: u32, balance_seed: bits[arb::weight_width(A)][N], rst: bool, enable: bool,
     request: bits[N], weight_seed: bits[arb::weight_width(W)][N]) -> bool {
    type Balance = bits[arb::weight_width(A)];
    type Weight = bits[arb::weight_width(W)];
    type Wide = bits[arb::weight_width(A) + 1];

    // Map unused encodings to their upper bound while exercising every bounded
    // count and weight, including zero.
    let (balance, weight) = for (i, (b, w)): (u32, (Balance[N], Weight[N])) in 0..N {
        (update(b, i, std::min(b[i], A as Balance)), update(w, i, std::min(w[i], W as Weight)))
    }((balance_seed, weight_seed));
    let last = bits[N]:1 << previous;
    let state = arb::State<N, A> { last_grant: last, accumulated_weight: balance };
    let unrolled = arb::arb_weighted_rr_step<N, W, A>(state, rst, enable, request, weight);
    let pairwise = arb::arb_weighted_rr_step<N, W, A, true>(state, rst, enable, request, weight);
    let (grant, next) = unrolled;

    let (winner, funded) = for (offset, (best, has_credit)): (u32, (bits[N], bool)) in 0..N {
        let i = (previous + offset + 1) % N;
        let credit = balance[i] != 0;
        if request[i+:u1] && (best == 0 || (credit && !has_credit)) {
            (bits[N]:1 << i, credit)
        } else {
            (best, has_credit)
        }
    }((bits[N]:0, false));
    let advance = enable && winner != 0;
    let expected_last = if rst {
        bits[N]:1 << (N - 1)
    } else if advance {
        winner
    } else {
        last
    };
    let balances_match = for (i, ok): (u32, bool) in 0..N {
        // An unfunded winner refills every lane, even an inactive one. Only
        // the winner pays a unit. Widen the arithmetic before clamping it.
        let refill = if advance && !funded { weight[i] as Wide } else { 0 };
        let available = (balance[i] as Wide) + refill;
        let debit = (advance && winner[i+:u1] && available != 0) as Wide;
        let expected = if rst { 0 } else { std::min(available - debit, A as Wide) };
        ok && next.accumulated_weight[i] as Wide == expected
    }(true);
    unrolled == pairwise && grant == winner && next.last_grant == expected_last && balances_match
}

#[quickcheck(exhaustive)]
fn qc_single_requester
    (state: arb::State<1, 3>, rst: bool, enable: bool, request: u1, weight: u2[1]) -> bool {
    let unrolled = arb::arb_weighted_rr_step<1, 3>(state, rst, enable, request, weight);
    let pairwise = arb::arb_weighted_rr_step<1, 3, 3, true>(state, rst, enable, request, weight);
    let expected = arb::State<1, 3> { last_grant: 1, accumulated_weight: [0] };
    unrolled == (request, expected) && pairwise == unrolled &&
    arb::arb_weighted_rr_init<1, 3>() == expected
}

#[quickcheck(exhaustive)]
fn qc_unit_weights
    (previous: u1, balance: u1[2], rst: bool, enable: bool, request: u2, weight: u1[2]) -> bool {
    let reset_state = arb::State<2, 1> { last_grant: 0b10, accumulated_weight: [0, 0] };
    arb::arb_weighted_rr_init<2, 1>() == reset_state &&
    matches_weighted_step<2, 1, 1>(previous as u32, balance, rst, enable, request, weight)
}

#[quickcheck]
fn qc_three_lanes_unequal_bounds
    (previous: u2, balance: u3[3], rst: bool, enable: bool, request: u3, weight: u2[3]) -> bool {
    matches_weighted_step<3, 2, 5>((previous as u32) % 3, balance, rst, enable, request, weight)
}

#[quickcheck]
fn qc_eight_lanes
    (previous: u3, balance: u4[8], rst: bool, enable: bool, request: u8, weight: u3[8]) -> bool {
    matches_weighted_step<8, 7, 15>(previous as u32, balance, rst, enable, request, weight)
}

/// With both requests continuously active, a round starting at either priority
/// serves each lane exactly its weight, leaving both balances empty for the next round.
#[quickcheck(exhaustive)]
fn qc_weighted_share_per_round(previous: u1, w0: u2, w1: u2) -> bool {
    let weight = [std::max(w0, 1), std::max(w1, 1)];
    let total = (weight[0] as u3) + (weight[1] as u3);
    let start = arb::State<2, 3> { last_grant: u2:1 << previous, accumulated_weight: [0, 0] };
    let (after, n0, n1) = for (i, (state, n0, n1)): (u32, (arb::State<2, 3>, u3, u3)) in 0..6 {
        let enabled = i < total as u32;
        let (grant, next) = arb::arb_weighted_rr_step<2, 3>(state, false, enabled, 0b11, weight);
        (next, n0 + ((enabled && grant[0+:u1]) as u3), n1 + ((enabled && grant[1+:u1]) as u3))
    }((start, u3:0, u3:0));
    n0 == weight[0] as u3 && n1 == weight[1] as u3 && after.accumulated_weight == [u2:0, 0]
}
