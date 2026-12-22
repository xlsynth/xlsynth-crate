// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as lru;
import arb_weighted_lru as arb;
import arb_weighted_lru_model as model;
import flow_mux_weighted_lru as mux;
import std;

#[quickcheck(exhaustive)]
fn qc_singleton_live_word(weight: u2, valid: bool, data: u4, ready: bool) -> bool {
    let state = arb::init<1, 4>();
    let (output, next) = mux::transfer<1, 4, 3, 4>(state, [weight], valid, [data], ready);
    output.push_ready == (valid && ready) && output.pop_valid_unstable == valid &&
    output.pop_data_unstable == data && next == state
}

/// Each of the two rivals can take at most four transfers before lane i wins.
fn budget(i: u32, rank: u2[3], credit: u3[3]) -> u4 {
    for (j, sum): (u32, u4) in 0..3 {
        let rival = model::competing_grants(credit[i] != 0, rank[j] > rank[i], credit[j]);
        if i == j { sum } else { sum + (rival as u4) }
    }(0)
}

/// Check the offered word even during a stall. A lane's budget cannot grow
/// between wins, even across gaps in valid. It drops on each pop the lane
/// loses while valid.
#[quickcheck]
fn qc_handshake_and_progress
    (rank: u2[3], balances: u3[3], weights: u2[3], valid: u3, data: u8[3], ready: bool) -> bool {
    let rank = if lru::valid(rank) { rank } else { lru::initial<3>() };
    let credit = for (i, c): (u32, u3[3]) in 0..3 {
        update(c, i, std::min(c[i], 4))
    }(balances);
    let state = arb::State<3, 4> { priority: lru::pairs(rank), accumulated_weight: credit };
    let (output, next) = mux::transfer<3, 8, 3, 4>(state, weights, valid, data, ready);
    let pop = valid != 0 && ready;
    let (winner, order, remaining) = model::step<3, 3, 4>(rank, credit, pop, valid, weights);
    let accepted = valid & output.push_ready;
    let handshake = output.pop_valid_unstable == (valid != 0) &&
                    output.push_ready == (if ready { winner } else { 0 }) &&
                    std::popcount(accepted) == pop as u3;
    let evolves = (pop || next == state) && lru::valid(order) && next.priority == lru::pairs(order) &&
                  next.accumulated_weight == remaining;
    for (i, ok): (u32, bool) in 0..3 {
        let old = budget(i, rank, credit);
        let new = budget(i, order, remaining);
        let progress = new <= old && (!(pop && valid[i+:u1]) || new < old);
        // Only progress requires a positive weight for the waiting lane.
        let service = weights[i] == 0 || accepted[i+:u1] || progress;
        ok && remaining[i] <= 4 && old <= 8 && service &&
        (!winner[i+:u1] || output.pop_data_unstable == data[i])
    }(handshake && evolves && (valid != 0 || output.pop_data_unstable == 0))
}

/// Start at a refill with any fixed set of valid lanes. Inject a stall anywhere
/// in the round and count accepted pushes, including the refill transfer.
#[quickcheck]
fn qc_shares_per_round(rank: u2[3], idle: u3[3], raw: u2[3], valid: u3, stall: u4) -> bool {
    let rank = if lru::valid(rank) { rank } else { lru::initial<3>() };
    let weights = for (i, w): (u32, u2[3]) in 0..3 {
        update(w, i, std::max(w[i], 1))
    }(raw);
    let (credit, total) = for (i, (c, n)): (u32, (u3[3], u4)) in 0..3 {
        let active = valid[i+:u1];
        (
            update(c, i, if active { 0 } else { std::min(c[i], 4) }),
            n + if active { weights[i] as u4 } else { 0 },
        )
    }((idle, 0));
    let start = arb::State<3, 4> { priority: lru::pairs(rank), accumulated_weight: credit };
    // At most three grants per lane, plus one stalled cycle.
    let pause = std::min(stall, total) as u32;
    let (after, served) = for (i, (state, counts)): (u32, (arb::State<3, 4>, u4[3])) in 0..10 {
        let ready = i <= total as u32 && i != pause;
        let (output, next) =
            mux::transfer<3, 1, 3, 4>(state, weights, valid, zero!<u1[3]>(), ready);
        let accepted = valid & output.push_ready;
        let counts = for (j, c): (u32, u4[3]) in 0..3 {
            update(c, j, c[j] + (accepted[j+:u1] as u4))
        }(counts);
        (next, counts)
    }((start, zero!<u4[3]>()));
    for (i, ok): (u32, bool) in 0..3 {
        let share = if valid[i+:u1] { weights[i] as u4 } else { 0 };
        ok && served[i] == share && (!valid[i+:u1] || after.accumulated_weight[i] == 0)
    }(true)
}
