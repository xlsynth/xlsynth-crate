// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as lru;
import arb_weight;
import arb_weighted_lru as arb;
import arb_weighted_lru_model as model;

/// Cover every permutation and bounded balance, including zero input weights.
fn matches<N: u32, W: u32, CAP: u32>
    (rank: bits[lru::width(N)][N], credit: bits[arb_weight::weight_width(CAP)][N], enable: bool,
     request: bits[N], weights: bits[arb_weight::weight_width(W)][N]) -> bool {
    type Credit = bits[arb_weight::weight_width(CAP)];
    type Weight = bits[arb_weight::weight_width(W)];
    let before = if lru::valid(rank) { rank } else { lru::initial<N>() };
    let (balances, deposits) = for (i, (c, w)): (u32, (Credit[N], Weight[N])) in 0..N {
        let balance = if c[i] > CAP as Credit { 0 } else { c[i] };
        let weight = if w[i] > W as Weight { 1 } else { w[i] };
        (update(c, i, balance), update(w, i, weight))
    }((credit, weights));
    let state = arb::State<N, CAP> { priority: lru::pairs(before), accumulated_weight: balances };
    let (grant, next) = arb::transfer<N, W, CAP>(state, enable, request, deposits);
    let (expected, order, remaining) =
        model::step<N, W, CAP>(before, balances, enable, request, deposits);

    // Without an enabled win, each peer's bound can only decrease, even
    // while the waiter is idle. On a loss the winner's bound drops strictly.
    // This requires the waiter to receive positive credit at a refill.
    let progress = for (i, ok): (u32, bool) in 0..N {
        for (j, ok): (u32, bool) in 0..N {
            let old =
                model::competing_grants(balances[i] != 0, before[j] > before[i], balances[j]);
            let new =
                model::competing_grants(remaining[i] != 0, order[j] > order[i], remaining[j]);
            let loss = enable && request[i+:u1] && grant[j+:u1];
            let exempt = i == j || deposits[i] == 0 || (enable && grant[i+:u1]);
            ok && (exempt || (new <= old && (!loss || new < old)))
        }(ok)
    }(true);
    progress && grant == expected && lru::valid(order) && next.priority == lru::pairs(order) &&
    next.accumulated_weight == remaining
}

#[quickcheck(exhaustive)]
fn qc_single(enable: bool, request: u1, credit: u3[1], weight: u2[1]) -> bool {
    let reset = arb::init<1, 4>();
    let state = arb::State<1, 4> { accumulated_weight: credit, ..reset };
    reset.accumulated_weight == [0] &&
    arb::transfer<1, 3, 4>(state, enable, request, weight) == (request, reset)
}

#[quickcheck(exhaustive)]
fn qc_unit(rank: u2[2], credit: u1[2], enable: bool, request: u2, weights: u1[2]) -> bool {
    matches<2, 1, 1>(rank, credit, enable, request, weights)
}

#[quickcheck]
fn qc_three(rank: u2[3], credit: u3[3], enable: bool, request: u3, weights: u2[3]) -> bool {
    matches<3, 2, 5>(rank, credit, enable, request, weights)
}

#[quickcheck]
fn qc_five(rank: u3[5], credit: u4[5], enable: bool, request: u5, weights: u3[5]) -> bool {
    matches<5, 7, 15>(rank, credit, enable, request, weights)
}

/// Start at any refill boundary with a fixed set of requesters. After the
/// sum of their weights in enabled grants, each has received its exact share
/// and all requesting lanes are empty again, regardless of idle balances.
#[quickcheck]
fn qc_share_per_round(rank: u2[3], credit: u3[3], request: u3, raw: u2[3]) -> bool {
    let order = if lru::valid(rank) { rank } else { lru::initial<3>() };
    let weights = for (i, w): (u32, u2[3]) in 0..3 {
        update(w, i, if w[i] == 0 { 1 } else { w[i] })
    }(raw);
    let (balances, total) = for (i, (c, t)): (u32, (u3[3], u4)) in 0..3 {
        let active = request[i+:u1];
        let balance = if active || c[i] > 4 { 0 } else { c[i] };
        let share = if active { weights[i] as u4 } else { 0 };
        (update(c, i, balance), t + share)
    }((credit, 0));
    let start = arb::State<3, 4> { priority: lru::pairs(order), accumulated_weight: balances };
    let (after, served) = for (i, (state, counts)): (u32, (arb::State<3, 4>, u4[3])) in 0..9 {
        let enable = i < total as u32;
        let (grant, next) = arb::transfer<3, 3, 4>(state, enable, request, weights);
        let counts = for (j, c): (u32, u4[3]) in 0..3 {
            update(c, j, c[j] + ((enable && grant[j+:u1]) as u4))
        }(counts);
        (next, counts)
    }((start, zero!<u4[3]>()));
    for (i, ok): (u32, bool) in 0..3 {
        let share = if request[i+:u1] { weights[i] as u4 } else { 0 };
        ok && served[i] == share && (!request[i+:u1] || after.accumulated_weight[i] == 0)
    }(true)
}
