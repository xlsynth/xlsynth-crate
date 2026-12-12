// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as lru;
import arb_weight;

/// Select by rank within the eligible class, then account for service using
/// widened arithmetic. A refill deposits credit in idle lanes, too.
pub fn step<N: u32, W: u32, CAP: u32>
    (rank: bits[lru::width(N)][N], credit: bits[arb_weight::weight_width(CAP)][N], enable: bool,
     request: bits[N], weights: bits[arb_weight::weight_width(W)][N])
    -> (bits[N], bits[lru::width(N)][N], bits[arb_weight::weight_width(CAP)][N]) {
    type Credit = bits[arb_weight::weight_width(CAP)];
    type Wide = bits[arb_weight::weight_width(CAP) + 1];
    let funded = for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, request[i+:u1] && credit[i] != 0)
    }(0);
    let eligible = if funded != 0 { funded } else { request };
    let (grant, next_rank) = lru::step(rank, enable, eligible);
    let refill = enable && request != 0 && funded == 0;
    let next_credit = for (i, result): (u32, Credit[N]) in 0..N {
        let deposit = if refill { weights[i] as Wide } else { 0 };
        let available = (credit[i] as Wide) + deposit;
        let spend = enable && grant[i+:u1] && available != 0;
        let balance = available - (spend as Wide);
        update(result, i, if balance > CAP as Wide { CAP as Credit } else { balance as Credit })
    }(credit);
    (grant, next_rank, next_credit)
}

/// Once the waiter has credit, only an older peer can beat it, once.
/// Until then, a peer can spend all its credit. After doing so it trails
/// the waiter, so it cannot also beat it on a refill.
pub fn competing_grants<C: u32>(funded: bool, ahead: bool, credit: bits[C]) -> bits[C] {
    if funded || credit == 0 { ahead as bits[C] } else { credit }
}
