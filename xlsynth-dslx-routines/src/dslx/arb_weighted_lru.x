// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import arb_weight;

/// Pairwise LRU order and each requester's remaining service balance.
pub struct State<N: u32, MAX_ACCUMULATED_WEIGHT: u32> {
    priority: bits[arb_lru::pair_count(N)],
    accumulated_weight: bits[arb_weight::weight_width(MAX_ACCUMULATED_WEIGHT)][N],
}

/// Lower indices have priority initially, and all balances start empty.
pub fn init<N: u32, MAX_ACCUMULATED_WEIGHT: u32>() -> State<N, MAX_ACCUMULATED_WEIGHT> {
    const_assert!(N >= 1 && MAX_ACCUMULATED_WEIGHT >= 1);
    State<N, MAX_ACCUMULATED_WEIGHT> {
        priority: !bits[arb_lru::pair_count(N)]:0,
        accumulated_weight: zero!<bits[arb_weight::weight_width(MAX_ACCUMULATED_WEIGHT)][N]>(),
    }
}

/// Grant the least recently served active lane with credit. If none has
/// credit, all active lanes compete and an enabled grant refills every
/// lane, even idle ones. Each live weight must be in 1..=MAX_WEIGHT.
/// An enabled grant spends one unit and moves the winner behind all peers.
/// Neither enable nor the live weights affect the combinational grant.
pub fn transfer<N: u32, MAX_WEIGHT: u32, MAX_ACCUMULATED_WEIGHT: u32 = {MAX_WEIGHT}>
    (state: State<N, MAX_ACCUMULATED_WEIGHT>, enable_priority_update: bool, request: bits[N],
     request_weight: bits[arb_weight::weight_width(MAX_WEIGHT)][N])
    -> (bits[N], State<N, MAX_ACCUMULATED_WEIGHT>) {
    const_assert!(N >= 1 && MAX_WEIGHT >= 1 && MAX_ACCUMULATED_WEIGHT >= MAX_WEIGHT);
    const if N == 1 {
        (request, init<N, MAX_ACCUMULATED_WEIGHT>())
    } else {
        let preferred = request & arb_weight::funded(state.accumulated_weight);
        let eligible = if preferred != 0 { preferred } else { request };
        let (grant, priority) =
            arb_lru::transfer<N>(state.priority, enable_priority_update, eligible);
        let accumulated_weight = arb_weight::transfer<N, MAX_WEIGHT, MAX_ACCUMULATED_WEIGHT>(
            state.accumulated_weight, enable_priority_update, request, grant, request_weight);
        (grant, State<N, MAX_ACCUMULATED_WEIGHT> { priority, accumulated_weight })
    }
}
