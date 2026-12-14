// SPDX-License-Identifier: Apache-2.0

import arb_rr;
import arb_weight;
import bit_scans;

/// Bit width of an unsigned weight or balance with the given inclusive maximum.
pub fn weight_width(maximum: u32) -> u32 { arb_weight::weight_width(maximum) }

/// Round-robin history and the remaining service balance of each requester.
pub struct State<N: u32, MAX_ACCUMULATED_WEIGHT: u32> {
    last_grant: bits[N],
    accumulated_weight: bits[weight_width(MAX_ACCUMULATED_WEIGHT)][N],
}

/// Reset gives lane zero first priority and clears every accumulated weight.
pub fn arb_weighted_rr_init<N: u32, MAX_ACCUMULATED_WEIGHT: u32>
    () -> State<N, MAX_ACCUMULATED_WEIGHT> {
    const_assert!(MAX_ACCUMULATED_WEIGHT >= 1);
    State<N, MAX_ACCUMULATED_WEIGHT> {
        last_grant: arb_rr::arb_rr_init<N>(),
        accumulated_weight: zero!<bits[weight_width(MAX_ACCUMULATED_WEIGHT)][N]>(),
    }
}

/// Bedrock unrolls the weighted round-robin order into three fixed-priority levels.
fn unrolled_grant<N: u32>(request: bits[N], funded: bits[N], wrapped: bits[N]) -> bits[N] {
    let first = request & funded & !wrapped;
    // Wrapped funded lanes have lower indices than the unwrapped unfunded lanes.
    let middle = request & (funded | !wrapped);
    let ordered = request ++ middle ++ first;
    let winner = one_hot(ordered, true);
    (winner as bits[N]) | winner[N+:bits[N]] | winner[(2 * N)+:bits[N]]
}

/// A lane wins if no active peer outranks it by balance, wrap position, then index.
fn pairwise_grant<N: u32>(request: bits[N], funded: bits[N], wrapped: bits[N]) -> bits[N] {
    for (i, grant): (u32, bits[N]) in 0..N {
        // Build one row of the priority matrix. Unwrapped peers precede
        // wrapped peers, and lower indices win within either group.
        let lower_indices = (bits[N]:1 << i) - 1;
        let rr_ahead =
            if wrapped[i+:u1] { !wrapped | lower_indices } else { !wrapped & lower_indices };
        // A funded peer always precedes an unfunded lane. Equal funding uses RR.
        let ahead = if funded[i+:u1] { funded & rr_ahead } else { funded | rr_ahead };
        let wins = request[i+:u1] && (request & ahead) == 0;
        bit_slice_update(grant, i, wins)
    }(bits[N]:0)
}

/// Returns (grant, state_after). Active lanes with nonzero balances arbitrate
/// first. Round-robin breaks ties starting after the previous winner.
/// With updates enabled, a grant consumes one unit from its lane. If no active
/// lane has a balance, first refill every lane from its input weight, including
/// inactive lanes. The counters saturate the net change to their configured range.
/// Weights in 1..=MAX_WEIGHT are the caller's contract. The current grant is
/// independent of the live weights, reset, and update enable. For a single
/// requester the grant follows the request and the after-state is the reset value.
pub fn transfer
    <N: u32, MAX_WEIGHT: u32, MAX_ACCUMULATED_WEIGHT: u32 = {MAX_WEIGHT},
     USE_PAIRWISE_ARB: bool = {false}>
    (state: State<N, MAX_ACCUMULATED_WEIGHT>, enable_priority_update: bool, request: bits[N],
     request_weight: bits[weight_width(MAX_WEIGHT)][N])
    -> (bits[N], State<N, MAX_ACCUMULATED_WEIGHT>) {
    const_assert!(N >= 1 && MAX_WEIGHT >= 1 && MAX_ACCUMULATED_WEIGHT >= MAX_WEIGHT);
    if N == 1 {
        (request, arb_weighted_rr_init<N, MAX_ACCUMULATED_WEIGHT>())
    } else {
        let funded = arb_weight::funded(state.accumulated_weight);
        let wrapped = bit_scans::prefix_or_msb(state.last_grant);
        let grant = if USE_PAIRWISE_ARB {
            pairwise_grant(request, funded, wrapped)
        } else {
            unrolled_grant(request, funded, wrapped)
        };
        let advance = enable_priority_update && request != 0;
        let accumulated_weight = arb_weight::transfer<N, MAX_WEIGHT, MAX_ACCUMULATED_WEIGHT>(
            state.accumulated_weight, enable_priority_update, request, grant, request_weight);
        let last_grant = if advance { grant } else { state.last_grant };
        (grant, State<N, MAX_ACCUMULATED_WEIGHT> { last_grant, accumulated_weight })
    }
}

/// Compatibility entry point. Reset restores the initial state without
/// changing the combinational grant.
pub fn arb_weighted_rr_step
    <N: u32, MAX_WEIGHT: u32, MAX_ACCUMULATED_WEIGHT: u32 = {MAX_WEIGHT},
     USE_PAIRWISE_ARB: bool = {false}>
    (state: State<N, MAX_ACCUMULATED_WEIGHT>, rst: bool, enable_priority_update: bool,
     request: bits[N], request_weight: bits[weight_width(MAX_WEIGHT)][N])
    -> (bits[N], State<N, MAX_ACCUMULATED_WEIGHT>) {
    let (grant, next) = transfer<N, MAX_WEIGHT, MAX_ACCUMULATED_WEIGHT, USE_PAIRWISE_ARB>(
        state, enable_priority_update, request, request_weight);
    (grant, if rst { arb_weighted_rr_init<N, MAX_ACCUMULATED_WEIGHT>() } else { next })
}
