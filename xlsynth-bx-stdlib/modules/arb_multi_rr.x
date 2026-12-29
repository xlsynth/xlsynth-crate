// SPDX-License-Identifier: Apache-2.0

import bit_scans;
import priority_encoder;

/// Width of the grant budget and count, which both include K.
pub fn count_width(k: u32) -> u32 { 32 - clz(k) }

/// Current winners as a bit mask and as one-hot slots, highest priority first.
pub struct Output<N: u32, K: u32> {
    grant: bits[N],
    grant_ordered: bits[N][K],
    grant_count: bits[count_width(K)],
}

/// Returns the current grants and the proposed lowest-priority lane.
/// lowest_prio must be one-hot and grant_allowed must be in 0..=K.
/// Select up to grant_allowed requests in circular order after lowest_prio.
/// Only an enabled, nonempty grant moves priority, past the last lane served.
pub fn transfer<N: u32, K: u32>
    (lowest_prio: bits[N], enable_priority_update: bool, request: bits[N],
     grant_allowed: bits[count_width(K)]) -> (Output<N, K>, bits[N]) {
    const_assert!(2 <= K && K <= N);
    let winners = priority_encoder::priority_encode_dynamic<N, K>(request, lowest_prio);
    let (grant, grant_ordered) = for (slot, result): (u32, (bits[N], bits[N][K])) in 0..K {
        let (mask, ordered) = result;
        let winner = if slot < (grant_allowed as u32) { winners[slot] } else { 0 };
        (mask | winner, update(ordered, slot, winner))
    }((bits[N]:0, zero!<bits[N][K]>()));

    // Count in parallel with arbitration. Narrow only after applying the budget.
    let request_count = bit_scans::count_set_bits(request) as bits[count_width(N)];
    let grant_count = if request_count < (grant_allowed as bits[count_width(N)]) {
        request_count as bits[count_width(K)]
    } else {
        grant_allowed
    };
    let next = if enable_priority_update && request != 0 && grant_allowed != 0 {
        let last = (grant_count - 1) as bits[count_width(K - 1)];
        one_hot_sel(bits[K]:1 << last, winners)
    } else {
        lowest_prio
    };
    (Output<N, K> { grant, grant_ordered, grant_count }, next)
}
