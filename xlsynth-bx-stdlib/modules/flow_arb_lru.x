// SPDX-License-Identifier: Apache-2.0

import arb_lru;

/// Ready includes idle lanes with no higher-priority request. Only
/// push_ready & push_valid identifies the accepted lane.
pub struct Output<N: u32> { push_ready: bits[N], pop_valid_unstable: bool }

/// Returns (handshake, live grant, priority_after). The mux needs the grant
/// even during a stall. Before reset, cyclic priorities can leave a nonempty
/// request without a winner, so valid depends on requests, not the grant.
pub fn transfer_with_grant<N: u32>
    (priority: bits[arb_lru::pair_count(N)], push_valid: bits[N], pop_ready: bool)
    -> (Output<N>, bits[N], bits[arb_lru::pair_count(N)]) {
    let (eligible, grant, next) =
        arb_lru::transfer_with_can_grant<N>(priority, pop_ready, push_valid);
    let output = Output<N> {
        push_ready: if pop_ready { eligible } else { 0 },
        pop_valid_unstable: push_valid != 0,
    };
    (output, grant, next)
}

/// Initialize priority to all ones for lower indices first. Only an accepted
/// lane moves behind its peers; the other lanes keep their relative order.
pub fn transfer<N: u32>
    (priority: bits[arb_lru::pair_count(N)], push_valid: bits[N], pop_ready: bool)
    -> (Output<N>, bits[arb_lru::pair_count(N)]) {
    let (output, _, next) = transfer_with_grant<N>(priority, push_valid, pop_ready);
    (output, next)
}
