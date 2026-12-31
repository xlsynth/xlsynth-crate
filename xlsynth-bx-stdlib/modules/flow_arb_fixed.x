// SPDX-License-Identifier: Apache-2.0

import arb_fixed;

/// Ready includes idle lanes ahead of the winner. Only push_valid & push_ready
/// identifies the accepted lane.
pub struct Output<N: u32> { push_ready: bits[N], pop_valid_unstable: bool }

/// Returns (handshake, live grant). The mux still needs the lowest-index
/// valid lane during a stall, when no lane sees ready.
pub fn transfer_with_grant<N: u32>(push_valid: bits[N], pop_ready: bool) -> (Output<N>, bits[N]) {
    let eligible = arb_fixed::can_grant(push_valid);
    let output = Output<N> {
        push_ready: if pop_ready { eligible } else { 0 },
        pop_valid_unstable: push_valid != 0,
    };
    (output, push_valid & eligible)
}

/// Priority never rotates. A continuously valid lane can starve higher indices.
pub fn transfer<N: u32>(push_valid: bits[N], pop_ready: bool) -> Output<N> {
    let (output, _) = transfer_with_grant(push_valid, pop_ready);
    output
}
