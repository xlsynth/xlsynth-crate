// SPDX-License-Identifier: Apache-2.0

import arb_rr;

/// A single lane needs no priority state.
pub fn cursor_width(n: u32) -> u32 { if n == 1 { 0 } else { n } }

/// Ready includes idle lanes that would win if they asserted valid.
/// Only push_ready & push_valid identifies the accepted lane.
pub struct Output<N: u32> { push_ready: bits[N], pop_valid_unstable: bool }

/// Returns (handshake, live grant, last_grant_after). The mux needs the
/// current grant even during a stall, when no lane sees ready.
pub fn transfer_with_grant<N: u32>
    (last_grant: bits[N], push_valid: bits[N], pop_ready: bool) -> (Output<N>, bits[N], bits[N]) {
    let (eligible, grant, next) =
        arb_rr::transfer_with_can_grant(last_grant, pop_ready, push_valid);
    let output = Output<N> {
        push_ready: if pop_ready { eligible } else { 0 },
        pop_valid_unstable: push_valid != 0,
    };
    (output, grant, next)
}

/// Initialize last_grant with arb_rr::arb_rr_init<N>(). Only an accepted
/// request moves the cursor. A stalled offer can disappear if all lanes withdraw.
pub fn transfer<N: u32>
    (last_grant: bits[N], push_valid: bits[N], pop_ready: bool) -> (Output<N>, bits[N]) {
    let (output, _, next) = transfer_with_grant(last_grant, push_valid, pop_ready);
    (output, next)
}
