// SPDX-License-Identifier: Apache-2.0

import arb_fixed;
import flow_burst_mux_core as core;

/// Returns (outputs, hold_after). The lowest valid lane wins each new
/// burst. A held lane keeps the grant until its last beat transfers.
pub fn transfer<N: u32, W: u32>
    (hold: bits[N], push_valid: bits[N], push_last: bits[N], push_data: bits[W][N], pop_ready: bool)
    -> (core::Output<N, W>, bits[N]) {
    let candidate = arb_fixed::arb_fixed(push_valid);
    let (output, next, _) =
        core::transfer(hold, candidate, push_valid, push_last, push_data, pop_ready);
    (output, next)
}
