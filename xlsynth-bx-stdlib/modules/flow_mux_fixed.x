// SPDX-License-Identifier: Apache-2.0

import arb_fixed;
import mux_onehot;

/// The offer is deterministic, but can change while the consumer stalls.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],  // Includes idle lanes ahead of the winner.
    /// High while any lane is valid. It can fall if all producers withdraw.
    pop_valid_unstable: bool,
    /// A newly valid lower-index lane can preempt a stalled offer.
    /// Sample the word only when pop_valid_unstable and pop_ready are high.
    pop_data_unstable: bits[W],
}

/// The lowest valid lane wins, even if it won the previous transfer.
/// There is no fairness bound for a lane blocked by higher-priority traffic.
pub fn transfer<N: u32, W: u32>
    (push_valid: bits[N], push_data: bits[W][N], pop_ready: bool) -> Output<N, W> {
    let eligible = arb_fixed::can_grant(push_valid);
    Output<N, W> {
        push_ready: if pop_ready { eligible } else { 0 },
        pop_valid_unstable: push_valid != 0,
        pop_data_unstable: mux_onehot::mux_onehot(push_valid & eligible, push_data),
    }
}
