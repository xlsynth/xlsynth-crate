// SPDX-License-Identifier: Apache-2.0

import flow_arb_rr;
import mux_onehot;

/// The offer is deterministic, but can change while the consumer stalls.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],  // Includes eligible idle lanes when pop_ready is high.
    /// High while any lane is valid. It can fall if all producers withdraw.
    pop_valid_unstable: bool,
    /// A newly valid lane earlier in circular order can preempt a stalled
    /// offer. Sample the word only when pop_valid_unstable and pop_ready are high.
    pop_data_unstable: bits[W],
}

/// Select the live winner's data, not just the word accepted on a pop.
pub fn with_data<N: u32, W: u32>
    (ports: flow_arb_rr::Output<N>, grant: bits[N], push_data: bits[W][N]) -> Output<N, W> {
    Output<N, W> {
        push_ready: ports.push_ready,
        pop_valid_unstable: ports.pop_valid_unstable,
        pop_data_unstable: mux_onehot::mux_onehot(grant, push_data),
    }
}

/// Returns (outputs, last_grant_after). Initialize the one-hot last_grant
/// with arb_rr::arb_rr_init<N>(). Start just after the last accepted lane
/// and wrap at N. Only a completed pop advances the search.
pub fn transfer<N: u32, W: u32>
    (last_grant: bits[N], push_valid: bits[N], push_data: bits[W][N], pop_ready: bool)
    -> (Output<N, W>, bits[N]) {
    let (ports, grant, next) = flow_arb_rr::transfer_with_grant(last_grant, push_valid, pop_ready);
    (with_data(ports, grant, push_data), next)
}
