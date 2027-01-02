// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import flow_arb_lru;
import mux_onehot;

/// Inputs and LRU order determine the offer. `_unstable` means the offer
/// can change between cycles while `pop_ready` is low.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],  // Includes idle lanes that would win if they asserted valid.
    /// High while any lane is valid. It can fall during a stall if all lanes withdraw.
    pop_valid_unstable: bool,
    /// A higher-priority arrival can replace the offered word during a stall.
    /// Accept the word only when both `pop_ready` and `pop_valid_unstable` are high.
    pop_data_unstable: bits[W],
}

/// Select the live winner's data even when backpressure prevents a transfer.
pub fn with_data<N: u32, W: u32>
    (ports: flow_arb_lru::Output<N>, grant: bits[N], push_data: bits[W][N]) -> Output<N, W> {
    Output<N, W> {
        push_ready: ports.push_ready,
        pop_valid_unstable: ports.pop_valid_unstable,
        pop_data_unstable: mux_onehot::mux_onehot(grant, push_data),
    }
}

/// Returns the current offer and the LRU order after any accepted transfer.
pub fn transfer<N: u32, W: u32>
    (priority: bits[arb_lru::pair_count(N)], push_valid: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (Output<N, W>, bits[arb_lru::pair_count(N)]) {
    let (ports, grant, next) =
        flow_arb_lru::transfer_with_grant<N>(priority, push_valid, pop_ready);
    (with_data(ports, grant, push_data), next)
}
