// SPDX-License-Identifier: Apache-2.0

import arb_lru;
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

/// Returns the current offer and the LRU order after any accepted transfer.
/// A lane sees ready when the consumer is ready and no higher-priority lane
/// is valid. Only the valid winner moves to the back of the order on a pop.
pub fn transfer<N: u32, W: u32>
    (priority: bits[arb_lru::pair_count(N)], push_valid: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (Output<N, W>, bits[arb_lru::pair_count(N)]) {
    let (eligible, grant, next) =
        arb_lru::transfer_with_can_grant<N>(priority, pop_ready, push_valid);
    let output = Output<N, W> {
        push_ready: if pop_ready { eligible } else { 0 },
        pop_valid_unstable: push_valid != 0,
        pop_data_unstable: mux_onehot::mux_onehot(grant, push_data),
    };
    (output, next)
}
