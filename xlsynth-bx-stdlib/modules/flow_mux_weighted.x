// SPDX-License-Identifier: Apache-2.0

import mux_onehot;

/// The offer is deterministic for given inputs and arbiter state. `_unstable`
/// means the offer can change between cycles while `pop_ready` is low.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],  // Only the winner sees ready, and only when `pop_ready` is high.
    /// High if any lane is valid. It can fall during a stall only if all lanes withdraw.
    pop_valid_unstable: bool,
    /// The current winner's word. A higher-priority arrival can replace it during a stall.
    /// Sample it on the cycle when both `pop_valid_unstable` and `pop_ready` are high.
    pop_data_unstable: bits[W],
}

/// Route a weighted arbiter's grant to the flow interface. The selected lane
/// drives the payload even while stalled. With one lane its data always passes through.
pub fn outputs<N: u32, W: u32>
    (grant: bits[N], push_valid: bits[N], push_data: bits[W][N], pop_ready: bool) -> Output<N, W> {
    Output<N, W> {
        push_ready: if pop_ready { grant } else { 0 },
        pop_valid_unstable: push_valid != 0,
        pop_data_unstable: mux_onehot::mux_onehot(grant, push_data),
    }
}
