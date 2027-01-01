// SPDX-License-Identifier: Apache-2.0

import arb_multi_rr;
import mux_onehot;

/// The accepted prefix length and one output per flow. Only ready flows
/// can see valid. Unselected flows receive zero data.
pub struct Output<N: u32, K: u32, W: u32> {
    push_receivable: bits[arb_multi_rr::count_width(K)],
    pop_valid: bits[N],
    pop_data: bits[W][N],
}

/// Symbol j goes to the jth winner in circular order, not lane order.
pub fn with_data<N: u32, K: u32, W: u32>
    (grants: arb_multi_rr::Output<N, K>, push_data: bits[W][K]) -> Output<N, K, W> {
    const_assert!(2 <= K && K <= N && W >= 1);
    let pop_data = for (lane, words): (u32, bits[W][N]) in 0..N {
        // Transpose the ordered grants into a one-hot symbol mask for this lane.
        let select = for (slot, mask): (u32, bits[K]) in 0..K {
            bit_slice_update(mask, slot, grants.grant_ordered[slot][lane+:u1])
        }(0);
        update(words, lane, mux_onehot::mux_onehot(select, push_data))
    }(zero!<bits[W][N]>());
    Output<N, K, W> { push_receivable: grants.grant_count, pop_valid: grants.grant, pop_data }
}

/// Returns (outputs, next lowest-priority lane) for br_multi_xfer_distributor_rr.
/// The one-hot cursor advances to the last winner. The sender offers 0..=K
/// symbols and must shift any unaccepted suffix down to start at slot zero.
pub fn transfer<N: u32, K: u32, W: u32>
    (lowest_prio: bits[N], push_sendable: bits[arb_multi_rr::count_width(K)], push_data: bits[W][K],
     pop_ready: bits[N]) -> (Output<N, K, W>, bits[N]) {
    let (grants, next) = arb_multi_rr::transfer<N, K>(lowest_prio, true, pop_ready, push_sendable);
    (with_data(grants, push_data), next)
}
