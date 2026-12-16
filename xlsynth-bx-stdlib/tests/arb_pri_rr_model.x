// SPDX-License-Identifier: Apache-2.0

import arb_pri_rr;

/// Inactive lanes may carry any priority encoding.
pub fn legal<N: u32, P: u32>
    (request: bits[N], priorities: bits[arb_pri_rr::priority_width(P)][N]) -> bool {
    for (i, ok): (u32, bool) in 0..N {
        ok && (!request[i+:u1] || (priorities[i] as u32) < P)
    }(true)
}

/// Find the numeric maximum over active lanes and collect all ties.
pub fn highest<N: u32, P: u32>
    (request: bits[N], priorities: bits[arb_pri_rr::priority_width(P)][N]) -> bits[N] {
    let maximum = for (i, best): (u32, bits[arb_pri_rr::priority_width(P)]) in 0..N {
        if request[i+:u1] && priorities[i] > best { priorities[i] } else { best }
    }(bits[arb_pri_rr::priority_width(P)]:0);
    for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, request[i+:u1] && priorities[i] == maximum)
    }(bits[N]:0)
}
