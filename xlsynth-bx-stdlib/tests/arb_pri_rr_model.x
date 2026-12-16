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

/// Walk a one-hot pointer around the ring, starting just after last_grant.
pub fn winner<N: u32>(last_grant: bits[N], candidates: bits[N]) -> bits[N] {
    let (_, grant) = for (_, state): (u32, (bits[N], bits[N])) in 0..N {
        let (pointer, found) = state;
        let next = (pointer << 1) | (pointer >> (N - 1));
        (next, if found == 0 { next & candidates } else { found })
    }((last_grant, bits[N]:0));
    grant
}

/// Count lanes preceding this lane in the circular search order.
pub fn ahead<N: u32>(last_grant: bits[N], lane: u32) -> u32 {
    let previous = ctz(last_grant) as u32;
    let end = if lane > previous { lane } else { lane + N };
    end - previous - 1
}
