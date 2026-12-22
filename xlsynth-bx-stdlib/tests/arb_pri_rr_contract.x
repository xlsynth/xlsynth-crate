// SPDX-License-Identifier: Apache-2.0

import arb_pri_rr;
import arb_pri_rr_model as model;
import arb_rr_model as rr;

/// Check grant safety and cursor updates for all binary inputs and histories.
/// With a valid cursor and legal requests, also check ordering and progress.
fn matches_contract<N: u32, P: u32>
    (last: bits[N], enable: bool, request: bits[N], priority: bits[arb_pri_rr::priority_width(P)][N])
    -> bool {
    let (grant, next) = arb_pri_rr::transfer<N, P>(last, enable, request, priority);
    let advance = enable && request != 0;
    let expected_next = if advance { grant } else { last };
    let safe = (grant & !request) == 0 && (grant & (grant - 1)) == 0 &&
               (grant == 0) == (request == 0) && next == expected_next;
    let one_hot_last = last != 0 && (last & (last - 1)) == 0;
    if one_hot_last && model::legal<N, P>(request, priority) {
        let highest = model::highest<N, P>(request, priority);

        // Each enabled loss strictly reduces the number of lanes ahead of
        // the contender, even if other requests and priorities change.
        let progress = for (i, ok): (u32, bool) in 0..N {
            let lost = advance && highest[i+:u1] && !grant[i+:u1];
            ok && (!lost || rr::ahead<N>(next, i) < rr::ahead<N>(last, i))
        }(true);
        safe && grant == rr::winner<N>(last, highest) && progress
    } else {
        safe
    }
}

#[quickcheck(exhaustive)]
fn qc_default(last: u2, enable: bool, request: u2, priority: u1[2]) -> bool {
    matches_contract<2, 2>(last, enable, request, priority)
}

#[quickcheck(exhaustive)]
fn qc_three_priorities(last: u2, enable: bool, request: u2, priority: u2[2]) -> bool {
    matches_contract<2, 3>(last, enable, request, priority)
}

#[quickcheck]
fn qc_five_lanes(last: u5, enable: bool, request: u5, priority: u2[5]) -> bool {
    matches_contract<5, 3>(last, enable, request, priority)
}

#[quickcheck]
fn qc_five_priorities(last: u4, enable: bool, request: u4, priority: u3[4]) -> bool {
    matches_contract<4, 5>(last, enable, request, priority)
}
