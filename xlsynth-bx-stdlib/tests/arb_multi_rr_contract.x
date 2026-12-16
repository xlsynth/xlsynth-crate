// SPDX-License-Identifier: Apache-2.0

import arb_multi_rr;
import priority_encoder;

/// Walk the ring once from a binary index, appending each request until
/// the budget is spent. The BX invariant also uses this model across cycles.
pub fn model<N: u32, K: u32>
    (previous: u32, enable: bool, request: bits[N], allowed: bits[arb_multi_rr::count_width(K)])
    -> (arb_multi_rr::Output<N, K>, u32) {
    for (offset, state): (u32, (arb_multi_rr::Output<N, K>, u32)) in 0..N {
        let (grants, last) = state;
        let index = previous + 1 + offset;
        let lane = if index >= N { index - N } else { index };
        if request[lane+:u1] && grants.grant_count < allowed {
            let winner = bits[N]:1 << lane;
            let next = arb_multi_rr::Output<N, K> {
                grant: grants.grant | winner,
                grant_ordered: update(grants.grant_ordered, grants.grant_count, winner),
                grant_count: grants.grant_count + 1,
            };
            (next, if enable { lane } else { last })
        } else {
            state
        }
    }((zero!<arb_multi_rr::Output<N, K>>(), previous))
}

fn matches_model<N: u32, K: u32>
    (previous: u32, enable: bool, request: bits[N], allowed: bits[arb_multi_rr::count_width(K)])
    -> bool {
    let (expected, last) = model<N, K>(previous, enable, request, allowed);
    let (actual, next) =
        arb_multi_rr::transfer<N, K>(bits[N]:1 << previous, enable, request, allowed);
    previous >= N || (allowed as u32) > K || (actual == expected && next == (bits[N]:1 << last))
}

// A single result is legal for the dynamic encoder. The arbiter requires K >= 2.
#[quickcheck(exhaustive)]
fn qc_dynamic_one_result(previous: u2, request: u4) -> bool {
    let (expected, _) = model<4, 1>(previous as u32, true, request, 1);
    priority_encoder::priority_encode_dynamic<4, 1>(request, u4:1 << previous) ==
    expected.grant_ordered
}

#[quickcheck(exhaustive)]
fn qc_two_requesters(previous: u1, enable: bool, request: u2, allowed: u2) -> bool {
    matches_model<2, 2>(previous as u32, enable, request, allowed)
}

#[quickcheck(exhaustive)]
fn qc_partial_width(previous: u3, enable: bool, request: u5, allowed: u2) -> bool {
    matches_model<5, 3>(previous as u32, enable, request, allowed)
}

#[quickcheck(exhaustive)]
fn qc_full_width(previous: u2, enable: bool, request: u4, allowed: u3) -> bool {
    matches_model<4, 4>(previous as u32, enable, request, allowed)
}

#[quickcheck(exhaustive)]
fn qc_four_of_eight(previous: u3, enable: bool, request: u8, allowed: u3) -> bool {
    matches_model<8, 4>(previous as u32, enable, request, allowed)
}
