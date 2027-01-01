// SPDX-License-Identifier: Apache-2.0

import arb_multi_rr_contract;
import multi_xfer_distributor_rr as distributor;

/// Walk the ring from a binary index. Scatter each accepted symbol to its
/// winner instead of building a one-hot mux for every destination.
pub fn model<N: u32, K: u32, W: u32>
    (previous: u32, offered: bits[ceillog2(K + 1)], data: bits[W][K], ready: bits[N])
    -> (distributor::Output<N, K, W>, u32) {
    let (grants, last) = arb_multi_rr_contract::model<N, K>(previous, true, ready, offered);
    let pop_data = for (slot, words): (u32, bits[W][N]) in 0..K {
        let winner = grants.grant_ordered[slot];
        if winner != 0 { update(words, encode(winner), data[slot]) } else { words }
    }(zero!<bits[W][N]>());
    let ports = distributor::Output<N, K, W> {
        push_receivable: grants.grant_count,
        pop_valid: grants.grant,
        pop_data,
    };
    (ports, last)
}

fn matches_model<N: u32, K: u32, W: u32>
    (previous: u32, offered: bits[ceillog2(K + 1)], data: bits[W][K], ready: bits[N]) -> bool {
    let (expected, last) = model<N, K, W>(previous, offered, data, ready);
    let (actual, next) =
        distributor::transfer<N, K, W>(bits[N]:1 << previous, offered, data, ready);
    previous >= N || (offered as u32) > K || (actual == expected && next == (bits[N]:1 << last))
}

#[quickcheck(exhaustive)]
fn qc_two_flows(previous: u1, offered: u2, data: u1[2], ready: u2) -> bool {
    matches_model<2, 2, 1>(previous as u32, offered, data, ready)
}

#[quickcheck]
fn qc_three_of_five(previous: u3, offered: u2, data: u8[3], ready: u5) -> bool {
    matches_model<5, 3, 8>(previous as u32, offered, data, ready)
}

#[quickcheck]
fn qc_four_of_four(previous: u2, offered: u3, data: u3[4], ready: u4) -> bool {
    matches_model<4, 4, 3>(previous as u32, offered, data, ready)
}
