// SPDX-License-Identifier: Apache-2.0

import std;
import bin2onehot;

pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid_unstable: bool,
    pop_data_unstable: bits[W],
}

fn select_width(n: u32) -> u32 { std::max(std::clog2(n), 1) }

/// Matches Bedrock RTL's br_flow_mux_select_unstable. The selected word passes
/// through even when invalid or stalled. Changing select can withdraw an offer.
/// Bedrock requires select < N. Its single-lane datapath ignores select; for
/// multiple lanes this routine returns zeros on spare codes instead of RTL Xs.
pub fn flow_mux_select_unstable<N: u32, W: u32>
    (select: bits[select_width(N)], push_valid: bits[N], push_data: bits[W][N], pop_ready: bool)
    -> Output<N, W> {
    const_assert!(N >= 1 && W >= 1);
    let lane = if N == 1 { 0 } else { select };
    Output<N, W> {
        push_ready: bin2onehot::bin2onehot<N>(lane, pop_ready),
        pop_valid_unstable: push_valid[lane+:u1],
        pop_data_unstable: if (lane as u32) < N { push_data[lane] } else { 0 },
    }
}

/// Decode each lane independently, without indexing by select or shifting ready.
fn matches_lanes<N: u32, W: u32>
    (select: bits[select_width(N)], valid: bits[N], data: bits[W][N], ready: bool) -> bool {
    let result = flow_mux_select_unstable(select, valid, data, ready);
    let ok = for (i, ok): (u32, bool) in 0..N {
        let chosen = N == 1 || i == (select as u32);
        let offered =
            result.pop_valid_unstable == valid[i+:u1] && result.pop_data_unstable == data[i];
        ok && result.push_ready[i+:u1] == (chosen && ready) && (!chosen || offered)
    }(true);
    ok && (N == 1 || (select as u32) < N || result == zero!<Output<N, W>>())
}

#[quickcheck(exhaustive)]
fn qc_single(s: u1, v: u1, d: u4[1], r: bool) -> bool { matches_lanes(s, v, d, r) }

#[quickcheck(exhaustive)]
fn qc_pair(s: u1, v: u2, d: u3[2], r: bool) -> bool { matches_lanes(s, v, d, r) }

#[quickcheck(exhaustive)]
fn qc_spare(s: u2, v: u3, d: u2[3], r: bool) -> bool { matches_lanes(s, v, d, r) }

#[quickcheck]
fn qc_wide(s: u3, v: u5, d: bits[73][5], r: bool) -> bool { matches_lanes(s, v, d, r) }
