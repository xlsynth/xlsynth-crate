// SPDX-License-Identifier: Apache-2.0

import std;
import demux_bin;

pub struct Output<N: u32, W: u32> {
    push_ready: bool,
    pop_valid_unstable: bits[N],
    pop_data_unstable: bits[W][N],
}

fn select_width(n: u32) -> u32 { std::max(std::clog2(n), 1) }

/// Bedrock's br_flow_demux_select_unstable broadcasts data to every lane.
/// Changing select during a stall can withdraw valid from the previous lane.
/// Hold select through acceptance if consumers require stable offers.
///
/// Bedrock requires select < N when push_valid. The single-lane datapath
/// ignores select. For N > 1, spare codes clear all valid bits and return
/// false for push_ready where the RTL's out-of-range read is undefined.
pub fn flow_demux_select_unstable<N: u32, W: u32>
    (select: bits[select_width(N)], push_valid: bool, push_data: bits[W], pop_ready: bits[N])
    -> Output<N, W> {
    const_assert!(N >= 1 && W >= 1);
    let lane = if N == 1 { 0 } else { select };
    let routed = demux_bin::demux_bin<N>(lane, push_valid, push_data);
    Output<N, W> {
        push_ready: pop_ready[lane+:u1],
        pop_valid_unstable: routed.out_valid,
        pop_data_unstable: routed.out_data,
    }
}

// Decode by lane equality rather than indexing or shifting by select.
fn matches_lanes<N: u32, W: u32>
    (select: bits[select_width(N)], valid: bool, data: bits[W], ready: bits[N]) -> bool {
    let result = flow_demux_select_unstable(select, valid, data, ready);
    let (ok, expected_ready) = for (i, (ok, any_ready)): (u32, (bool, bool)) in 0..N {
        let chosen = N == 1 || i == (select as u32);
        let valid_ok = result.pop_valid_unstable[i+:u1] == (chosen && valid);
        (
            ok && valid_ok && result.pop_data_unstable[i] == data,
            any_ready || (chosen && ready[i+:u1]),
        )
    }((true, false));
    ok && result.push_ready == expected_ready
}

#[quickcheck(exhaustive)]
fn qc_single(s: u1, v: bool, d: u4, r: u1) -> bool { matches_lanes(s, v, d, r) }

#[quickcheck(exhaustive)]
fn qc_pair(s: u1, v: bool, d: u3, r: u2) -> bool { matches_lanes(s, v, d, r) }

#[quickcheck(exhaustive)]
fn qc_spare(s: u2, v: bool, d: u4, r: u3) -> bool { matches_lanes(s, v, d, r) }

#[quickcheck]
fn qc_wide(s: u3, v: bool, d: bits[73], r: u5) -> bool { matches_lanes(s, v, d, r) }
