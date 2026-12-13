// SPDX-License-Identifier: Apache-2.0

import arb_fixed;
import mux_onehot;

pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid_unstable: bool,
    pop_data_unstable: bits[W],
}

/// Bedrock's br_flow_mux_fixed offers the lowest-index valid word without buffering.
/// pop_ready reaches every lane up to and including the winner, or all lanes
/// when idle. Only a valid lane transfers. A new lower index can preempt a stalled
/// offer, so callers needing a stable word under backpressure must buffer it.
/// An idle single lane passes its data through; an idle multi-lane mux drives zero.
pub fn flow_mux_fixed<N: u32, W: u32>
    (push_valid: bits[N], push_data: bits[W][N], pop_ready: bool) -> Output<N, W> {
    let eligible = arb_fixed::can_grant(push_valid);
    Output<N, W> {
        push_ready: if pop_ready { eligible } else { 0 },
        pop_valid_unstable: or_reduce(push_valid),
        pop_data_unstable: mux_onehot::mux_onehot(eligible & push_valid, push_data),
    }
}

// Scan until the first valid word, checking ready before consuming each lane.
fn matches_scan<N: u32, W: u32>(valid: bits[N], data: bits[W][N], ready: bool) -> bool {
    let result = flow_mux_fixed(valid, data, ready);
    let idle = if N == 1 { data[0] } else { bits[W]:0 };
    let (ok, seen, word) = for (i, (ok, seen, word)): (u32, (bool, bool, bits[W])) in 0..N {
        let v = valid[i+:u1];
        let matches = result.push_ready[i+:u1] == (ready && !seen);
        (ok && matches, seen || v, if v && !seen { data[i] } else { word })
    }((true, false, idle));
    ok && result.pop_valid_unstable == seen && result.pop_data_unstable == word
}

#[quickcheck(exhaustive)]
fn qc_single(valid: u1, data: u4[1], ready: bool) -> bool { matches_scan(valid, data, ready) }

#[quickcheck(exhaustive)]
fn qc_three(valid: u3, data: u2[3], ready: bool) -> bool { matches_scan(valid, data, ready) }

#[quickcheck]
fn qc_wide(valid: u8, data: u32[8], ready: bool) -> bool { matches_scan(valid, data, ready) }
