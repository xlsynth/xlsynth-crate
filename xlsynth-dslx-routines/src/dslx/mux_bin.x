// SPDX-License-Identifier: Apache-2.0

import std;

/// The Bedrock ports out and out_valid.
pub struct Output<W: u32> { out_data: bits[W], out_valid: bool }

pub fn select_width(n: u32) -> u32 { std::max(std::clog2(n), 1) }

/// Selects a lane by binary index, matching Bedrock RTL's br_mux_bin.
/// Unused select encodings give zero and clear out_valid. A single lane
/// takes a one-bit select, so only select zero returns the input.
pub fn mux_bin<N: u32, W: u32>(select: bits[select_width(N)], inputs: bits[W][N]) -> Output<W> {
    const_assert!(N >= 1 && W >= 1);
    let out_valid = (select as u32) < N;
    let out_data = if out_valid { inputs[select] } else { 0 };
    Output<W> { out_data, out_valid }
}

/// Decode each lane independently to check both outputs for every selector.
fn matches_lane_decode<N: u32, W: u32>(select: bits[select_width(N)], inputs: bits[W][N]) -> bool {
    let expected = for (lane, result): (u32, Output<W>) in 0..N {
        if lane == (select as u32) {
            Output<W> { out_data: inputs[lane], out_valid: true }
        } else {
            result
        }
    }(zero!<Output<W>>());
    mux_bin(select, inputs) == expected
}

#[quickcheck(exhaustive)]
fn qc_mux_bin_1x8(select: u1, inputs: u8[1]) -> bool { matches_lane_decode(select, inputs) }

#[quickcheck(exhaustive)]
fn qc_mux_bin_3x2(select: u2, inputs: u2[3]) -> bool { matches_lane_decode(select, inputs) }

#[quickcheck(exhaustive)]
fn qc_mux_bin_4x2(select: u2, inputs: u2[4]) -> bool { matches_lane_decode(select, inputs) }

#[quickcheck]
fn qc_mux_bin_5x32(select: u3, inputs: u32[5]) -> bool { matches_lane_decode(select, inputs) }
