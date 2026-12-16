// SPDX-License-Identifier: Apache-2.0

import bin2onehot;
import std;

/// Bit i of out_valid qualifies out_data[i], with lane zero in the low bit.
pub struct Output<N: u32, W: u32> { out_valid: bits[N], out_data: bits[W][N] }

fn select_width(n: u32) -> u32 { std::max(std::clog2(n), 1) }

/// Bedrock's br_demux_bin broadcasts the input even to invalid lanes.
/// Only the valid bit is demultiplexed. Bedrock requires select < N when
/// in_valid is set; spare encodings also clear all valid bits in the RTL.
pub fn demux_bin<N: u32, W: u32>
    (select: bits[select_width(N)], in_valid: bool, input: bits[W]) -> Output<N, W> {
    const_assert!(N >= 1 && W >= 1);
    Output<N, W> { out_valid: bin2onehot::bin2onehot<N>(select, in_valid), out_data: [input, ...] }
}

fn matches_lanes<N: u32, W: u32>
    (select: bits[select_width(N)], in_valid: bool, input: bits[W]) -> bool {
    let result = demux_bin<N>(select, in_valid, input);
    for (lane, ok): (u32, bool) in 0..N {
        let expected_valid = in_valid && (select as u32) == lane;
        ok && result.out_valid[lane+:u1] == expected_valid && result.out_data[lane] == input
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_demux_bin_1x1(select: u1, valid: bool, input: u1) -> bool {
    matches_lanes<1>(select, valid, input)
}

#[quickcheck(exhaustive)]
fn qc_demux_bin_3x4(select: u2, valid: bool, input: u4) -> bool {
    matches_lanes<3>(select, valid, input)
}

#[quickcheck(exhaustive)]
fn qc_demux_bin_4x8(select: u2, valid: bool, input: u8) -> bool {
    matches_lanes<4>(select, valid, input)
}

#[quickcheck]
fn qc_demux_bin_5x65(select: u3, valid: bool, input: bits[65]) -> bool {
    matches_lanes<5>(select, valid, input)
}
