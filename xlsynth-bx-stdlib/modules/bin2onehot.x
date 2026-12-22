// SPDX-License-Identifier: Apache-2.0

import std;

/// Decodes a binary lane index, matching Bedrock RTL's br_enc_bin2onehot.
/// Lane zero is the least significant bit. When in_valid is clear, all lanes
/// are clear. Bedrock requires a valid index to be below N; spare encodings
/// also produce zero in its datapath, even when BIN_WIDTH exceeds the minimum.
pub fn bin2onehot<N: u32, BIN_WIDTH: u32 = {std::max(std::clog2(N), 1)}>
    (input: bits[BIN_WIDTH], in_valid: bool) -> bits[N] {
    const_assert!(N >= 1 && BIN_WIDTH >= std::max(std::clog2(N), 1));
    (in_valid as bits[N]) << input
}

/// Compare each output bit with a full-width equality, independent of the shift.
fn matches_lanes<N: u32, W: u32>(input: bits[W], in_valid: bool, output: bits[N]) -> bool {
    for (lane, ok): (u32, bool) in 0..N {
        let selected = in_valid && input == (lane as bits[W]);
        ok && output[lane+:u1] == selected
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_bin2onehot_1x1(input: u1, valid: bool) -> bool {
    matches_lanes(input, valid, bin2onehot<1>(input, valid))
}

#[quickcheck(exhaustive)]
fn qc_bin2onehot_4x2(input: u2, valid: bool) -> bool {
    matches_lanes(input, valid, bin2onehot<4>(input, valid))
}

#[quickcheck(exhaustive)]
fn qc_bin2onehot_5x3(input: u3, valid: bool) -> bool {
    matches_lanes(input, valid, bin2onehot<5>(input, valid))
}

#[quickcheck]
fn qc_bin2onehot_5x33(input: u33, valid: bool) -> bool {
    matches_lanes(input, valid, bin2onehot<5, 33>(input, valid))
}
