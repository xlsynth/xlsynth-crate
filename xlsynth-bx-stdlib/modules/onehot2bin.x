// SPDX-License-Identifier: Apache-2.0

fn min_width(n: u32) -> u32 { if n < 2 { 1 } else { 32 - clz(n - 1) } }

/// The binary lane index (Bedrock's out port) and its validity.
pub struct Output<W: u32> { out_data: bits[W], out_valid: bool }

/// Encodes a zero-or-one-hot mask, matching Bedrock RTL's br_enc_onehot2bin.
/// An empty mask gives index zero with out_valid clear. Selecting lane zero
/// gives the same index with out_valid set. A wider BIN_WIDTH zero-extends
/// the index. Bedrock requires callers to select at most one lane.
pub fn onehot2bin<N: u32, BIN_WIDTH: u32 = {min_width(N)}>(input: bits[N]) -> Output<BIN_WIDTH> {
    const_assert!(N >= 1 && BIN_WIDTH >= min_width(N) && BIN_WIDTH < 32);
    Output<BIN_WIDTH> { out_data: encode(input) as bits[BIN_WIDTH], out_valid: or_reduce(input) }
}

/// On a one-hot mask, decoding the reported index must reconstruct the input.
fn matches_onehot_index<N: u32, W: u32>(input: bits[N], output: Output<W>) -> bool {
    let index_ok = if input == 0 {
        output.out_data == 0
    } else {
        let multi_hot = (input & (input - 1)) != 0;
        multi_hot || (bits[N]:1 << output.out_data) == input
    };
    output.out_valid == (input != 0) && index_ok
}

#[quickcheck(exhaustive)]
fn qc_onehot2bin_1x1(input: u1) -> bool { matches_onehot_index<1, 1>(input, onehot2bin(input)) }

#[quickcheck(exhaustive)]
fn qc_onehot2bin_4x2(input: u4) -> bool { matches_onehot_index<4, 2>(input, onehot2bin(input)) }

#[quickcheck(exhaustive)]
fn qc_onehot2bin_5x3(input: u5) -> bool { matches_onehot_index<5, 3>(input, onehot2bin(input)) }

#[quickcheck(exhaustive)]
fn qc_onehot2bin_5x8(input: u5) -> bool { matches_onehot_index(input, onehot2bin<5, 8>(input)) }
