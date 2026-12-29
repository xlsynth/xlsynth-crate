// SPDX-License-Identifier: Apache-2.0

pub struct Output<N: u32, W: u32> { out_valid: bits[N], out_data: bits[W][N] }

/// Matches Bedrock RTL's br_demux_onehot. The selector must be one-hot
/// or zero. Every lane carries the input word, even when none is valid.
pub fn demux_onehot<N: u32, W: u32>
    (select: bits[N], in_valid: bool, input: bits[W]) -> Output<N, W> {
    const_assert!(N >= 1 && W >= 1);
    let out_valid = if in_valid { select } else { bits[N]:0 };
    Output<N, W> { out_valid, out_data: [input, ...] }
}

/// Check every lane, including idle data and the raw datapath's response
/// to a selector with multiple bits set.
fn matches_lanes<N: u32, W: u32>(select: bits[N], valid: bool, input: bits[W]) -> bool {
    let result = demux_onehot(select, valid, input);
    for (i, ok): (u32, bool) in 0..N {
        let expected = valid && select[i+:u1];
        ok && result.out_valid[i+:u1] == expected && result.out_data[i] == input
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_demux_onehot_1x1(select: u1, valid: bool, input: u1) -> bool {
    matches_lanes(select, valid, input)
}

#[quickcheck(exhaustive)]
fn qc_demux_onehot_3x4(select: u3, valid: bool, input: u4) -> bool {
    matches_lanes(select, valid, input)
}

#[quickcheck(exhaustive)]
fn qc_demux_onehot_4x8(select: u4, valid: bool, input: u8) -> bool {
    matches_lanes(select, valid, input)
}

#[quickcheck]
fn qc_demux_onehot_5x65(select: u5, valid: bool, input: bits[65]) -> bool {
    matches_lanes(select, valid, input)
}
