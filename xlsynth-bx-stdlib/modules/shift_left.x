// SPDX-License-Identifier: Apache-2.0

import std;

pub struct Output<N: u32, W: u32> { out_valid: bool, out_data: bits[W][N] }

/// Shifts whole symbols toward higher lane indices, matching Bedrock's br_shift_left.
/// Array index i names Bedrock lane i, with lane zero at the low end of the
/// packed bus. A DSLX cast puts index zero at the high end, so reverse the
/// array at each boundary when casting to or from Bedrock's packed bits.
///
/// Even when shift exceeds MAX_SHIFT, the datapath shifts by the encoded
/// amount and fills vacated lanes with fill.
pub fn shift_left<MAX_SHIFT: u32, N: u32, W: u32>
    (inputs: bits[W][N], shift: bits[std::clog2(MAX_SHIFT + 1)], fill: bits[W]) -> Output<N, W> {
    const_assert!(N >= 2 && W >= 1 && MAX_SHIFT >= 1 && MAX_SHIFT < N);
    let padding = bits[W][N]:[fill, ...];
    let out_data = for (i, lanes): (u32, bits[W][N]) in u32:0..std::clog2(MAX_SHIFT + 1) {
        // Each stage selects either the current lanes or a fixed window
        // starting 2^i symbols back in the padding.
        let shifted = array_slice(padding ++ lanes, N - (u32:1 << i), lanes);
        if shift[i+:u1] { shifted } else { lanes }
    }(inputs);
    Output<N, W> { out_valid: (shift as u32) <= MAX_SHIFT, out_data }
}

/// Check each destination directly against its source, including invalid shifts.
fn matches_lanes<MAX_SHIFT: u32, N: u32, W: u32>
    (inputs: bits[W][N], shift: bits[std::clog2(MAX_SHIFT + 1)], fill: bits[W]) -> bool {
    let result = shift_left<MAX_SHIFT>(inputs, shift, fill);
    let amount = shift as u32;
    for (i, ok): (u32, bool) in 0..N {
        let expected = if i < amount { fill } else { inputs[i - amount] };
        ok && result.out_data[i] == expected
    }(result.out_valid == (amount <= MAX_SHIFT))
}

#[quickcheck(exhaustive)]
fn qc_shift_left_2x1(inputs: u1[2], shift: u1, fill: u1) -> bool {
    matches_lanes<1>(inputs, shift, fill)
}

#[quickcheck(exhaustive)]
fn qc_shift_left_4x2(inputs: u2[4], shift: u2, fill: u2) -> bool {
    matches_lanes<2>(inputs, shift, fill)
}

#[quickcheck]
fn qc_shift_left_5x8(inputs: u8[5], shift: u3, fill: u8) -> bool {
    matches_lanes<4>(inputs, shift, fill)
}
