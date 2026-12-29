// SPDX-License-Identifier: Apache-2.0

import std;

/// Rotates whole symbols like Bedrock's br_shift_rotate. Left moves input i
/// to (i + rotate) % N, right moves it to (i - rotate) % N. Lane zero is
/// the low symbol on the packed bus; reverse the array at each DSLX cast.
///
/// Callers must keep rotate <= MAX_ROTATE. Spare codes follow the RTL
/// datapath, including fixed-width subtraction for right rotations.
pub fn shift_rotate<MAX_ROTATE: u32, N: u32, W: u32>
    (inputs: bits[W][N], right: bool, rotate: bits[std::clog2(MAX_ROTATE + 1)]) -> bits[W][N] {
    const_assert!(N >= 2 && W >= 1 && MAX_ROTATE >= 1);
    type Amount = bits[std::clog2(N)];
    type ModWidth = bits[std::clog2(std::max(MAX_ROTATE, N) + 1)];
    let amount = if MAX_ROTATE >= N {
        ((rotate as ModWidth) % (N as ModWidth)) as Amount
    } else {
        rotate as Amount
    };
    let left = if right && amount != 0 { (N as Amount) - amount } else { amount };
    for (i, lanes): (u32, bits[W][N]) in u32:0..std::clog2(N) {
        // Wrap the high symbols around to the low end at each selected stage.
        let rotated = array_slice(lanes ++ lanes, N - (u32:1 << i), lanes);
        if left[i+:u1] { rotated } else { lanes }
    }(inputs)
}

/// Check the source index for each output lane without using barrel stages.
fn matches_lanes<MAX_ROTATE: u32, N: u32, W: u32>
    (inputs: bits[W][N], right: bool, rotate: bits[std::clog2(MAX_ROTATE + 1)]) -> bool {
    let result = shift_rotate<MAX_ROTATE>(inputs, right, rotate);
    let raw = rotate as u32;
    let offset = if !right {
        N - raw % N
    } else if MAX_ROTATE < N && raw > N {
        // An out-of-range code underflows the RTL's clog2(N)-bit subtract.
        raw + N - (u32:1 << std::clog2(N))
    } else {
        raw % N
    };
    for (i, ok): (u32, bool) in 0..N {
        ok && result[i] == inputs[(i + offset) % N]
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_shift_rotate_2x1(inputs: u1[2], right: bool, rotate: u1) -> bool {
    matches_lanes<1>(inputs, right, rotate)
}

// A right rotation by one needs the two-place left stage despite the one-bit count.
#[quickcheck(exhaustive)]
fn qc_shift_rotate_narrow_count(inputs: u1[3], right: bool, rotate: u1) -> bool {
    matches_lanes<1>(inputs, right, rotate)
}

// Four needs three bits before reducing modulo three.
#[quickcheck(exhaustive)]
fn qc_shift_rotate_mod_width(inputs: u1[3], right: bool, rotate: u3) -> bool {
    matches_lanes<4>(inputs, right, rotate)
}

#[quickcheck(exhaustive)]
fn qc_shift_rotate_5x1(inputs: u1[5], right: bool, rotate: u3) -> bool {
    matches_lanes<4>(inputs, right, rotate)
}

#[quickcheck]
fn qc_shift_rotate_5x8(inputs: u8[5], right: bool, rotate: u4) -> bool {
    matches_lanes<12>(inputs, right, rotate)
}

#[test]
fn rotates_whole_symbols_test() {
    let inputs = u8[5]:[0x12, 0x34, 0x56, 0x78, 0x9a];
    assert_eq(shift_rotate<2>(inputs, false, u2:2), u8[5]:[0x78, 0x9a, 0x12, 0x34, 0x56]);
    assert_eq(shift_rotate<12>(inputs, true, u4:12), u8[5]:[0x56, 0x78, 0x9a, 0x12, 0x34]);
}
