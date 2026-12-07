// SPDX-License-Identifier: Apache-2.0

import std;

/// Combinational population count, matching Bedrock RTL's br_enc_countones.
/// Every input bit contributes. The result must represent N itself, including
/// when N is a power of two. Narrowing the sum loses no significant bits.
pub fn countones<N: u32>(input: bits[N]) -> bits[std::clog2(N + 1)] {
    const_assert!(N >= 1);
    std::popcount(input) as bits[std::clog2(N + 1)]
}

/// Independently check the count by clearing the lowest set bit each step.
/// The word must first become empty after exactly the reported number of steps.
fn matches_count<N: u32>(input: bits[N], count: u32) -> bool {
    let (_, ok) = for (i, (remaining, ok)) in u32:0..N {
        (remaining & (remaining - 1), ok && ((remaining != 0) == (i < count)))
    }((input, true));
    ok && count <= N
}

#[quickcheck(exhaustive)]
fn qc_countones_1(input: u1) -> bool { matches_count(input, countones(input) as u32) }

#[quickcheck(exhaustive)]
fn qc_countones_5(input: u5) -> bool { matches_count(input, countones(input) as u32) }

#[quickcheck(exhaustive)]
fn qc_countones_8(input: u8) -> bool { matches_count(input, countones(input) as u32) }

#[test]
fn countones_wide_test() {
    assert_eq(countones(!u64:0), u7:64);
    assert_eq(countones(bits[65]:0x1_0000_0000_0000_0001), u7:2);
}
