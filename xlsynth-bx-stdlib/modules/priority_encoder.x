// SPDX-License-Identifier: Apache-2.0

import bit_scans;

/// Returns up to K one-hot grants in priority order, with zeroes for unfilled slots.
///
/// Matches Bedrock RTL's br_enc_priority_encoder. The lowest requested bit
/// wins first by default. Set MSB_FIRST to give the highest bit priority.
/// All request masks are valid. Bedrock's MaxInHot parameter bounds the
/// caller's input for assertions and has no effect on the grants.
pub fn priority_encode<N: u32, K: u32, MSB_FIRST: bool = {false}>(requests: bits[N]) -> bits[N][K] {
    const_assert!(K >= u32:1 && K <= N);
    let (_, grants) = for (slot, state): (u32, (bits[N], bits[N][K])) in u32:0..K {
        let (remaining, grants) = state;
        // Shift the inclusive prefix so each bit sees only higher-priority requests.
        let higher = if MSB_FIRST {
            bit_scans::prefix_or_msb(remaining) >> u32:1
        } else {
            bit_scans::prefix_or_lsb(remaining) << u32:1
        };
        let winner = remaining & !higher;
        (remaining & !winner, update(grants, slot, winner))
    }((requests, zero!<bits[N][K]>()));
    grants
}

/// Bedrock's br_enc_priority_dynamic. Starting just after the one-hot lowest_prio,
/// visit lanes in increasing order, wrapping at N. Slot zero has highest priority.
/// Each result is one-hot, with zeroes in any unfilled slots.
pub fn priority_encode_dynamic<N: u32, K: u32>
    (requests: bits[N], lowest_prio: bits[N]) -> bits[N][K] {
    const_assert!(N >= 2 && K >= 1 && K <= N);
    let wrapped = bit_scans::prefix_or_msb(lowest_prio);

    // Lane zero is always in the wrapped group. Put the others first in
    // the LSB-first encoder, then fold both groups back onto the same lanes.
    let first = requests & !wrapped;
    let ordered = (requests & wrapped) ++ first[1:];
    let winners = priority_encode<{2 * N - 1}, K>(ordered);
    for (slot, grants): (u32, bits[N][K]) in 0..K {
        let winner = winners[slot];
        let lane = winner[(N - 1)+:bits[N]] | ((winner as bits[N]) << 1);
        update(grants, slot, lane)
    }(zero!<bits[N][K]>())
}

/// Checks each grant bit against the number of higher-priority requests.
fn grants_match_rank<N: u32, K: u32, MSB_FIRST: bool>(requests: bits[N]) -> bool {
    let grants = priority_encode<N, K, MSB_FIRST>(requests);
    let (_, valid) = for (i, state): (u32, (u32, bool)) in u32:0..N {
        let (higher_count, valid) = state;
        let index = if MSB_FIRST { N - u32:1 - i } else { i };
        let requested = requests[index+:u1];
        let valid = for (slot, valid): (u32, bool) in u32:0..K {
            let expected = requested && higher_count == slot;
            valid && grants[slot][index+:u1] == expected
        }(valid);
        (higher_count + (requested as u32), valid)
    }((u32:0, true));
    valid
}

#[quickcheck(exhaustive)]
fn qc_priority_1_of_1(requests: u1) -> bool {
    grants_match_rank<1, 1, false>(requests) && grants_match_rank<1, 1, true>(requests)
}

#[quickcheck(exhaustive)]
fn qc_priority_1_of_7(requests: u7) -> bool {
    grants_match_rank<7, 1, false>(requests) && grants_match_rank<7, 1, true>(requests)
}

#[quickcheck(exhaustive)]
fn qc_priority_3_of_7(requests: u7) -> bool {
    grants_match_rank<7, 3, false>(requests) && grants_match_rank<7, 3, true>(requests)
}

#[quickcheck(exhaustive)]
fn qc_priority_default_is_lsb_first(requests: u7) -> bool {
    priority_encode<7, 3>(requests) == priority_encode<7, 3, false>(requests)
}

#[quickcheck(exhaustive)]
fn qc_priority_7_of_7(requests: u7) -> bool {
    grants_match_rank<7, 7, false>(requests) && grants_match_rank<7, 7, true>(requests)
}

#[quickcheck(exhaustive)]
fn qc_priority_4_of_16(requests: u16) -> bool {
    grants_match_rank<16, 4, false>(requests) && grants_match_rank<16, 4, true>(requests)
}
