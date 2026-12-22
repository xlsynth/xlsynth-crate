// SPDX-License-Identifier: Apache-2.0

import bit_scans;
import priority_encoder;

/// A port count can include all n ports.
pub fn count_width(n: u32) -> u32 { 32 - clz(n) }

/// IDs range from zero to n - 1.
pub fn id_width(n: u32) -> u32 { count_width(n - 1) }

/// Minimum cycles from returning an ID to offering it for allocation.
pub fn latency(register_alloc: bool, bypass: bool) -> u32 {
    (register_alloc as u32) + (!bypass as u32)
}

/// Candidates for the allocation stage, in ascending ID order.
/// Keep the one-hot masks to remove the accepted prefix from the bitmap.
pub struct Offer<N: u32, A: u32, D: u32> {
    free_with_returns: bits[N],
    winners: bits[N][A],
    ids: bits[id_width(N)][A],
    sendable: bits[count_width(A)],
    returned: bits[count_width(D)],
}

/// Free bits exclude IDs already staged for allocation. Each valid return
/// must name a distinct, currently allocated ID. Bypass makes those IDs
/// eligible for selection immediately. Only valid ports contribute.
pub fn offer<N: u32, A: u32, D: u32, BYPASS: bool>
    (free: bits[N], dealloc_valid: bits[D], dealloc_entry_id: bits[id_width(N)][D])
    -> Offer<N, A, D> {
    const_assert!(N > A && A >= 1 && D >= 1);
    let free_with_returns = for (i, mask): (u32, bits[N]) in 0..D {
        let returned = if dealloc_valid[i+:u1] { bits[N]:1 << dealloc_entry_id[i] } else { 0 };
        mask | returned
    }(free);
    let eligible = if BYPASS { free_with_returns } else { free };
    let winners = priority_encoder::priority_encode<N, A>(eligible);
    let (valid, ids) = for (i, result): (u32, (bits[A], bits[id_width(N)][A])) in 0..A {
        let (valid, ids) = result;
        (bit_slice_update(valid, i, or_reduce(winners[i])), update(ids, i, encode(winners[i])))
    }((bits[A]:0, zero!<bits[id_width(N)][A]>()));
    Offer<N, A, D> {
        free_with_returns,
        winners,
        ids,
        sendable: bit_scans::count_set_bits(valid) as bits[count_width(A)],
        returned: bit_scans::count_set_bits(dealloc_valid) as bits[count_width(D)],
    }
}

/// Remove IDs taken by the allocation stage or, without staging, by the
/// caller. Taking a newly returned ID wins over setting its free bit.
pub fn next_free<N: u32, A: u32, D: u32>
    (candidates: Offer<N, A, D>, receivable: bits[count_width(A)]) -> bits[N] {
    let taken = for (i, mask): (u32, bits[N]) in 0..A {
        mask | (if i < (receivable as u32) { candidates.winners[i] } else { 0 })
    }(bits[N]:0);
    candidates.free_with_returns & !taken
}
