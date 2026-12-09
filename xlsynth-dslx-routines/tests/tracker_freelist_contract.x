// SPDX-License-Identifier: Apache-2.0

import tracker_freelist as tracker;
import tracker_freelist_model as model;

/// Check selection and bitmap updates for arbitrary inputs, even duplicate
/// returns and unused ID or capacity encodings. Ownership is a clocked property.
fn matches_scan<N: u32, A: u32, D: u32, BYPASS: bool>
    (free: bits[N], valid: bits[D], ids: bits[tracker::id_width(N)][D],
     space: bits[tracker::count_width(A)]) -> bool {
    let candidates = tracker::offer<N, A, D, BYPASS>(free, valid, ids);
    let after_returns = free | model::returns<N, D>(valid, ids);
    let (count, ordered) = model::pick<N, A>(if BYPASS { after_returns } else { free });
    let taken = if space < count { space } else { count };
    let remaining = after_returns & !model::taken<N, A>(taken, ordered);
    candidates.sendable == count && candidates.ids == ordered &&
    (candidates.returned as u32) == model::size(valid) &&
    tracker::next_free<N, A, D>(candidates, space) == remaining
}

#[quickcheck(exhaustive)]
fn qc_single(free: u2, valid: u1, ids: u1[1], space: u1) -> bool {
    matches_scan<2, 1, 1, false>(free, valid, ids, space) &&
    matches_scan<2, 1, 1, true>(free, valid, ids, space)
}

#[quickcheck]
fn qc_many_returns(free: u3, valid: u4, ids: u2[4], space: u2) -> bool {
    matches_scan<3, 2, 4, false>(free, valid, ids, space) &&
    matches_scan<3, 2, 4, true>(free, valid, ids, space)
}

#[quickcheck]
fn qc_many_allocations(free: u9, valid: u2, ids: u4[2], space: u3) -> bool {
    matches_scan<9, 4, 2, false>(free, valid, ids, space) &&
    matches_scan<9, 4, 2, true>(free, valid, ids, space)
}
