// SPDX-License-Identifier: Apache-2.0

import tracker_sequence as seq;

/// In circular order, the live IDs start at oldest and end just before
/// cursor. Check disjointness before retiring even a single ID.
fn preserves_live_interval<N: u32, A: u32, W: u32>
    (state: seq::State<N>, receivable: bits[ceillog2(A + 1)], valid: bool,
     size: bits[ceillog2(A + 1)]) -> bool {
    let cursor = state.next_id as u32;
    let free = state.free_count as u32;
    let live = N - free;
    let returned = if valid { size as u32 } else { 0 };
    let legal =
        cursor < N && free <= N && (!valid || returned > 0) && returned <= A && returned <= live;

    let (ports, next) = seq::transfer<N, A, W>(state, receivable, valid, size);
    let offered = if free < A { free } else { A };
    let taken = if (receivable as u32) < offered { receivable as u32 } else { offered };
    let oldest = (cursor + free) % N;
    let ids_ok = for (i, ok): (u32, bool) in 0..A {
        let id = ports.alloc_entry_id[i];
        let distance = ((id as u32) + N - oldest) % N;
        ok && id == ((cursor + i) % N) as bits[W] && (i >= offered || distance >= live)
    }(true);
    let counts_ok = ports.alloc_sendable as u32 == offered && ports.free_entry_count as u32 == free &&
                    ports.allocated_entry_count as u32 == live &&
                    next.free_count as u32 + (live - returned + taken) == N;
    let next_oldest = (next.next_id as u32 + next.free_count as u32) % N;
    let order_ok =
        next.next_id as u32 == (cursor + taken) % N && next_oldest == (oldest + returned) % N;
    !legal || (ids_ok && counts_ok && order_ok)
}

#[quickcheck(exhaustive)]
fn qc_default(s: seq::State<2>, take: u1, valid: bool, size: u1) -> bool {
    preserves_live_interval<2, 1, 1>(s, take, valid, size)
}

#[quickcheck(exhaustive)]
fn qc_odd_full_ring(s: seq::State<3>, take: u2, valid: bool, size: u2) -> bool {
    preserves_live_interval<3, 3, 2>(s, take, valid, size)
}

#[quickcheck(exhaustive)]
fn qc_even_full_ring(s: seq::State<4>, take: u3, valid: bool, size: u3) -> bool {
    preserves_live_interval<4, 4, 2>(s, take, valid, size)
}

#[quickcheck(exhaustive)]
fn qc_wide_ids(s: seq::State<5>, take: u2, valid: bool, size: u2) -> bool {
    preserves_live_interval<5, 2, 8>(s, take, valid, size)
}
