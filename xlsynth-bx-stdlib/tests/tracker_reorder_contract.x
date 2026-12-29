// SPDX-License-Identifier: Apache-2.0

import tracker_reorder as reorder;

/// Live IDs occupy a circular interval starting at the retirement cursor.
fn live_ids<N: u32>(head: u32, used: u32) -> bits[N] {
    for (i, live): (u32, bits[N]) in 0..N {
        bit_slice_update(live, i, (i + N - head) % N < used)
    }(bits[N]:0)
}

fn preserves_ownership<N: u32, W: u32>
    (s: reorder::State<N>, ready: bool, valid: bool, id: bits[W], accept: bool) -> bool {
    let (ports, next) = reorder::transfer<N, W>(s, ready, valid, id, accept);
    let head = s.retire_id as u32;
    let free = s.seq.free_count as u32;
    let used = N - free;
    let tail = (head + used) % N;
    let live = live_ids<N>(head, used);
    let marked = if valid { bits[N]:1 << id } else { 0 };
    let legal = head < N && free <= N && s.seq.next_id as u32 == tail && (s.pending & !live) == 0 &&
                (!valid || (marked & live & !s.pending) != 0);

    let first = bits[N]:1 << head;
    let done = (first & s.pending) != 0;
    let retire = done && accept;
    let removed = if retire { first } else { 0 };

    // Check the bitmap and cursor without assuming legal completions or
    // consistent allocation state. Marking a bit takes precedence over clearing.
    let next_head = next.retire_id as u32;
    let cursor_ok =
        next_head == (if retire { (head + 1) % N } else { head }) && (head >= N || next_head < N);
    let completion_ok = ports.dealloc_complete_valid == done &&
                        ports.dealloc_complete_entry_id == head as bits[W] &&
                        next.pending == ((s.pending & !removed) | marked);

    let offer = free != 0;
    let take = offer && ready;
    let candidate = bits[N]:1 << tail;
    let added = if take { candidate } else { 0 };
    let next_used = used + (take as u32) - (retire as u32);
    let next_live = live_ids<N>(next_head, next_used);
    let ownership_ok = ports.alloc_valid == offer && ports.alloc_entry_id == tail as bits[W] &&
                       (!offer || (candidate & live) == 0) &&
                       next_live == ((live & !removed) | added) && (next.pending & !next_live) == 0 &&
                       next.seq.next_id as u32 == (next_head + next_used) % N;
    let counts_ok = ports.free_entry_count as u32 == free &&
                    ports.allocated_entry_count as u32 == used &&
                    next.seq.free_count as u32 + next_used == N;
    cursor_ok && completion_ok && (!legal || (ownership_ok && counts_ok))
}

#[quickcheck(exhaustive)]
fn qc_default(s: reorder::State<2>, ready: bool, valid: bool, id: u1, accept: bool) -> bool {
    preserves_ownership<2, 1>(s, ready, valid, id, accept)
}

#[quickcheck(exhaustive)]
fn qc_three(s: reorder::State<3>, ready: bool, valid: bool, id: u2, accept: bool) -> bool {
    preserves_ownership<3, 2>(s, ready, valid, id, accept)
}

#[quickcheck]
fn qc_four(s: reorder::State<4>, ready: bool, valid: bool, id: u2, accept: bool) -> bool {
    preserves_ownership<4, 2>(s, ready, valid, id, accept)
}

#[quickcheck]
fn qc_wide_ids(s: reorder::State<5>, ready: bool, valid: bool, id: u8, accept: bool) -> bool {
    preserves_ownership<5, 8>(s, ready, valid, id, accept)
}
