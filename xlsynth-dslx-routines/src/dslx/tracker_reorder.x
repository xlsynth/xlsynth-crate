// SPDX-License-Identifier: Apache-2.0

import tracker_sequence;

/// The sequence tracker owns every allocated ID until retirement.
/// pending marks completed IDs, and retire_id is the next ID in order.
pub struct State<N: u32> {
    seq: tracker_sequence::State<N>,
    retire_id: bits[ceillog2(N)],
    pending: bits[N],
}

/// Allocation and retirement offers and counts from the before-state.
pub struct Output<N: u32, ID_WIDTH: u32> {
    alloc_valid: bool,
    alloc_entry_id: bits[ID_WIDTH],
    dealloc_complete_valid: bool,
    dealloc_complete_entry_id: bits[ID_WIDTH],
    free_entry_count: bits[ceillog2(N + 1)],
    allocated_entry_count: bits[ceillog2(N + 1)],
}

/// Whether the oldest ID has completed, independent of retirement readiness.
/// An unused cursor encoding reads false and is unreachable after reset.
pub fn head_complete<N: u32>(state: State<N>) -> bool {
    (state.pending >> state.retire_id) as bool
}

/// Mark a previously allocated, unfinished ID complete on dealloc_valid.
/// Only the oldest live ID can retire, and only once its pending bit was
/// set on an earlier transition. Retirement frees the ID for later reuse.
pub fn transfer<N: u32, ID_WIDTH: u32 = {ceillog2(N)}>
    (state: State<N>, alloc_ready: bool, dealloc_valid: bool, dealloc_entry_id: bits[ID_WIDTH],
     dealloc_complete_ready: bool) -> (Output<N, ID_WIDTH>, State<N>) {
    const_assert!(N >= 2 && ID_WIDTH >= ceillog2(N));

    let complete = head_complete(state);
    let retire = complete && dealloc_complete_ready;
    let (alloc, seq) =
        tracker_sequence::transfer<N, 1, ID_WIDTH>(state.seq, alloc_ready, retire, 1);
    let ports = Output<N, ID_WIDTH> {
        alloc_valid: alloc.alloc_sendable,
        alloc_entry_id: alloc.alloc_entry_id[0],
        dealloc_complete_valid: complete,
        dealloc_complete_entry_id: state.retire_id as bits[ID_WIDTH],
        free_entry_count: alloc.free_entry_count,
        allocated_entry_count: alloc.allocated_entry_count,
    };
    let retire_id =
        if retire { tracker_sequence::advance<N, 1>(state.retire_id, 1) } else { state.retire_id };
    let pending = for (i, mask): (u32, bits[N]) in 0..N {
        // Compare the full input ID. Setting wins over clearing even for
        // an illegal duplicate completion of the retiring ID.
        let set = dealloc_valid && dealloc_entry_id == i as bits[ID_WIDTH];
        let clear = retire && state.retire_id == i as bits[ceillog2(N)];
        if set || clear { bit_slice_update(mask, i, set) } else { mask }
    }(state.pending);
    (ports, State<N> { seq, retire_id, pending })
}
