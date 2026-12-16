// SPDX-License-Identifier: Apache-2.0

/// The next ID to allocate and the number of free IDs in the ring.
pub struct State<N: u32> { next_id: bits[ceillog2(N)], free_count: bits[ceillog2(N + 1)] }

/// Counts and candidate IDs describe the before-state. Only the accepted
/// prefix of alloc_entry_id becomes live.
pub struct Output<N: u32, A: u32, ID_WIDTH: u32> {
    alloc_sendable: bits[ceillog2(A + 1)],
    alloc_entry_id: bits[ID_WIDTH][A],
    free_entry_count: bits[ceillog2(N + 1)],
    allocated_entry_count: bits[ceillog2(N + 1)],
}

/// Advance a cursor modulo N by an offset at most A, where 1 <= A <= N.
/// Match Bedrock's intermediate width even for unused cursor encodings.
pub fn advance<N: u32, A: u32>
    (cursor: bits[ceillog2(N)], offset: bits[ceillog2(A + 1)]) -> bits[ceillog2(N)] {
    type Sum = bits[ceillog2(N + A)];
    let sum = (cursor as Sum) + (offset as Sum);
    let wrap = if sum >= N as Sum { N as Sum } else { 0 };
    (sum - wrap) as bits[ceillog2(N)]
}

/// Allocate min(alloc_receivable, alloc_sendable) consecutive IDs modulo N.
/// A valid deallocation retires the oldest dealloc_size live IDs. Its size
/// must be positive and at most both A and the current allocated count.
/// Returned IDs become available on the next transition.
pub fn transfer<N: u32, A: u32, ID_WIDTH: u32 = {ceillog2(N)}>
    (state: State<N>, alloc_receivable: bits[ceillog2(A + 1)], dealloc_valid: bool,
     dealloc_size: bits[ceillog2(A + 1)]) -> (Output<N, A, ID_WIDTH>, State<N>) {
    const_assert!(N >= 2 && A >= 1 && A <= N && ID_WIDTH >= ceillog2(N));
    type Count = bits[ceillog2(N + 1)];
    type Size = bits[ceillog2(A + 1)];
    let sendable = if state.free_count > A as Count { A as Size } else { state.free_count as Size };
    let ids = for (i, ids): (u32, bits[ID_WIDTH][A]) in 0..A {
        let id = if i == 0 { state.next_id } else { advance<N, A>(state.next_id, i as Size) };
        update(ids, i, id as bits[ID_WIDTH])
    }(zero!<bits[ID_WIDTH][A]>());
    let ports = Output<N, A, ID_WIDTH> {
        alloc_sendable: sendable,
        alloc_entry_id: ids,
        free_entry_count: state.free_count,
        allocated_entry_count: (N as Count) - state.free_count,
    };

    let take = if alloc_receivable < sendable { alloc_receivable } else { sendable };
    // Allocating a full ring spends N free IDs without enabling the cursor.
    let next_id = if take != 0 && (A < N || take != N as Size) {
        advance<N, A>(state.next_id, take)
    } else {
        state.next_id
    };
    let returned = if dealloc_valid { dealloc_size as Count } else { 0 };
    let free_count = if dealloc_valid || take != 0 {
        state.free_count + returned - (take as Count)
    } else {
        state.free_count
    };
    (ports, State<N> { next_id, free_count })
}
