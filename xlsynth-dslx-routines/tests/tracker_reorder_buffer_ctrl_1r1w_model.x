// SPDX-License-Identifier: Apache-2.0

import fifo_flops_model;
import tracker_reorder_buffer_ctrl_1r1w as ctrl;

/// One allocation-order queue including responses whose IDs have been freed.
/// The issued prefix no longer owns IDs. The suffix owns consecutive IDs
/// starting at head. A completion writes exactly one position in the suffix.
pub struct Queue<N: u32, W: u32, L: u32> {
    count: u32,
    issued: u32,
    head: u32,
    done: bits[N + L + 2],
    words: bits[W][N + L + 2],
    ram: bits[W][N],
    reads: bits[L],
    samples: bits[W * L],
}

/// Discard outstanding requests. No RAM or payload initialization is needed.
pub fn reset_queue<N: u32, W: u32, L: u32>(q: Queue<N, W, L>) -> Queue<N, W, L> {
    Queue<N, W, L> { count: 0, issued: 0, head: 0, done: 0, reads: 0, ..q }
}

/// Find the allocation currently owning id, skipping earlier uses of that ID.
fn position<N: u32, W: u32, L: u32>(q: Queue<N, W, L>, id: u32) -> u32 {
    q.issued + (if id < q.head { id + N } else { id }) - q.head
}

/// A completion must name a previously allocated, unfinished entry.
pub fn legal<N: u32, I: u32, W: u32, L: u32>(q: Queue<N, W, L>, id: bits[I]) -> bool {
    let pos = position(q, id as u32);
    id <= (N - 1) as bits[I] && pos < q.count && !q.done[pos+:u1]
}

/// Buffered responses precede all in-flight RAM reads.
fn buffered<N: u32, W: u32, L: u32>(q: Queue<N, W, L>) -> u32 {
    for (i, n): (u32, u32) in 0..L {
        n - (((q.reads >> i) as bool) as u32)
    }(q.issued)
}

/// Allocation follows the current owners, wrapping at the end of the ID space.
fn tail<N: u32, W: u32, L: u32>(q: Queue<N, W, L>) -> u32 {
    let id = q.head + q.count - q.issued;
    if id >= N { id - N } else { id }
}

/// Every issued read reserves one of L + 2 positions until pop. A pop
/// frees that position for the following cycle. The external RAM samples
/// at issue, even if a new owner overwrites the same row before return.
pub fn step<N: u32, I: u32, W: u32, L: u32, P: bool>
    (q: Queue<N, W, L>, enable_reads: bool, alloc_ready: bool, valid: bool, id: bits[I],
     data: bits[W], pop_ready: bool, idle: bits[W])
    -> (Queue<N, W, L>, ctrl::Output<N, I, W>, bool, bits[W]) {
    const D = L + 2;
    let offer = q.count - q.issued < N;
    let alloc = offer && alloc_ready;
    let issue = enable_reads && q.issued < D && q.issued < q.count && q.done[q.issued+:u1];
    let reads = q.reads ++ issue;
    let samples = q.samples ++ q.ram[q.head];
    let returning = reads[L+:u1];
    let response = if returning { samples[(W * L)+:bits[W]] } else { idle };
    let present = buffered(q) != 0 || (!P && enable_reads && returning);
    let pop = present && pop_ready;
    let expected = ctrl::Output<N, I, W> {
        alloc_valid: offer,
        alloc_entry_id: tail(q) as bits[I],
        reordered_resp_pop_valid: present,
        reordered_resp_pop_data: q.words[0],
        resp_pending: q.count != 0,
        ram_wr_valid: valid,
        ram_wr_addr: id as bits[ceillog2(N)],
        ram_wr_data: data,
        ram_rd_addr_valid: issue,
        ram_rd_addr: q.head as bits[ceillog2(N)],
    };

    let pos = position(q, id as u32);
    let done = if alloc { bit_slice_update(q.done, q.count, false) } else { q.done };
    let done = if valid { bit_slice_update(done, pos, true) } else { done };
    let words = if valid { update(q.words, pos, data) } else { q.words };
    let shifted = for (i, a): (u32, bits[W][N + D]) in 0..N + D - 1 {
        update(a, i, words[i + 1])
    }(words);
    let head = q.head + (issue as u32);
    let next = Queue<N, W, L> {
        count: q.count + (alloc as u32) - (pop as u32),
        issued: q.issued + (issue as u32) - (pop as u32),
        head: if head == N { 0 } else { head },
        done: done >> pop,
        words: if pop { shifted } else { words },
        ram: if valid { update(q.ram, expected.ram_wr_addr, data) } else { q.ram },
        reads: reads as bits[L],
        samples: samples as bits[W * L],
    };
    (next, expected, returning, response)
}

/// Tie every completed payload to its physical location. Only unissued
/// entries refer to RAM. Count credits in transit on the registered wire.
pub fn represents<N: u32, W: u32, L: u32, P: bool>
    (q: Queue<N, W, L>, s: ctrl::State<N, W, L, P>) -> bool {
    const D = L + 2;
    let used = q.count - q.issued;
    let owned = q.issued <= q.count && used <= N && q.head < N &&
                s.tracker.retire_id as u32 == q.head && s.tracker.seq.next_id as u32 == tail(q) &&
                s.tracker.seq.free_count as u32 == N - used;
    let ram_ok = for (id, ok): (u32, bool) in 0..N {
        let pos = position(q, id);
        let complete = pos < q.count && q.done[pos+:u1];
        ok && s.tracker.pending[id+:u1] == complete && (!complete || q.ram[id] == q.words[pos])
    }(owned);

    // Newest sample first, walking back towards the buffered prefix.
    let (n, pipe_ok) = for (i, (n, ok)): (u32, (u32, bool)) in 0..L {
        let live = (q.reads >> i) as bool;
        let pos = n - (live as u32);
        (pos, ok && (!live || ((q.samples >> (W * i)) as bits[W]) == q.words[pos]))
    }((q.issued, s.reads == q.reads));
    let words = for (i, a): (u32, bits[W][D]) in 0..D {
        update(a, i, q.words[i])
    }(zero!<bits[W][D]>());
    let fifo_ok = fifo_flops_model::represents_queue(s.fifo.fifo, n, words, P && n > 0);
    let issued_done = for (i, ok): (u32, bool) in 0..D {
        ok && (i >= q.issued || q.done[i+:u1])
    }(q.issued <= D);

    let receiver = s.fifo.receiver;
    let pool = receiver.credit_count as u32;
    let credits = q.issued + (s.sender_credit as u32) + (receiver.push_credit as u32) + pool == D;

    // Whenever the pool still holds credits after startup it releases one
    // each cycle. Thus a completed head issues iff the prefix has room.
    let releasing = pool == 0 || receiver.push_credit || q.count == 0;
    ram_ok && pipe_ok && fifo_ok && issued_done && credits && releasing
}

/// Check all wires, except invalid pop data, and exclude RAM conflicts.
pub fn matches<N: u32, I: u32, W: u32>
    (expected: ctrl::Output<N, I, W>, actual: ctrl::Output<N, I, W>) -> bool {
    let observed = ctrl::Output<N, I, W> {
        reordered_resp_pop_data: if actual.reordered_resp_pop_valid {
            actual.reordered_resp_pop_data
        } else {
            expected.reordered_resp_pop_data
        },
        ..actual
    };
    observed == expected &&
    !(actual.ram_wr_valid && actual.ram_rd_addr_valid && actual.ram_wr_addr == actual.ram_rd_addr)
}
