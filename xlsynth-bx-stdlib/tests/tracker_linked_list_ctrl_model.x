// SPDX-License-Identifier: Apache-2.0

import tracker_linked_list_ctrl as ctrl;

/// One logical FIFO. Read responses name positions in this FIFO, so they
/// move towards the front as older entries pop. Stage zero is the newest.
pub struct Queue<D: u32, N: u32, L: u32> {
    first: u32,
    count: u32,
    ids: bits[ctrl::addr_width(D)][D],
    ram: bits[ctrl::addr_width(D)][D],
    pending: bits[ctrl::stages(L)],
    positions: u32[ctrl::stages(L)],
    data: bits[ctrl::addr_width(D)][ctrl::stages(L)],
}

/// Check ownership before any pop, including the current head.
pub fn legal<D: u32, P: u32, N: u32, L: u32>
    (q: Queue<D, N, L>, valid: bits[P], ids: bits[ctrl::addr_width(D)][P]) -> bool {
    for (p, ok): (u32, bool) in 0..P {
        let fresh = for (i, fresh): (u32, bool) in 0..D {
            fresh && (i >= q.count || ids[p] != q.ids[i])
        }((ids[p] as u32) < D);
        let unique = for (j, unique): (u32, bool) in 0..P {
            unique && (j >= p || !valid[j+:u1] || ids[p] != ids[j])
        }(fresh);
        ok && (!valid[p+:u1] || unique)
    }(true)
}

/// A returning pointer becomes available at the following edge.
pub fn remaining<D: u32, N: u32, L: u32>(q: Queue<D, N, L>) -> u32 {
    for (i, wait): (u32, u32) in 0..L {
        if q.pending[i+:u1] && q.positions[i] == 0 { L - i } else { wait }
    }(u32:0)
}

/// Identify the sub-list for a position in the first round of the FIFO.
fn list<N: u32>(first: u32, offset: u32) -> u32 {
    let index = first + offset;
    if index >= N { index - N } else { index }
}

/// Append valid lanes in order. Each item links from the one N slots
/// earlier, even when that predecessor is being popped on this cycle.
pub fn step<D: u32, P: u32, N: u32, L: u32>
    (q: Queue<D, N, L>, valid: bits[P], ids: bits[ctrl::addr_width(D)][P], ready: bool,
     idle: bits[ctrl::addr_width(D)])
    -> (Queue<D, N, L>, ctrl::Output<D, P>, bool, bits[ctrl::addr_width(D)]) {
    type Id = bits[ctrl::addr_width(D)];
    const T = ctrl::stages(L);
    let head_valid = q.count != 0 && remaining(q) == 0;
    let pop = head_valid && ready;
    let read = pop && q.count > N;
    let head = q.ids[0];
    let (count, queue, writes, addrs, ram) =
        for (i, (count, queue, writes, addrs, ram)): (u32, (u32, Id[D], bits[P], Id[P], Id[D])) in
            0..P {
            let push = valid[i+:u1];
            let write = push && count >= N;
            let addr = if write { queue[count - N] } else { 0 };
            (
                count + (push as u32), if push { update(queue, count, ids[i]) } else { queue },
                bit_slice_update(writes, i, write), update(addrs, i, addr),
                if write { update(ram, addr, ids[i]) } else { ram },
            )
        }((q.count, q.ids, 0, zero!<Id[P]>(), q.ram));
    let shifted = for (i, shifted): (u32, Id[D]) in 0..D - 1 {
        update(shifted, i, queue[i + 1])
    }(queue);

    // Sample RAM at issue. The popped ID may itself be reused from the
    // next cycle on, before the captured pointer is returned.
    let sampled = q.ram[head];
    let returning = if L == 0 { read } else { q.pending[(T - 1)+:u1] };
    let value = if L == 0 { sampled } else { q.data[T - 1] };
    let (positions, data) = for (i, (pos, data)): (u32, (u32[T], Id[T])) in 0..T {
        let src = if i == 0 { N } else { q.positions[i - 1] };
        let word = if i == 0 { sampled } else { q.data[i - 1] };
        (update(pos, i, src - (pop as u32)), update(data, i, word))
    }((q.positions, q.data));
    let next = Queue<D, N, L> {
        first: list<N>(q.first, pop as u32),
        count: count - (pop as u32),
        ids: if pop { shifted } else { queue },
        ram,
        positions,
        data,
        pending: if L == 0 { 0 } else { (q.pending ++ read) as bits[T] },
    };
    let ports = ctrl::Output<D, P> {
        head_valid,
        head,
        empty: q.count == 0,
        items: q.count as bits[ctrl::count_width(D)],
        ptr_ram_rd_addr_valid: read,
        ptr_ram_rd_addr: head,
        ptr_ram_wr_valid: writes,
        ptr_ram_wr_addr: addrs,
        ptr_ram_wr_data: ids,
    };
    (next, ports, returning, if returning { value } else { idle })
}

/// Relate all live entries, from the head registers and in-flight reads
/// through the stride-N links in pointer RAM to each list's tail register.
pub fn represents<D: u32, N: u32, L: u32>(q: Queue<D, N, L>, s: ctrl::State<D, N, L>) -> bool {
    let next = list<N>(q.first, q.count % N);
    let bounds = q.first < N && q.count <= D && s.head_select == bits[N]:1 << q.first &&
                 s.tail_select == bits[N]:1 << next && (L != 0 || q.pending == 0) &&
                 (N == 1 || L == 0 || q.pending == s.pending_valid);

    // Outstanding reads are for distinct list heads. The successor
    // entered the first round at position N - 1, at most i pops ago.
    let (waiting, ok) = for (i, (waiting, ok)): (u32, (bits[N], bool)) in 0..L {
        let pos = q.positions[i];
        let mask = bits[N]:1 << pos;
        let selector = bits[N]:1 << list<N>(q.first, pos);
        let selected = (s.pending_select >> (i * N)) as bits[N];
        let live = pos < q.count && pos < N && pos + i >= N - 1 && (waiting & mask) == 0 &&
                   q.data[i] == q.ids[pos] && (N == 1 || selector == selected);
        if q.pending[i+:u1] { (waiting | mask, ok && live) } else { (waiting, ok) }
    }((0, bounds));
    let ok = for (pos, ok): (u32, bool) in 0..N {
        let lane = list<N>(q.first, pos);
        let (size, last) = for (i, (size, last)): (u32, (u32, u32)) in 0..D {
            if i < q.count && i % N == pos { (size + 1, i) } else { (size, last) }
        }((0, 0));
        let valid = size != 0 && !waiting[pos+:u1];
        ok && (s.counts[lane] as u32) == size && s.empty[lane+:u1] == (size == 0) &&
        s.head_valid[lane+:u1] == valid && (!valid || s.heads[lane] == q.ids[pos]) &&
        (size == 0 || s.tails[lane] == q.ids[last])
    }(ok);
    let ok = for (i, ok): (u32, bool) in 0..D {
        let id = q.ids[i];
        let unique = for (j, unique): (u32, bool) in 0..D {
            unique && (j >= i || id != q.ids[j])
        }((id as u32) < D);
        ok && (i >= q.count || unique)
    }(ok);
    for (i, ok): (u32, bool) in N..D {
        ok && (i >= q.count || q.ram[q.ids[i - N]] == q.ids[i])
    }(ok)
}

/// Compare every effective RAM operation and rule out port conflicts.
pub fn matches<D: u32, P: u32>(expected: ctrl::Output<D, P>, actual: ctrl::Output<D, P>) -> bool {
    let ctrl_ok = actual.empty == expected.empty && actual.items == expected.items &&
                  actual.head_valid == expected.head_valid &&
                  (!expected.head_valid || actual.head == expected.head) &&
                  actual.ptr_ram_rd_addr_valid == expected.ptr_ram_rd_addr_valid &&
                  actual.ptr_ram_rd_addr == actual.head &&
                  actual.ptr_ram_wr_valid == expected.ptr_ram_wr_valid &&
                  actual.ptr_ram_wr_data == expected.ptr_ram_wr_data;
    for (i, ok): (u32, bool) in 0..P {
        let addr = actual.ptr_ram_wr_addr[i];
        let distinct = for (j, distinct): (u32, bool) in 0..P {
            distinct &&
            (j >= i || !actual.ptr_ram_wr_valid[j+:u1] || addr != actual.ptr_ram_wr_addr[j])
        }(!actual.ptr_ram_rd_addr_valid || actual.ptr_ram_rd_addr != addr);
        ok && (!actual.ptr_ram_wr_valid[i+:u1] || (addr == expected.ptr_ram_wr_addr[i] && distinct))
    }(ctrl_ok)
}
