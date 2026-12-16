// SPDX-License-Identifier: Apache-2.0

import bit_scans;
import delay_valid;
import mux_onehot;

pub fn count_width(depth: u32) -> u32 { 32 - clz(depth) }

pub fn addr_width(depth: u32) -> u32 { count_width(depth - 1) }

/// Keep the unused response fields representable at zero latency.
pub fn stages(latency: u32) -> u32 { if latency == 0 { 1 } else { latency } }

/// N interleaved lists form one queue. One-hot selectors identify the next
/// list to pop and append to. A nonempty list can be waiting for its head.
pub struct State<D: u32, N: u32, L: u32> {
    counts: bits[count_width(D)][N],
    empty: bits[N],
    head_valid: bits[N],
    heads: bits[addr_width(D)][N],
    tails: bits[addr_width(D)][N],
    head_select: bits[N],
    tail_select: bits[N],
    pending_valid: bits[stages(L)],
    pending_select: bits[N * stages(L)],
}

/// Current head, queue occupancy, and requests to the external pointer RAM.
pub struct Output<D: u32, P: u32> {
    head_valid: bool,
    head: bits[addr_width(D)],
    empty: bool,
    items: bits[count_width(D)],
    ptr_ram_wr_valid: bits[P],
    ptr_ram_wr_addr: bits[addr_width(D)][P],
    ptr_ram_wr_data: bits[addr_width(D)][P],
    ptr_ram_rd_addr_valid: bool,
    ptr_ram_rd_addr: bits[addr_width(D)],
}

fn advance<N: u32>(select: bits[N]) -> bits[N] { (select << 1) | (select >> (N - 1)) }

/// Assign active ports to successive lists, skipping holes in the input mask.
fn assign_ports<N: u32, P: u32>(start: bits[N], valid: bits[P]) -> (bits[N], bits[N][P]) {
    let (after, ports) = for (p, state): (u32, (bits[N], bits[N][P])) in 0..P {
        let (select, ports) = state;
        if valid[p+:u1] { (advance(select), update(ports, p, select)) } else { state }
    }((start, zero!<bits[N][P]>()));

    // For two lists, rotating by the append count swaps the selector on odd
    // counts. Expose the hold on even counts so it can become a flop enable.
    let two_list_select = if xor_reduce(valid) { advance(start) } else { start };
    (if N == 2 { two_list_select } else { after }, ports)
}

/// First and last appended IDs and the predecessor to link from each port.
struct Links<D: u32, P: u32> {
    first: bits[addr_width(D)],
    last: bits[addr_width(D)],
    valid: bits[P],
    addr: bits[addr_width(D)][P],
}

fn links<D: u32, P: u32, N: u32>
    (empty: bool, tail: bits[addr_width(D)], ports: bits[P], ids: bits[addr_width(D)][P])
    -> Links<D, P> {
    if P <= N {
        // At most one port can append to this list.
        let id = mux_onehot::mux_onehot(ports, ids);
        Links<D, P> { first: id, last: id, valid: if empty { 0 } else { ports }, addr: [tail, ...] }
    } else {
        // Each successive port links from the previous append. On an empty
        // list the first ID becomes the head without a RAM write.
        let (_, result) = for (p, state): (u32, (bool, Links<D, P>)) in 0..P {
            let (seen, links) = state;
            let append = ports[p+:u1];
            let next = Links<D, P> {
                first: if append && !seen { ids[p] } else { links.first },
                last: if append { ids[p] } else { links.last },
                valid: bit_slice_update(links.valid, p, append && (!empty || seen)),
                addr: update(links.addr, p, links.last),
            };
            (seen || append, next)
        }((false, Links<D, P> { last: tail, ..zero!<Links<D, P>>() }));
        result
    }
}

/// The selected head and occupancy depend only on the before-state.
pub struct Front<D: u32> {
    valid: bool,
    id: bits[addr_width(D)],
    empty: bool,
    items: bits[count_width(D)],
    read_on_pop: bool,
}

pub fn front<D: u32, N: u32, L: u32>(state: State<D, N, L>) -> Front<D> {
    type Count = bits[count_width(D)];
    let select = if N == 1 { 1 } else { state.head_select };
    let (items, last) = for (i, acc): (u32, (Count, bits[N])) in 0..N {
        let (items, last) = acc;
        (items + state.counts[i], bit_slice_update(last, i, state.counts[i] == 1))
    }((Count:0, bits[N]:0));
    Front<D> {
        valid: (select & !state.empty & state.head_valid) != 0,
        id: mux_onehot::mux_onehot(select, state.heads),
        empty: and_reduce(state.empty),
        items,
        read_on_pop: (select & !last) != 0,
    }
}

/// Per-list updates shared by RAM request generation and the state transition.
pub struct Appends<D: u32, N: u32> {
    select_after: bits[N],
    count: bits[count_width(D)][N],
    first: bits[addr_width(D)][N],
    last: bits[addr_width(D)][N],
}

/// Returns (write_valid, write_addresses, appends). Write data is the input
/// ID on each port. Every valid append must name a distinct, in-range ID
/// absent from the queue before the cycle, including the head being popped.
pub fn appends<D: u32, P: u32, N: u32, L: u32>
    (state: State<D, N, L>, valid: bits[P], ids: bits[addr_width(D)][P])
    -> (bits[P], bits[addr_width(D)][P], Appends<D, N>) {
    const_assert!(D >= 2 && P >= 1 && P <= D && N >= 1 && N < D);
    type Addrs = bits[addr_width(D)][P];
    let start = if N == 1 { 1 } else { state.tail_select };
    let (select_after, selected) = assign_ports(start, valid);
    let initial = Appends<D, N> { select_after, ..zero!<Appends<D, N>>() };
    for (i, acc): (u32, (bits[P], Addrs, Appends<D, N>)) in 0..N {
        let (writes, addr, batch) = acc;
        let ports = for (p, mask): (u32, bits[P]) in 0..P {
            bit_slice_update(mask, p, selected[p][i+:u1])
        }(bits[P]:0);
        let link = links<D, P, N>(state.empty[i+:u1], state.tails[i], ports, ids);
        let batch = Appends<D, N> {
            count: update(batch.count, i, bit_scans::count_set_bits(ports) as bits[count_width(D)]),
            first: update(batch.first, i, link.first),
            last: update(batch.last, i, link.last),
            ..batch
        };
        // With a single list the raw address is wired through even on idle ports.
        let addr = for (p, addr): (u32, Addrs) in 0..P {
            let src = if N == 1 || link.valid[p+:u1] { link.addr[p] } else { 0 };
            update(addr, p, addr[p] | src)
        }(addr);
        (writes | link.valid, addr, batch)
    }((bits[P]:0, zero!<Addrs>(), initial))
}

/// Proposed state after the appends and head handshake. Each read returns
/// the successor sampled at issue exactly L cycles later. A pop reads RAM
/// only if the selected list already has another entry.
pub fn transfer<D: u32, N: u32, L: u32>
    (state: State<D, N, L>, batch: Appends<D, N>, pop: bool, read: bool,
     ptr_ram_rd_data_valid: bool, ptr_ram_rd_data: bits[addr_width(D)]) -> State<D, N, L> {
    let select = if N == 1 { 1 } else { state.head_select };
    // Remember the requesting list while the head selector moves on.
    let (destination, pending_valid, pending_select) = if N > 1 && L > 0 {
        let delayed = delay_valid::State<N, {stages(L)}> {
            valid: state.pending_valid,
            data: state.pending_select,
        };
        let (taps, next) = delay_valid::transfer(delayed, read, select);
        (taps.out_data, next.valid, next.data)
    } else {
        (select, bits[stages(L)]:0, bits[N * stages(L)]:0)
    };
    let next = State<D, N, L> {
        head_select: if pop { advance(select) } else { select },
        tail_select: batch.select_after,
        pending_valid,
        pending_select,
        ..state
    };
    for (i, next): (u32, State<D, N, L>) in 0..N {
        let append = batch.count[i] != 0;
        let take = pop && select[i+:u1];
        let count = state.counts[i] + batch.count[i] - (take as bits[count_width(D)]);
        let replacing = take && state.head_valid[i+:u1] && state.counts[i] == 1;
        let bypass = state.empty[i+:u1] || replacing;
        let load = (append && bypass) || (ptr_ram_rd_data_valid && destination[i+:u1]);
        let new_head = if bypass { batch.first[i] } else { ptr_ram_rd_data };
        State<D, N, L> {
            counts: update(next.counts, i, if take || append { count } else { state.counts[i] }),
            empty: bit_slice_update(next.empty, i, count == 0),
            head_valid: bit_slice_update(
                next.head_valid, i, (state.head_valid[i+:u1] && !take) || load),
            heads: update(next.heads, i, if load { new_head } else { state.heads[i] }),
            tails: update(next.tails, i, if append { batch.last[i] } else { state.tails[i] }),
            ..next
        }
    }(next)
}
