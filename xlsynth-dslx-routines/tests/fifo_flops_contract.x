// SPDX-License-Identifier: Apache-2.0

import fifo_flops;

/// Derive both ring pointers from a logical queue head and length. All words,
/// including unused storage, are independently chosen before the transition.
fn matches_queue_step<D: u32, W: u32, BYPASS: bool>
    (head_seed: u32, count_seed: u32, mem: bits[W][D], rst: bool, push_valid: bool,
     push_data: bits[W], pop_ready: bool) -> bool {
    let head = head_seed % D;
    let count = count_seed % (D + 1);
    let tail = (head + count) % D;
    type Addr = bits[ceillog2(D)];
    type Count = bits[ceillog2(D + 1)];
    let state = fifo_flops::State<D, W> {
        rd_addr: head as Addr,
        wr_addr: tail as Addr,
        items: count as Count,
        slots: (D - count) as Count,
        empty: count == 0,
        full: count == D,
        mem,
    };
    let (ports, next) =
        fifo_flops::fifo_flops_step<D, W, BYPASS>(state, rst, push_valid, push_data, pop_ready);
    let can_push = count < D;
    let can_pop = count != 0 || (BYPASS && push_valid);
    let pushed = can_push && push_valid;
    let popped = can_pop && pop_ready;
    let direct = count == 0 && pushed && popped;
    let projected = count + (pushed as u32) - (popped as u32);
    let after = if rst { u32:0 } else { projected };
    let pop_data = if BYPASS && count == 0 { push_data } else { mem[head] };
    let read_addr_after = if rst { u32:0 } else { (head + ((popped && !direct) as u32)) % D };
    let write_addr_after = (read_addr_after + after) % D;
    // A write to storage has its ordinary enable even on a reset edge.
    let mem_matches = for (i, ok): (u32, bool) in 0..D {
        let expected = if pushed && !direct && i == tail { push_data } else { mem[i] };
        ok && next.mem[i] == expected
    }(true);
    let expected_ports = fifo_flops::Output<D, W> {
        push_ready: can_push,
        pop_valid: can_pop,
        pop_data,
        full: count == D,
        full_next: projected == D,
        slots: (D - count) as Count,
        slots_next: (D - projected) as Count,
        empty: count == 0,
        empty_next: projected == 0,
        items: count as Count,
        items_next: projected as Count,
    };
    ports == expected_ports && mem_matches && next.rd_addr as u32 == read_addr_after &&
    next.wr_addr as u32 == write_addr_after && next.items as u32 == after &&
    next.slots as u32 == D - after && next.empty == (after == 0) && next.full == (after == D)
}

#[quickcheck(exhaustive)]
fn qc_two_single_bit_words
    (head: u1, count: u2, mem: u1[2], rst: bool, valid: bool, data: u1, ready: bool) -> bool {
    matches_queue_step<2, 1, true>(head as u32, count as u32, mem, rst, valid, data, ready) &&
    matches_queue_step<2, 1, false>(head as u32, count as u32, mem, rst, valid, data, ready)
}

#[quickcheck]
fn qc_two_five_bit_words
    (head: u1, count: u2, mem: u5[2], rst: bool, valid: bool, data: u5, ready: bool) -> bool {
    matches_queue_step<2, 5, true>(head as u32, count as u32, mem, rst, valid, data, ready) &&
    matches_queue_step<2, 5, false>(head as u32, count as u32, mem, rst, valid, data, ready)
}

#[quickcheck]
fn qc_five_five_bit_words
    (head: u3, count: u3, mem: u5[5], rst: bool, valid: bool, data: u5, ready: bool) -> bool {
    matches_queue_step<5, 5, true>(head as u32, count as u32, mem, rst, valid, data, ready) &&
    matches_queue_step<5, 5, false>(head as u32, count as u32, mem, rst, valid, data, ready)
}

// Bedrock's three-bit read counter also defines an increment from unused
// pointer encodings 5, 6, and 7, even though resets and legal transfers never
// reach those states.
#[quickcheck(exhaustive)]
fn qc_depth_five_read_counter(addr: u3) -> bool {
    let state = fifo_flops::State<5, 5> { rd_addr: addr, ..zero!<fifo_flops::State<5, 5>>() };
    let (_, next) = fifo_flops::fifo_flops_step<5, 5, false>(state, false, false, 0, true);
    let successor: u3[8] = [1, 2, 3, 4, 0, 1, 2, 0];
    next.rd_addr == successor[addr]
}
