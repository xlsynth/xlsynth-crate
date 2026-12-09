// SPDX-License-Identifier: Apache-2.0

import fifo_ctrl_1r1w as fifo;
import fifo_flops;
import fifo_staging_buffer;
import flow_reg_fwd;
import ram_addr_decoder;

/// Seed any occupied ring and optional registered head. A buffered push
/// without bypass can spend one cycle in the array before reaching the head.
fn matches_queue_step<D: u32, W: u32, BYPASS: bool, REGISTER_POP: bool>
    (head_seed: u32, count_seed: u32, words: bits[W][D], head_word: bits[W], fetching: bool,
     push_valid: bool, push_data: bits[W], pop_ready: bool) -> bool {
    const R = fifo_flops::ram_depth(D, BYPASS, REGISTER_POP);
    type Addr = bits[ram_addr_decoder::addr_width(R)];
    type Count = bits[ceillog2(D + 1)];
    type Ctrl = fifo::State<D, W, R, 0, REGISTER_POP>;
    let count = count_seed % (D + 1);
    let staged = REGISTER_POP && count > 0 && !(fetching && !BYPASS && count == 1);
    let rows = count - (staged as u32);
    let head = head_seed % R;
    let tail = (head + rows) % R;
    let mem = for (i, m): (u32, bits[W][R]) in 0..R {
        update(m, i, words[i])
    }(zero!<bits[W][R]>());
    let init = fifo::reset_control(zero!<Ctrl>());
    let stage = fifo_staging_buffer::State<W, 0, 1, REGISTER_POP> {
        staged_items: staged,
        pop_empty: !staged,
        output_reg: flow_reg_fwd::State<W> { valid: staged, data: head_word },
        ..init.stage
    };
    let ctrl = Ctrl {
        rd_addr: head as Addr,
        wr_addr: tail as Addr,
        items: count as Count,
        slots: (D - count) as Count,
        empty: count == 0,
        full: count == D,
        stage,
    };
    let state = fifo_flops::State<D, W, R, REGISTER_POP> { ctrl, mem };
    let (ports, next) =
        fifo_flops::transfer<D, W, BYPASS, REGISTER_POP>(state, push_valid, push_data, pop_ready);

    let can_push = count < D;
    let can_pop = if REGISTER_POP { staged } else { count != 0 || (BYPASS && push_valid) };
    let pushed = can_push && push_valid;
    let popped = can_pop && pop_ready;
    let projected = count + (pushed as u32) - (popped as u32);
    let pop_data = if REGISTER_POP {
        head_word
    } else if BYPASS && count == 0 {
        push_data
    } else {
        mem[head]
    };
    let expected = fifo_flops::Output<D, W> {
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

    // The oldest row advances into the pop slot whenever the slot is free.
    // Without a pop slot, the consumer must take the word directly.
    let take_head = if REGISTER_POP { !staged || popped } else { pop_ready };
    let read = rows != 0 && take_head;
    let direct = pushed && BYPASS && rows == 0 && take_head;
    let write = pushed && !direct;
    let valid = (staged && !popped) || read || direct;
    let word = if read {
        mem[head]
    } else if direct {
        push_data
    } else {
        head_word
    };
    let after = next.ctrl;
    let stage_matches = !REGISTER_POP ||
                        (after.stage.output_reg.valid == valid &&
                        after.stage.output_reg.data == word && after.stage.staged_items == valid);
    let mem_matches = for (i, ok): (u32, bool) in 0..R {
        ok && next.mem[i] == (if write && i == tail { push_data } else { mem[i] })
    }(true);
    let cleared = fifo_flops::reset_control(next);
    let reset_ok = cleared.ctrl.empty && !cleared.ctrl.full && cleared.ctrl.items == 0 &&
                   cleared.ctrl.slots == D as Count && cleared.ctrl.rd_addr == 0 &&
                   cleared.ctrl.wr_addr == 0 && !cleared.ctrl.stage.output_reg.valid &&
                   cleared.ctrl.stage.staged_items == 0 &&
                   cleared.ctrl.stage.output_reg.data == after.stage.output_reg.data &&
                   cleared.mem == next.mem;
    ports == expected && stage_matches && mem_matches && reset_ok &&
    (after.rd_addr as u32) == (head + (read as u32)) % R &&
    (after.wr_addr as u32) == (tail + (write as u32)) % R && after.items == expected.items_next &&
    after.slots == expected.slots_next && after.empty == expected.empty_next &&
    after.full == expected.full_next
}

fn modes<D: u32, W: u32>
    (head: u32, count: u32, mem: bits[W][D], word: bits[W], fetching: bool, valid: bool,
     data: bits[W], ready: bool) -> bool {
    matches_queue_step<D, W, true, false>(head, count, mem, word, fetching, valid, data, ready) &&
    matches_queue_step<D, W, false, false>(head, count, mem, word, fetching, valid, data, ready) &&
    matches_queue_step<D, W, true, true>(head, count, mem, word, fetching, valid, data, ready) &&
    matches_queue_step<D, W, false, true>(head, count, mem, word, fetching, valid, data, ready)
}

#[quickcheck(exhaustive)]
fn qc_two_single_bit_words
    (head: u1, count: u2, mem: u1[2], word: u1, fetching: bool, valid: bool, data: u1, ready: bool)
    -> bool {
    modes(head as u32, count as u32, mem, word, fetching, valid, data, ready)
}

#[quickcheck]
fn qc_two_five_bit_words
    (head: u1, count: u2, mem: u5[2], word: u5, fetching: bool, valid: bool, data: u5, ready: bool)
    -> bool {
    modes(head as u32, count as u32, mem, word, fetching, valid, data, ready)
}

#[quickcheck]
fn qc_five_five_bit_words
    (head: u3, count: u3, mem: u5[5], word: u5, fetching: bool, valid: bool, data: u5, ready: bool)
    -> bool {
    modes(head as u32, count as u32, mem, word, fetching, valid, data, ready)
}

// Bedrock's read counter also defines successors for unused encodings.
#[quickcheck(exhaustive)]
fn qc_depth_five_read_counter(addr: u3) -> bool {
    type State = fifo_flops::State<5, 5, 5, false>;
    type Ctrl = fifo::State<5, 5, 5, 0, false>;
    let ctrl = Ctrl { rd_addr: addr, ..zero!<Ctrl>() };
    let state = State { ctrl, ..zero!<State>() };
    let (_, next) = fifo_flops::transfer<5, 5, false>(state, false, 0, true);
    let successor: u3[8] = [1, 2, 3, 4, 0, 1, 2, 0];
    next.ctrl.rd_addr == successor[addr]
}
