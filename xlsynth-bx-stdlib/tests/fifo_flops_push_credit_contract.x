// SPDX-License-Identifier: Apache-2.0

import credit_receiver;
import fifo_flops;
import fifo_flops_model as model;
import fifo_flops_push_credit as fifo;

/// Credit and data interfaces for a single cycle.
struct Inputs<W: u32, M: u32> {
    stall: bool,
    valid: bool,
    word: bits[W],
    ready: bool,
    reserve: bits[credit_receiver::credit_width(M)],
}

/// Agreement on live queue words, registered head validity and receiver
/// state implies identical observations and the same agreement after a step.
/// Unoccupied rows, invalid head data and idle push data are arbitrary.
fn matches
    <D: u32, W: u32, M: u32, BYPASS: bool, REGISTER_POP: bool, REGISTER_PUSH: bool, WITHHOLD: bool,
     R: u32 = {fifo_flops::ram_depth(D, BYPASS, REGISTER_POP)}>
    (state: fifo::State<D, W, R, REGISTER_POP, M>, words: bits[W][D], x: Inputs<W, M>) -> bool {
    let (p, next) = fifo::transfer<D, W, BYPASS, M, REGISTER_PUSH, REGISTER_POP, WITHHOLD>(
        state, x.stall, x.valid, x.word, x.ready, x.reserve);

    // After a control reset, any payload represents the empty queue.
    let cleared = fifo_flops::reset_control(state.fifo);
    let establishes = model::represents_queue(cleared, 0, words, false);

    // Without bypass, a sole new word may spend one cycle waiting for
    // the registered head. All other nonempty queues present their head.
    let count = state.fifo.ctrl.items as u32;
    let staged = REGISTER_POP && state.fifo.ctrl.stage.output_reg.valid;
    let hidden = REGISTER_POP && !staged && count != 0;
    let before = model::represents_queue(state.fifo, count, words, staged) &&
                 (!hidden || (!BYPASS && count == 1));

    let valid = (count != 0 && !hidden) || (BYPASS && !REGISTER_POP && x.valid);
    let pop = valid && x.ready;
    let push = x.valid && count < D;
    let n = count + (push as u32) - (pop as u32);
    let queue = for (i, a): (u32, bits[W][D]) in 0..D {
        let j = if pop && i + 1 < D { i + 1 } else { i };
        update(a, i, if push && i + 1 == n { x.word } else { words[j] })
    }(words);
    let staged_next = REGISTER_POP && n != 0 && !(!BYPASS && push && n == 1);
    let after = model::represents_queue(next.fifo, n, queue, staged_next);
    let payload = if count == 0 { x.word } else { words[0] };
    let ports = p.pop_valid == valid && (!valid || p.pop_data == payload) &&
                p.empty == (count == 0) && p.full == (count == D) && p.items as u32 == count &&
                p.slots as u32 == D - count && p.empty_next == (n == 0) && p.full_next == (n == D) &&
                p.items_next as u32 == n && p.slots_next as u32 == D - n;

    // Check all credit encodings. A pop can fund a release immediately.
    // With a credit register, stalling leaves a pending delivery visible.
    type Balance = bits[credit_receiver::credit_width(M)];
    let balance = state.receiver.credit_count;
    let returned = p.pop_valid && x.ready;
    let pool = balance + (returned as Balance);
    let available = if pool > x.reserve { pool - x.reserve } else { 0 };
    let funded = if WITHHOLD { available != 0 } else { balance != 0 || returned };
    let release = funded && !x.stall;
    let delivered = if REGISTER_PUSH { state.receiver.push_credit } else { release };
    let credits = !p.push_receiver_in_reset && p.push_credit == delivered &&
                  p.credit_count_push == balance && p.credit_available_push == available &&
                  next.receiver.credit_count == pool - (release as Balance) &&
                  next.receiver.push_credit == (REGISTER_PUSH && release);
    establishes && credits && (!before || (ports && after))
}

/// Exercise both credit timing and withholding specializations for each queue.
fn modes
    <BYPASS: bool, REGISTER_POP: bool, R: u32 = {fifo_flops::ram_depth(5, BYPASS, REGISTER_POP)}>
    (s: fifo::State<5, 5, R, REGISTER_POP, 8>, words: u5[5], x: Inputs<5, 8>) -> bool {
    matches<5, 5, 8, BYPASS, REGISTER_POP, false, true>(s, words, x) &&
    matches<5, 5, 8, BYPASS, REGISTER_POP, true, true>(s, words, x) &&
    matches<5, 5, 8, BYPASS, REGISTER_POP, false, false>(s, words, x) &&
    matches<5, 5, 8, BYPASS, REGISTER_POP, true, false>(s, words, x)
}

#[quickcheck]
fn qc_direct(s: fifo::State<5, 5, 5, false, 8>, words: u5[5], x: Inputs<5, 8>) -> bool {
    modes<true, false>(s, words, x) && modes<false, false>(s, words, x)
}

#[quickcheck]
fn qc_staged(s: fifo::State<5, 5, 4, true, 8>, words: u5[5], x: Inputs<5, 8>) -> bool {
    modes<true, true>(s, words, x)
}

#[quickcheck]
fn qc_staged_without_bypass
    (s: fifo::State<5, 5, 5, true, 8>, words: u5[5], x: Inputs<5, 8>) -> bool {
    modes<false, true>(s, words, x)
}

/// An empty push can pop and replenish the same cycle's credit pool.
#[quickcheck(exhaustive)]
fn qc_empty_bypass(receiver: credit_receiver::State<2, 1>, x: Inputs<1, 2>) -> bool {
    type State = fifo::State<2, 1, 2, false, 2>;
    let s = State { fifo: fifo_flops::reset_control(zero!<State>().fifo), receiver };
    matches<2, 1, 2, true, false, false, true>(s, [0, 0], x) &&
    matches<2, 1, 2, true, false, true, true>(s, [0, 0], x)
}
