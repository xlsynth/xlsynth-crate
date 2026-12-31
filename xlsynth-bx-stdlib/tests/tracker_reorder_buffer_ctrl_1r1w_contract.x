// SPDX-License-Identifier: Apache-2.0

import tracker_reorder_buffer_ctrl_1r1w as ctrl;
import tracker_reorder_buffer_ctrl_1r1w_model as model;

/// All external inputs except the response to a previously issued RAM read.
struct Inputs<I: u32, W: u32> {
    alloc_ready: bool,
    valid: bool,
    id: bits[I],
    word: bits[W],
    pop_ready: bool,
    idle: bits[W],
}

/// Establish agreement on reset for arbitrary payloads and preserve it for
/// every legal transition, even during ID reuse and indefinitely stalled pops.
fn refines<N: u32, I: u32, W: u32, L: u32, P: bool>
    (s: ctrl::State<N, W, L, P>, q: model::Queue<N, W, L>, x: Inputs<I, W>) -> bool {
    let cleared = ctrl::reset_control(s);
    let base = model::represents(model::reset_queue(q), cleared) &&
               cleared.fifo.receiver.credit_count as u32 == L + 2;
    let before = model::represents(q, s) && (!x.valid || model::legal<N, I, W, L>(q, x.id));
    let (updated, expected, returning, data) = model::step<N, I, W, L, P>(
        q, true, x.alloc_ready, x.valid, x.id, x.word, x.pop_ready, x.idle);
    let (ports, next) = ctrl::transfer<N, I, W, L, P>(
        s, x.alloc_ready, x.valid, x.id, x.word, x.pop_ready, data, returning);
    let after = model::matches(expected, ports) && model::represents(updated, next);

    // The sender can spend a delivered credit now. A pop funds a new
    // delivery for the next cycle, including a zero-latency bypass pop.
    let pop = expected.reordered_resp_pop_valid && x.pop_ready;
    let sender = (s.sender_credit as u32) + (s.fifo.receiver.push_credit as u32);
    let receiver = (s.fifo.receiver.credit_count as u32) + (pop as u32);
    let credits = sender <= L + 2 && receiver <= L + 2 &&
                  next.sender_credit as u32 == sender - (expected.ram_rd_addr_valid as u32) &&
                  next.fifo.receiver.push_credit == (receiver != 0) &&
                  next.fifo.receiver.credit_count as u32 ==
                  (if receiver == 0 { 0 } else { receiver - 1 }) &&
                  (!returning || !s.fifo.fifo.ctrl.full);
    base && (!before || (after && credits))
}

#[quickcheck]
fn qc_default(s: ctrl::State<2, 1, 0, false>, q: model::Queue<2, 1, 0>, x: Inputs<1, 1>) -> bool {
    refines<2, 1, 1, 0, false>(s, q, x)
}

#[quickcheck]
fn qc_registered(s: ctrl::State<3, 3, 0, true>, q: model::Queue<3, 3, 0>, x: Inputs<4, 3>) -> bool {
    refines<3, 4, 3, 0, true>(s, q, x)
}

#[quickcheck]
fn qc_one_cycle(s: ctrl::State<3, 3, 1, false>, q: model::Queue<3, 3, 1>, x: Inputs<2, 3>) -> bool {
    refines<3, 2, 3, 1, false>(s, q, x)
}

// A new owner can overwrite a row before the previous read returns.
#[quickcheck]
fn qc_early_reuse
    (s: ctrl::State<2, 3, 3, true>, q: model::Queue<2, 3, 3>, x: Inputs<4, 3>) -> bool {
    refines<2, 4, 3, 3, true>(s, q, x)
}
