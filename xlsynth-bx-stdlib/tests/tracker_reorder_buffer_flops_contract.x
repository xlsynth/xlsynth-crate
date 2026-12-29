// SPDX-License-Identifier: Apache-2.0

import tracker_reorder_buffer_ctrl_1r1w as ctrl;
import tracker_reorder_buffer_ctrl_1r1w_model as model;
import tracker_reorder_buffer_flops as flops;

/// Only unissued, completed entries must match array rows. Issued words
/// belong to the FIFO even after their former IDs are reused.
pub fn with_mem<N: u32, W: u32, P: bool>
    (q: model::Queue<N, W, 0>, s: flops::State<N, W, P>) -> model::Queue<N, W, 0> {
    model::Queue<N, W, 0> { ram: s.mem, ..q }
}

/// Compare every public control and every valid word, including stalled pops.
pub fn matches<N: u32, I: u32, W: u32>
    (expected: ctrl::Output<N, I, W>, actual: flops::Output<I, W>) -> bool {
    actual.alloc_valid == expected.alloc_valid && actual.alloc_entry_id == expected.alloc_entry_id &&
    actual.resp_pending == expected.resp_pending &&
    actual.reordered_resp_pop_valid == expected.reordered_resp_pop_valid &&
    (!actual.reordered_resp_pop_valid || actual.reordered_resp_pop_data == expected.reordered_resp_pop_data)
}

/// Any two power-up states refine the same empty queue after reset. The
/// expected word comes from the queue's completion history. Neither the
/// model's RAM contents nor its read response drive the implementation.
fn refines<N: u32, I: u32, W: u32, P: bool>
    (s: flops::State<N, W, P>, q: model::Queue<N, W, 0>, alloc: bool,
     valid: bool, id: bits[I], data: bits[W], ready: bool) -> bool {
    let cleared = flops::reset_control(s);
    let base = model::represents(with_mem(model::reset_queue(q), cleared), cleared.ctrl) &&
               cleared.mem == s.mem;
    let q = with_mem(q, s);
    let before = model::represents(q, s.ctrl) && (!valid || model::legal<N, I, W, 0>(q, id));
    let (updated, expected, _, _) = model::step<N, I, W, 0, P>(
        q, true, alloc, valid, id, data, ready, 0);
    let (ports, next) = flops::transfer<N, I, W, P>(s, alloc, valid, id, data, ready);
    let after = matches(expected, ports) && updated.ram == next.mem &&
                model::represents(updated, next.ctrl);
    base && (!before || after)
}

#[quickcheck]
fn qc_default
    (s: flops::State<2, 1, false>, q: model::Queue<2, 1, 0>,
     alloc: bool, valid: bool, id: u1, data: u1, ready: bool) -> bool {
    refines<2, 1, 1, false>(s, q, alloc, valid, id, data, ready)
}

#[quickcheck]
fn qc_registered
    (s: flops::State<2, 1, true>, q: model::Queue<2, 1, 0>,
     alloc: bool, valid: bool, id: u1, data: u1, ready: bool) -> bool {
    refines<2, 1, 1, true>(s, q, alloc, valid, id, data, ready)
}

#[quickcheck]
fn qc_wide_bypass
    (s: flops::State<3, 3, false>, q: model::Queue<3, 3, 0>,
     alloc: bool, valid: bool, id: u4, data: u3, ready: bool) -> bool {
    refines<3, 4, 3, false>(s, q, alloc, valid, id, data, ready)
}

#[quickcheck]
fn qc_wide_registered
    (s: flops::State<3, 3, true>, q: model::Queue<3, 3, 0>,
     alloc: bool, valid: bool, id: u4, data: u3, ready: bool) -> bool {
    refines<3, 4, 3, true>(s, q, alloc, valid, id, data, ready)
}
