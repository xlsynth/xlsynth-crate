// SPDX-License-Identifier: Apache-2.0

import tracker_linked_list_ctrl as ctrl;
import tracker_linked_list_ctrl_model as model;

/// From any state representing the queue, the transfer makes the expected
/// RAM requests and preserves the representation. Inactive return data,
/// unused pointer registers, and RAM rows without live links are arbitrary.
fn preserves_queue<D: u32, P: u32, N: u32, L: u32>
    (state: ctrl::State<D, N, L>, q: model::Queue<D, N, L>, valid: bits[P],
     ids: bits[ctrl::addr_width(D)][P], ready: bool, idle: bits[ctrl::addr_width(D)]) -> bool {
    let pre = model::represents(q, state) && model::legal<D, P, N, L>(q, valid, ids);
    let (after, expected, returning, data) = model::step<D, P, N, L>(q, valid, ids, ready, idle);
    let h = ctrl::front(state);
    let pop = h.valid && ready;
    let read = pop && h.read_on_pop;
    let (writes, addrs, batch) = ctrl::appends<D, P, N, L>(state, valid, ids);
    let actual = ctrl::Output<D, P> {
        head_valid: h.valid,
        head: h.id,
        empty: h.empty,
        items: h.items,
        ptr_ram_rd_addr_valid: read,
        ptr_ram_rd_addr: h.id,
        ptr_ram_wr_valid: writes,
        ptr_ram_wr_addr: addrs,
        ptr_ram_wr_data: ids,
    };
    let next = ctrl::transfer(state, batch, pop, read, returning, data);
    !pre || (model::matches(expected, actual) && model::represents(after, next))
}

#[quickcheck]
fn qc_single_list
    (state: ctrl::State<3, 1, 0>, q: model::Queue<3, 1, 0>, valid: u3, ids: u2[3], ready: bool,
     idle: u2) -> bool {
    preserves_queue<3, 3, 1, 0>(state, q, valid, ids, ready, idle)
}

#[quickcheck]
fn qc_delayed_chain
    (state: ctrl::State<5, 2, 3>, q: model::Queue<5, 2, 3>, valid: u3, ids: u3[3], ready: bool,
     idle: u3) -> bool {
    preserves_queue<5, 3, 2, 3>(state, q, valid, ids, ready, idle)
}

#[quickcheck]
fn qc_interleaved
    (state: ctrl::State<5, 3, 1>, q: model::Queue<5, 3, 1>, valid: u2, ids: u3[2], ready: bool,
     idle: u3) -> bool {
    preserves_queue<5, 2, 3, 1>(state, q, valid, ids, ready, idle)
}
