// SPDX-License-Identifier: Apache-2.0

import flow_reg_fwd as fwd;
import mux_bin;

/// Optional crosspoint and output slots, indexed by destination. D and R
/// enable the demux and pop registers respectively. Absent slots use no bits.
pub struct Buffers<P: u32, Q: u32, W: u32, D: bool, R: bool> {
    demux_valid: bits[P * (D as u32)][Q],
    demux_data: bits[W * (D as u32)][P][Q],
    pop_valid: bits[Q * (R as u32)],
    pop_data: bits[W * (R as u32)][Q],
}

/// Accumulate ready across destinations and one output word per destination.
pub struct Output<P: u32, Q: u32, W: u32> {
    push_ready: bits[P],
    pop_valid: bits[Q],
    pop_data: bits[W][Q],
}

/// The mux arbitrates requests, which can be older than the incoming
/// pushes. Its ready input accounts for any space in the output register.
pub struct Route<P: u32, W: u32> {
    selected: bits[P],
    incoming: bits[P],
    requests: bits[P],
    words: bits[W][P],
    ready: bool,
    head: fwd::State<W>,
    pop_ready: bool,
}

/// Route inputs to destination j before applying its arbitration policy.
/// Selection, unlike validity, also routes ready for idle sources.
pub fn route<P: u32, Q: u32, W: u32, D: bool, R: bool>
    (buffers: Buffers<P, Q, W, D, R>, j: u32, push_valid: bits[P], push_data: bits[W][P],
     push_dest_id: bits[mux_bin::select_width(Q)][P], pop_ready: bits[Q]) -> Route<P, W> {
    const_assert!(P >= 1 && Q >= 1 && W >= 1);

    // Bedrock ignores the selector for one destination. Otherwise a
    // spare code selects nothing; we return zero for its undefined ready.
    let (selected, words) = for (i, (mask, data)): (u32, (bits[P], bits[W][P])) in 0..P {
        let hit = Q == 1 || (push_dest_id[i] as u32) == j;
        let word = if D { buffers.demux_data[j][i] as bits[W] } else { push_data[i] };
        (bit_slice_update(mask, i, hit), update(data, i, word))
    }((0, push_data));
    let incoming = push_valid & selected;
    let requests = if D { buffers.demux_valid[j] as bits[P] } else { incoming };
    let head = fwd::State<W> {
        valid: (buffers.pop_valid as bits[Q])[j+:u1],
        data: buffers.pop_data[j] as bits[W],
    };
    let pop_ready = pop_ready[j+:u1];
    let ready = if R { fwd::push_ready(head.valid, pop_ready) } else { pop_ready };
    Route<P, W> { selected, incoming, requests, words, ready, head, pop_ready }
}

/// Apply the mux's ready mask and live offer to destination j. Both stages
/// can drain and refill on one edge. Other destinations are untouched.
pub fn advance<P: u32, Q: u32, W: u32, D: bool, R: bool>
    (ports: Output<P, Q, W>, buffers: Buffers<P, Q, W, D, R>, j: u32, route: Route<P, W>,
     push_data: bits[W][P], mux_ready: bits[P], valid: bool, data: bits[W])
    -> (Output<P, Q, W>, Buffers<P, Q, W, D, R>) {
    let live = fwd::State<W> { valid, data };
    let pop = if R { route.head } else { live };
    let (_, head) = fwd::transfer(route.head, valid, data, route.pop_ready);

    // An empty crosspoint can fill even when the mux is stalled.
    const B = W * (D as u32);
    let (room, filled, saved) =
        for (i, (room, filled, saved)): (u32, (bits[P], bits[P], bits[B][P])) in 0..P {
            let slot = fwd::State<W> { valid: route.requests[i+:u1], data: route.words[i] };
            let (can_push, after) =
                fwd::transfer(slot, route.incoming[i+:u1], push_data[i], mux_ready[i+:u1]);
            (
                bit_slice_update(room, i, can_push), bit_slice_update(filled, i, after.valid),
                update(saved, i, after.data as bits[B]),
            )
        }((0, 0, buffers.demux_data[j]));
    let demux_ready = if D { room } else { mux_ready };
    let ports = Output<P, Q, W> {
        push_ready: ports.push_ready | (route.selected & demux_ready),
        pop_valid: bit_slice_update(ports.pop_valid, j, pop.valid),
        pop_data: update(ports.pop_data, j, pop.data),
    };
    let next = Buffers<P, Q, W, D, R> {
        demux_valid: update(buffers.demux_valid, j, filled as bits[P * (D as u32)]),
        demux_data: update(buffers.demux_data, j, saved),
        pop_valid: bit_slice_update(buffers.pop_valid, j, head.valid as bits[R as u32]),
        pop_data: update(buffers.pop_data, j, head.data as bits[W * (R as u32)]),
    };
    (ports, next)
}
