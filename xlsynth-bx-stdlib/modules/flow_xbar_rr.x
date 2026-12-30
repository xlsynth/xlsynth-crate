// SPDX-License-Identifier: Apache-2.0

import arb_rr;
import flow_mux_rr;
import flow_mux_rr_stable;
import flow_reg_fwd as fwd;
import mux_bin;

/// Each destination has an independent cursor, an optional slot per source
/// before arbitration and an optional slot after it. Absent slots use no bits.
pub struct State<P: u32, Q: u32, W: u32, REGISTER_DEMUX_OUTPUTS: bool, REGISTER_POP_OUTPUTS: bool> {
    last_grant: bits[flow_mux_rr_stable::cursor_width(P)][Q],
    demux_valid: bits[P * (REGISTER_DEMUX_OUTPUTS as u32)][Q],
    demux_data: bits[W * (REGISTER_DEMUX_OUTPUTS as u32)][P][Q],
    pop_valid: bits[Q * (REGISTER_POP_OUTPUTS as u32)],
    pop_data: bits[W * (REGISTER_POP_OUTPUTS as u32)][Q],
}

/// Ready follows the selected destination even when the source is idle.
pub struct Output<P: u32, Q: u32, W: u32> {
    push_ready: bits[P],
    pop_valid: bits[Q],
    pop_data: bits[W][Q],
}

/// Reset gives source zero first priority at every destination.
pub fn initial_grants<P: u32, Q: u32>() -> bits[flow_mux_rr_stable::cursor_width(P)][Q] {
    [arb_rr::arb_rr_init<P>() as bits[flow_mux_rr_stable::cursor_width(P)], ...]
}

/// Returns (outputs, state_after) for br_flow_xbar_rr. A cursor advances
/// when its mux hands off a word, not when the source fills a demux slot
/// or a previously buffered word pops.
pub fn transfer
    <P: u32, Q: u32, W: u32, REGISTER_DEMUX_OUTPUTS: bool = {false},
     REGISTER_POP_OUTPUTS: bool = {false}>
    (state: State<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>, push_valid: bits[P],
     push_data: bits[W][P], push_dest_id: bits[mux_bin::select_width(Q)][P], pop_ready: bits[Q])
    -> (Output<P, Q, W>, State<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>) {
    const_assert!(P >= 1 && Q >= 1 && W >= 1);
    const D = REGISTER_DEMUX_OUTPUTS as u32;
    const R = REGISTER_POP_OUTPUTS as u32;
    const C = flow_mux_rr_stable::cursor_width(P);
    type S = State<P, Q, W, REGISTER_DEMUX_OUTPUTS, REGISTER_POP_OUTPUTS>;
    for (j, (ports, next)): (u32, (Output<P, Q, W>, S)) in 0..Q {
        // Bedrock ignores the selector for one destination. Otherwise a
        // spare code selects nothing; we return zero for its undefined ready.
        let (selected, words) = for (i, (mask, data)): (u32, (bits[P], bits[W][P])) in 0..P {
            let hit = Q == 1 || (push_dest_id[i] as u32) == j;
            let word = if REGISTER_DEMUX_OUTPUTS {
                state.demux_data[j][i] as bits[W]
            } else {
                push_data[i]
            };
            (bit_slice_update(mask, i, hit), update(data, i, word))
        }((0, push_data));
        let incoming = push_valid & selected;
        let occupied = state.demux_valid[j] as bits[P];
        let requests = if REGISTER_DEMUX_OUTPUTS { occupied } else { incoming };

        // A registered output can take a winner while empty, even if
        // downstream isn't ready. A full output can pop and refill.
        let head = fwd::State<W> {
            valid: (state.pop_valid as bits[Q])[j+:u1],
            data: state.pop_data[j] as bits[W],
        };
        let ready = pop_ready[j+:u1];
        let mux_ready =
            if REGISTER_POP_OUTPUTS { fwd::push_ready(head.valid, ready) } else { ready };
        let last = if P == 1 { bits[P]:1 } else { state.last_grant[j] as bits[P] };
        let (offer, next_last) = flow_mux_rr::transfer(last, requests, words, mux_ready);
        let live = fwd::State<W> { valid: offer.pop_valid_unstable, data: offer.pop_data_unstable };
        let pop = if REGISTER_POP_OUTPUTS { head } else { live };
        let (_, next_head) = fwd::transfer(head, live.valid, live.data, ready);

        // Each occupied crosspoint can be replaced on the same edge that
        // it wins. An empty one can fill even when the mux is stalled.
        let (room, filled, saved) =
            for (i, (room, filled, saved)): (u32, (bits[P], bits[P], bits[W * D][P])) in 0..P {
                let slot = fwd::State<W> { valid: occupied[i+:u1], data: words[i] };
                let (can_push, slot_next) =
                    fwd::transfer(slot, incoming[i+:u1], push_data[i], offer.push_ready[i+:u1]);
                (
                    bit_slice_update(room, i, can_push),
                    bit_slice_update(filled, i, slot_next.valid),
                    update(saved, i, slot_next.data as bits[W * D]),
                )
            }((0, 0, state.demux_data[j]));
        let demux_ready = if REGISTER_DEMUX_OUTPUTS { room } else { offer.push_ready };
        let ports = Output<P, Q, W> {
            push_ready: ports.push_ready | (selected & demux_ready),
            pop_valid: bit_slice_update(ports.pop_valid, j, pop.valid),
            pop_data: update(ports.pop_data, j, pop.data),
        };
        let next = S {
            last_grant: update(next.last_grant, j, next_last as bits[C]),
            demux_valid: update(next.demux_valid, j, filled as bits[P * D]),
            demux_data: update(next.demux_data, j, saved),
            pop_valid: bit_slice_update(next.pop_valid, j, next_head.valid as bits[R]),
            pop_data: update(next.pop_data, j, next_head.data as bits[W * R]),
        };
        (ports, next)
    }((zero!<Output<P, Q, W>>(), state))
}
