// SPDX-License-Identifier: Apache-2.0

import arb_rr_model as model;
import flow_xbar_rr as xbar;

#[quickcheck(exhaustive)]
fn qc_default(valid: bool, data: bool, dest: u1, ready: bool) -> bool {
    let state = zero!<xbar::State<1, 1, 1, false, false>>();
    let (ports, _) = xbar::transfer<1, 1, 1>(state, valid, [data], [dest], ready);
    ports.push_ready == ready && ports.pop_valid == valid && ports.pop_data == [data]
}

/// With only one source even idle destinations see the broadcast word.
#[quickcheck(exhaustive)]
fn qc_one_source(valid: bool, data: u4, dest: u2, ready: u3) -> bool {
    let state = zero!<xbar::State<1, 3, 4, false, false>>();
    let (ports, _) = xbar::transfer<1, 3, 4>(state, valid, [data], [dest], ready);
    ports.push_ready == ready[dest+:u1] && ports.pop_valid == (valid as u3) << dest &&
    ports.pop_data == [data, data, data]
}

/// Count copies of an arbitrary word waiting for destination j, including
/// duplicates from different sources and a possible stalled output.
fn copies<D: bool, R: bool>(state: xbar::State<3, 3, 8, D, R>, j: u32, word: u8) -> u32 {
    let head = (state.pop_valid as u3)[j+:u1] && (state.pop_data[j] as u8) == word;
    for (i, count): (u32, u32) in 0..3 {
        let occupied = (state.demux_valid[j] as u3)[i+:u1];
        count + ((occupied && (state.demux_data[j][i] as u8) == word) as u32)
    }(head as u32)
}

/// Exercise every legal independent cursor and occupancy in all four modes.
/// Count transfers at the external ports, not internal register enables.
fn balanced<D: bool, R: bool>
    (state: xbar::State<3, 3, 8, D, R>, valid: u3, data: u8[3], dest: u2[3], ready: u3, word: u8)
    -> bool {
    let (ports, next) = xbar::transfer<3, 3, 8, D, R>(state, valid, data, dest, ready);
    let spare = for (i, ok): (u32, bool) in 0..3 {
        ok && (dest[i] != 3 || !ports.push_ready[i+:u1])
    }(true);
    for (j, ok): (u32, bool) in 0..3 {
        let (incoming, pushes) = for (i, (mask, count)): (u32, (u3, u32)) in 0..3 {
            let routed = valid[i+:u1] && (u3:1 << dest[i])[j+:u1];
            let push = routed && ports.push_ready[i+:u1] && data[i] == word;
            (bit_slice_update(mask, i, routed), count + (push as u32))
        }((0, 0));
        let pop = ports.pop_valid[j+:u1] && ready[j+:u1] && ports.pop_data[j] == word;
        let conserved = copies(state, j, word) + pushes == copies(next, j, word) + (pop as u32);

        // Every competing admission strictly shortens the search to a
        // waiting lane. A stalled mux must preserve that distance.
        let last = state.last_grant[j];
        let requests = if D { state.demux_valid[j] as u3 } else { incoming };
        let space = ready[j+:u1] || (R && !ports.pop_valid[j+:u1]);
        let served = if space { model::winner(last, requests) } else { u3:0 };
        let after = next.last_grant[j];
        let order = after == (if served != 0 { served } else { last });
        for (i, holds): (u32, bool) in 0..3 {
            let lost = served != 0 && requests[i+:u1] && !served[i+:u1];
            holds && (!lost || model::ahead(after, i) < model::ahead(last, i))
        }(ok && conserved && order)
    }(spare)
}

#[quickcheck]
fn qc_conservation_and_service
    (previous: u2[3], pending: u3[3], saved: u8[3][3], full: u3, heads: u8[3], valid: u3,
     data: u8[3], dest: u2[3], ready: u3, word: u8) -> bool {
    let last_grant = for (j, cursors): (u32, u3[3]) in 0..3 {
        update(cursors, j, u3:1 << (previous[j] % 3))
    }(zero!<u3[3]>());
    type Direct = xbar::State<3, 3, 8, false, false>;
    type Demux = xbar::State<3, 3, 8, true, false>;
    type Pop = xbar::State<3, 3, 8, false, true>;
    let direct = Direct { last_grant, ..zero!<Direct>() };
    let demux = Demux { last_grant, demux_valid: pending, demux_data: saved, ..zero!<Demux>() };
    let pop = Pop { last_grant, pop_valid: full, pop_data: heads, ..zero!<Pop>() };
    let both = xbar::State<3, 3, 8, true, true> {
        last_grant,
        demux_valid: pending,
        demux_data: saved,
        pop_valid: full,
        pop_data: heads,
    };
    balanced(direct, valid, data, dest, ready, word) &&
    balanced(demux, valid, data, dest, ready, word) && balanced(pop, valid, data, dest, ready, word) &&
    balanced(both, valid, data, dest, ready, word)
}
