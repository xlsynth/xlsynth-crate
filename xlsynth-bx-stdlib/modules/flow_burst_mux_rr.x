// SPDX-License-Identifier: Apache-2.0

import arb_grant_hold;
import arb_rr;
import flow_mux_rr_stable;
import mux_onehot;

/// Even a singleton needs a hold bit: an idle lane sees ready only inside a burst.
pub struct State<N: u32> { last_grant: bits[flow_mux_rr_stable::cursor_width(N)], hold: bits[N] }

/// Before the first beat transfers, a new arrival can preempt a stalled offer.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid_unstable: bool,
    pop_last_unstable: bool,
    pop_data_unstable: bits[W],
}

/// Returns (outputs, state_after). The first accepted beat advances priority.
/// Until an accepted last beat, only the owner can transfer, even if it pauses.
pub fn transfer<N: u32, W: u32>
    (state: State<N>, push_valid: bits[N], push_last: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (Output<N, W>, State<N>) {
    const_assert!(N >= 1 && W >= 1);
    const C = flow_mux_rr_stable::cursor_width(N);
    let last = if N == 1 { bits[N]:1 } else { state.last_grant as bits[N] };
    let candidate = push_valid & arb_rr::can_grant(last, push_valid);

    // Propose an enabled update first: whether a beat transfers depends on
    // the holder's effective grant, not the arbiter's candidate.
    let (owner, hold) =
        arb_grant_hold::transfer(state.hold, !(push_valid & push_last), true, candidate);
    let grant = owner.grant;
    let valid = (grant & push_valid) != 0;
    let payload = for (i, words): (u32, bits[W + 1][N]) in 0..N {
        update(words, i, push_last[i+:u1] ++ push_data[i])
    }(zero!<bits[W + 1][N]>());
    let word = mux_onehot::mux_onehot(grant, payload);
    let output = Output<N, W> {
        push_ready: if pop_ready { grant } else { 0 },
        pop_valid_unstable: valid,
        pop_last_unstable: word[W+:u1],
        pop_data_unstable: word as bits[W],
    };
    let next = if valid && pop_ready {
        let last_grant = if owner.enable_priority_update_to_arb {
            candidate as bits[C]
        } else {
            state.last_grant
        };
        State<N> { last_grant, hold }
    } else {
        state
    };
    (output, next)
}
