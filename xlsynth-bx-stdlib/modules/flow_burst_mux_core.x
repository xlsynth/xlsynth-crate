// SPDX-License-Identifier: Apache-2.0

import arb_grant_hold;
import mux_onehot;

/// Before the first beat transfers, a new arrival can preempt a stalled offer.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid_unstable: bool,
    pop_last_unstable: bool,
    pop_data_unstable: bits[W],
}

/// Returns (outputs, hold_after, start). Only an accepted first beat lets
/// the arbiter advance. A held lane keeps the grant even when it pauses.
pub fn transfer<N: u32, W: u32>
    (hold: bits[N], candidate: bits[N], push_valid: bits[N], push_last: bits[N],
     push_data: bits[W][N], pop_ready: bool) -> (Output<N, W>, bits[N], bool) {
    const_assert!(N >= 1 && W >= 1);

    // Propose an enabled update first: whether a beat transfers depends on
    // the holder's effective grant, not the arbiter's candidate.
    let (owner, proposed) =
        arb_grant_hold::transfer(hold, !(push_valid & push_last), true, candidate);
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
    let accepted = valid && pop_ready;
    let next = if accepted { proposed } else { hold };
    (output, next, accepted && owner.enable_priority_update_to_arb)
}
