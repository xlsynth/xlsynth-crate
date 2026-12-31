// SPDX-License-Identifier: Apache-2.0

import arb_rr;
import flow_burst_mux_core as core;
import flow_mux_rr_stable;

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
    const C = flow_mux_rr_stable::cursor_width(N);
    let last = if N == 1 { bits[N]:1 } else { state.last_grant as bits[N] };
    let candidate = push_valid & arb_rr::can_grant(last, push_valid);
    let (ports, hold, start) =
        core::transfer(state.hold, candidate, push_valid, push_last, push_data, pop_ready);
    let last_grant = if start { candidate as bits[C] } else { state.last_grant };

    // Preserve the public RR output type for existing DSLX and BX callers.
    let output = Output<N, W> {
        push_ready: ports.push_ready,
        pop_valid_unstable: ports.pop_valid_unstable,
        pop_last_unstable: ports.pop_last_unstable,
        pop_data_unstable: ports.pop_data_unstable,
    };
    (output, State<N> { last_grant, hold })
}
