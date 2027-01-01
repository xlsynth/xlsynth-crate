// SPDX-License-Identifier: Apache-2.0

import flow_demux_select_unstable as live;
import flow_reg_fwd as fwd;
import mux_bin;

/// Each destination has its own forward register.
pub struct State<N: u32, W: u32> { valid: bits[N], data: bits[W][N] }

/// Ready comes from the selected register. All lanes expose their current heads.
pub struct Output<N: u32, W: u32> { push_ready: bool, pop_valid: bits[N], pop_data: bits[W][N] }

/// Only the selected lane can fill, but any number of lanes can pop.
/// A full lane can accept its replacement on the edge that drains it.
pub fn transfer<N: u32, W: u32>
    (state: State<N, W>, select: bits[mux_bin::select_width(N)], push_valid: bool,
     push_data: bits[W], pop_ready: bits[N]) -> (Output<N, W>, State<N, W>) {
    const_assert!(N >= 1 && W >= 1);
    let ready = for (i, ready): (u32, bits[N]) in 0..N {
        bit_slice_update(ready, i, fwd::push_ready(state.valid[i+:u1], pop_ready[i+:u1]))
    }(0);
    let offer = live::flow_demux_select_unstable(select, push_valid, push_data, ready);
    let next = for (i, next): (u32, State<N, W>) in 0..N {
        let head = fwd::State<W> { valid: state.valid[i+:u1], data: state.data[i] };
        let (_, after) = fwd::transfer(
            head, offer.pop_valid_unstable[i+:u1], offer.pop_data_unstable[i], pop_ready[i+:u1]);
        State<N, W> {
            valid: bit_slice_update(next.valid, i, after.valid),
            data: update(next.data, i, after.data),
        }
    }(state);
    let output =
        Output<N, W> { push_ready: offer.push_ready, pop_valid: state.valid, pop_data: state.data };
    (output, next)
}
