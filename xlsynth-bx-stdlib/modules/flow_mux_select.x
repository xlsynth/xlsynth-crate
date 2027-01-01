// SPDX-License-Identifier: Apache-2.0

import flow_mux_select_unstable as live;
import flow_reg_fwd as fwd;
import mux_bin;

/// Only the selected input sees ready. The consumer sees the registered word.
pub struct Output<N: u32, W: u32> { push_ready: bits[N], pop_valid: bool, pop_data: bits[W] }

/// An empty or popping stage can admit the selected word. Changing select
/// cannot displace a stalled head, so there is no need to store the index.
pub fn transfer<N: u32, W: u32>
    (state: fwd::State<W>, select: bits[mux_bin::select_width(N)], push_valid: bits[N],
     push_data: bits[W][N], pop_ready: bool) -> (Output<N, W>, fwd::State<W>) {
    let ready = fwd::push_ready(state.valid, pop_ready);
    let offer = live::flow_mux_select_unstable(select, push_valid, push_data, ready);
    let (_, next) =
        fwd::transfer(state, offer.pop_valid_unstable, offer.pop_data_unstable, pop_ready);
    let output =
        Output<N, W> { push_ready: offer.push_ready, pop_valid: state.valid, pop_data: state.data };
    (output, next)
}
