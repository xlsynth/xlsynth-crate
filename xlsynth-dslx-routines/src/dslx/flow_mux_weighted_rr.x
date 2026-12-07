// SPDX-License-Identifier: Apache-2.0

import arb_weighted_rr as arb;
import mux_onehot;

/// Ready/valid outputs and the word currently offered by the selected lane.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],
    pop_valid_unstable: bool,
    pop_data_unstable: bits[W],
}

/// Route a weighted arbiter's grant to the flow interface. The selected lane
/// drives the payload even while stalled. With one lane its data always passes through.
pub fn flow_mux_outputs<N: u32, W: u32>
    (grant: bits[N], push_valid: bits[N], push_data: bits[W][N], pop_ready: bool) -> Output<N, W> {
    Output<N, W> {
        push_ready: if pop_ready { grant } else { 0 },
        pop_valid_unstable: push_valid != 0,
        pop_data_unstable: mux_onehot::mux_onehot(grant, push_data),
    }
}

/// Returns (outputs, state_after) for Bedrock's zero-latency weighted flow mux.
/// Initialize the before-state with arb_weighted_rr::arb_weighted_rr_init. Reset restores the
/// arbiter state. Otherwise only an accepted transfer advances it. During a
/// stall, a newly valid higher-priority lane can change the offered word.
/// Bedrock expects weights in 1..=MAX_WEIGHT, stable while traffic is ongoing.
pub fn flow_mux_weighted_rr_step
    <N: u32, W: u32, MAX_WEIGHT: u32, MAX_ACCUMULATED_WEIGHT: u32 = {MAX_WEIGHT},
     USE_PAIRWISE_ARB: bool = {false}>
    (state: arb::State<N, MAX_ACCUMULATED_WEIGHT>, rst: bool,
     cfg_weight: bits[arb::weight_width(MAX_WEIGHT)][N], push_valid: bits[N], push_data: bits[W][N],
     pop_ready: bool) -> (Output<N, W>, arb::State<N, MAX_ACCUMULATED_WEIGHT>) {
    let (grant, next) = arb::arb_weighted_rr_step<
        N, MAX_WEIGHT, MAX_ACCUMULATED_WEIGHT, USE_PAIRWISE_ARB>(
        state, rst, pop_ready, push_valid, cfg_weight);
    (flow_mux_outputs(grant, push_valid, push_data, pop_ready), next)
}
