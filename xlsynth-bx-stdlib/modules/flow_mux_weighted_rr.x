// SPDX-License-Identifier: Apache-2.0

import arb_weighted_rr as arb;
import flow_mux_weighted;

/// The offer is deterministic for given inputs and arbiter state. `_unstable`
/// means the offer can change between cycles while `pop_ready` is low.
pub struct Output<N: u32, W: u32> {
    push_ready: bits[N],  // Only the winner sees ready, and only when `pop_ready` is high.
    /// High if any lane is valid. It can fall during a stall only if all lanes withdraw.
    pop_valid_unstable: bool,
    /// The current winner's word. A higher-priority arrival can replace it during a stall.
    /// Sample it on the cycle when both `pop_valid_unstable` and `pop_ready` are high.
    pop_data_unstable: bits[W],
}

/// Keep the original round-robin entry point for callers routing their own grant.
pub fn flow_mux_outputs<N: u32, W: u32>
    (grant: bits[N], push_valid: bits[N], push_data: bits[W][N], pop_ready: bool) -> Output<N, W> {
    let output = flow_mux_weighted::outputs(grant, push_valid, push_data, pop_ready);
    Output<N, W> {
        push_ready: output.push_ready,
        pop_valid_unstable: output.pop_valid_unstable,
        pop_data_unstable: output.pop_data_unstable,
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
