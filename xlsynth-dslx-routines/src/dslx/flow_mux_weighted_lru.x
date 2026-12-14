// SPDX-License-Identifier: Apache-2.0

import arb_weight;
import arb_weighted_lru as arb;
import flow_mux_weighted;

/// Returns the live offer and the arbitration state after this cycle.
/// Only an accepted pop advances the order and balances. A higher-priority
/// arrival can change the offered word during a stall. Bedrock expects
/// weights in 1..=MAX_WEIGHT, stable while traffic is ongoing.
pub fn transfer<N: u32, W: u32, MAX_WEIGHT: u32, MAX_ACCUMULATED_WEIGHT: u32 = {MAX_WEIGHT}>
    (state: arb::State<N, MAX_ACCUMULATED_WEIGHT>,
     cfg_weight: bits[arb_weight::weight_width(MAX_WEIGHT)][N], push_valid: bits[N],
     push_data: bits[W][N], pop_ready: bool)
    -> (flow_mux_weighted::Output<N, W>, arb::State<N, MAX_ACCUMULATED_WEIGHT>) {
    let (grant, next) = arb::transfer<N, MAX_WEIGHT, MAX_ACCUMULATED_WEIGHT>(
        state, pop_ready, push_valid, cfg_weight);
    (flow_mux_weighted::outputs(grant, push_valid, push_data, pop_ready), next)
}
