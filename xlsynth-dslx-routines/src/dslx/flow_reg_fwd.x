// SPDX-License-Identifier: Apache-2.0

/// The registered pop outputs of a one-entry forward flow register.
pub struct State<W: u32> { valid: bool, data: bits[W] }

/// Returns the current push_ready and the state after the next rising edge.
///
/// The pop side observes state.valid and state.data before the edge. A full
/// register can accept a replacement on the same edge as a pop. Synchronous
/// active-high reset clears valid. Data samples push_data whenever push_valid
/// and push_ready are both set, even on a reset edge. Otherwise it holds.
/// Use the BX block flow_reg_fwd_block::br_flow_reg_fwd for clocked RTL ports.
pub fn flow_reg_fwd_step<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (bool, State<W>) {
    const_assert!(W >= 1);
    let push_ready = !state.valid || pop_ready;
    let valid = !rst && (!push_ready || push_valid);
    let data = if push_valid && push_ready { push_data } else { state.data };
    (push_ready, State { valid, data })
}

/// Checks occupancy and payload by deciding which transfers a one-entry FIFO permits.
fn matches_fifo<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool) -> bool {
    let (push_ready, next) = flow_reg_fwd_step(state, rst, push_valid, push_data, pop_ready);
    let popped = state.valid && pop_ready;
    let space = !state.valid || popped;
    let pushed = space && push_valid;
    push_ready == space && next.valid == (!rst && (pushed || (state.valid && !popped))) &&
    next.data == (if pushed { push_data } else { state.data })
}

#[quickcheck(exhaustive)]
fn qc_flow_reg_fwd_u2
    (state: State<2>, rst: bool, push_valid: bool, push_data: u2, pop_ready: bool) -> bool {
    matches_fifo(state, rst, push_valid, push_data, pop_ready)
}

#[quickcheck]
fn qc_flow_reg_fwd_u32
    (state: State<32>, rst: bool, push_valid: bool, push_data: u32, pop_ready: bool) -> bool {
    matches_fifo(state, rst, push_valid, push_data, pop_ready)
}
