// SPDX-License-Identifier: Apache-2.0

/// The pop-side validity and payload of a one-entry forward flow register.
pub struct State<W: u32> { valid: bool, data: bits[W] }

/// The forward stage can accept a word when empty or when its head can pop.
pub fn push_ready(valid: bool, pop_ready: bool) -> bool { !valid || pop_ready }

/// Computes push readiness and the next state before any reset of validity.
pub fn transfer<W: u32>
    (state: State<W>, push_valid: bool, push_data: bits[W], pop_ready: bool) -> (bool, State<W>) {
    const_assert!(W >= 1);
    let push_ready = push_ready(state.valid, pop_ready);
    let valid = !push_ready || push_valid;
    let data = if push_valid && push_ready { push_data } else { state.data };
    (push_ready, State { valid, data })
}

/// Transition function for a one-entry ready/valid stage. Given the state
/// before the transition and the handshake and reset inputs, it returns
/// (push_ready, state_after). The pop outputs are state.valid and state.data.
///
/// push_ready is true when the stage is empty or pop_ready is true. An
/// accepted push supplies the payload in state_after, even when rst is true.
/// Otherwise the payload is preserved. Reset clears validity in state_after.
/// Without reset, an accepted push or a stalled word leaves the stage valid.
/// Use the BX block flow_reg_fwd_block::br_flow_reg_fwd for clocked RTL ports.
pub fn flow_reg_fwd_step<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (bool, State<W>) {
    let (push_ready, next) = transfer(state, push_valid, push_data, pop_ready);
    (push_ready, State<W> { valid: !rst && next.valid, ..next })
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
