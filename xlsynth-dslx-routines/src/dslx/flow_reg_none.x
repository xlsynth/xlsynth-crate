// SPDX-License-Identifier: Apache-2.0

/// The single buffered word. Its data is observable while valid is set.
pub struct State<W: u32> { valid: bool, data: bits[W] }

/// The combinational ready/valid interface and the word offered to the consumer.
pub struct Output<W: u32> { push_ready: bool, pop_valid: bool, pop_data: bits[W] }

/// Returns (outputs, state_after) given the before-state and this cycle's inputs.
/// An empty stage offers the live input and stores an accepted word if the
/// consumer stalls. A full stage offers the stored head and can replace it
/// with a new word on the same transition that pops the head.
///
/// Synchronous reset empties the after-state. The unreset payload still
/// captures on its normal enable, including on a reset transition.
pub fn flow_reg_none_step<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (Output<W>, State<W>) {
    const_assert!(W >= 1);
    let push_ready = !state.valid || pop_ready;
    let output = Output<W> {
        push_ready,
        pop_valid: state.valid || push_valid,
        pop_data: if state.valid { state.data } else { push_data },
    };
    let capture = push_valid && push_ready && (state.valid || !pop_ready);
    let next = State<W> {
        valid: !rst && (capture || (state.valid && !pop_ready)),
        data: if capture { push_data } else { state.data },
    };
    (output, next)
}

/// Checks each occupancy case, including the raw payload after reset and bypass.
fn matches_one_entry_queue<W: u32>
    (state: State<W>, rst: bool, push_valid: bool, push_data: bits[W], pop_ready: bool) -> bool {
    let (output, next) = flow_reg_none_step(state, rst, push_valid, push_data, pop_ready);
    if state.valid {
        output.push_ready == pop_ready && output.pop_valid && output.pop_data == state.data &&
        next.valid == (!rst && (!pop_ready || push_valid)) &&
        next.data == (if pop_ready && push_valid { push_data } else { state.data })
    } else {
        let stalled = push_valid && !pop_ready;
        output.push_ready && output.pop_valid == push_valid && output.pop_data == push_data &&
        next.valid == (!rst && stalled) &&
        next.data == (if stalled { push_data } else { state.data })
    }
}

#[quickcheck(exhaustive)]
fn qc_flow_reg_none_u2
    (state: State<2>, rst: bool, push_valid: bool, push_data: u2, pop_ready: bool) -> bool {
    matches_one_entry_queue(state, rst, push_valid, push_data, pop_ready)
}

#[quickcheck]
fn qc_flow_reg_none_u32
    (state: State<32>, rst: bool, push_valid: bool, push_data: u32, pop_ready: bool) -> bool {
    matches_one_entry_queue(state, rst, push_valid, push_data, pop_ready)
}
