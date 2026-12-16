// SPDX-License-Identifier: Apache-2.0

/// A one-entry reverse flow register is empty when push_ready is high.
/// The stored data supplies the pop side while the register is full.
pub struct State<W: u32> { push_ready: bool, data: bits[W] }

/// The push handshake and the word offered to the pop side in this cycle.
pub struct Output<W: u32> { push_ready: bool, pop_valid: bool, pop_data: bits[W] }

/// Returns (outputs, state_after) for a reverse ready/valid stage.
/// When empty, the stage passes push_valid and push_data directly to the pop side.
/// If an accepted push stalls there, the stage saves the word. While full it offers
/// the saved word and holds push_ready low, including on the cycle the word is popped.
///
/// The BX block empties the stage on reset edges. The data register can still
/// capture a stalled push on that transition. Otherwise it retains its contents.
pub fn transfer<W: u32>
    (state: State<W>, push_valid: bool, push_data: bits[W], pop_ready: bool)
    -> (Output<W>, State<W>) {
    const_assert!(W >= 1);
    let push_ready = state.push_ready;
    let pop_valid = !push_ready || push_valid;
    let pop_data = if push_ready { push_data } else { state.data };
    let capture = push_ready && push_valid && !pop_ready;
    let next = State<W> {
        push_ready: pop_ready || (push_ready && !push_valid),
        data: if capture { push_data } else { state.data },
    };
    (Output<W> { push_ready, pop_valid, pop_data }, next)
}

/// Decide occupancy from transfers through a one-entry FIFO with empty bypass.
fn matches_fifo<W: u32>
    (state: State<W>, push_valid: bool, push_data: bits[W], pop_ready: bool) -> bool {
    let (output, next) = transfer(state, push_valid, push_data, pop_ready);
    let occupied = !state.push_ready;
    let pushed = !occupied && push_valid;
    let offered = occupied || pushed;
    let popped = offered && pop_ready;
    let pending = offered && !popped;
    output.push_ready == !occupied && output.pop_valid == offered &&
    output.pop_data == (if occupied { state.data } else { push_data }) &&
    next.push_ready == !pending &&
    next.data == (if pushed && !popped { push_data } else { state.data })
}

#[quickcheck(exhaustive)]
fn qc_flow_reg_rev_u2(state: State<2>, push_valid: bool, push_data: u2, pop_ready: bool) -> bool {
    matches_fifo(state, push_valid, push_data, pop_ready)
}

#[quickcheck]
fn qc_flow_reg_rev_u32
    (state: State<32>, push_valid: bool, push_data: u32, pop_ready: bool) -> bool {
    matches_fifo(state, push_valid, push_data, pop_ready)
}
