// SPDX-License-Identifier: Apache-2.0

/// Progress through the sweep. Initialize with busy false and addr zero.
pub struct State<D: u32> { busy: bool, addr: bits[ceillog2(D)] }

/// The write port reflects the before-state and the live initial value.
pub struct Output<D: u32, W: u32> {
    busy: bool,
    wr_valid: bool,
    wr_addr: bits[ceillog2(D)],
    wr_data: bits[W],
}

/// Start while idle schedules D consecutive writes beginning on the next
/// step. Busy ignores start, including on the last write. Hold initial_value
/// stable from the accepted start through the final write for a uniform fill.
pub fn transfer<D: u32, W: u32>
    (state: State<D>, initial_value: bits[W], start: bool) -> (Output<D, W>, State<D>) {
    const_assert!(D >= 2 && W >= 1);
    let ports = Output<D, W> {
        busy: state.busy,
        wr_valid: state.busy,
        wr_addr: state.addr,
        wr_data: initial_value,
    };
    let last = state.addr == (D - 1) as bits[ceillog2(D)];
    let busy = if state.busy { !last } else { start };
    let addr = if !state.busy {
        state.addr
    } else if last {
        0
    } else {
        state.addr + 1
    };
    (ports, State<D> { busy, addr })
}
