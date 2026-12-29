// SPDX-License-Identifier: Apache-2.0

import counter;
import mux_bin;

/// The first received slice occupies the low bits of slices in either
/// ordering. The completing slice bypasses the registers.
pub struct State<PUSH_WIDTH: u32, POP_WIDTH: u32> {
    index: bits[ceillog2(POP_WIDTH / PUSH_WIDTH)],
    slices: bits[POP_WIDTH - PUSH_WIDTH],
}

/// A full word or a partial final word. The tail count is measured in
/// narrow slices at the end of the transmission order.
pub struct Output<PUSH_WIDTH: u32, POP_WIDTH: u32, METADATA_WIDTH: u32> {
    push_ready: bool,
    pop_valid: bool,
    pop_data: bits[POP_WIDTH],
    pop_last: bool,
    pop_last_dont_care_count: bits[mux_bin::select_width(POP_WIDTH / PUSH_WIDTH)],
    pop_metadata: bits[METADATA_WIDTH],
}

/// Returns (outputs, state_after) for br_flow_deserializer. Accept intermediate
/// slices even during backpressure. Hold a completing input stable until it
/// can pop. Metadata must be constant within a word; the last slice supplies it.
pub fn transfer<PUSH_WIDTH: u32, POP_WIDTH: u32, METADATA_WIDTH: u32, MSB_FIRST: bool = {false}>
    (state: State<PUSH_WIDTH, POP_WIDTH>, push_valid: bool, push_data: bits[PUSH_WIDTH],
     push_last: bool, push_metadata: bits[METADATA_WIDTH], pop_ready: bool)
    -> (Output<PUSH_WIDTH, POP_WIDTH, METADATA_WIDTH>, State<PUSH_WIDTH, POP_WIDTH>) {
    const_assert!(PUSH_WIDTH >= 1 && POP_WIDTH >= PUSH_WIDTH && POP_WIDTH % PUSH_WIDTH == 0);
    const_assert!(METADATA_WIDTH >= 1);
    const R = POP_WIDTH / PUSH_WIDTH;
    const I = mux_bin::select_width(R);
    let id = state.index as bits[I];
    let end = (R - 1) as bits[I];
    let completing = push_last || id == end;
    let push_ready = (pop_ready && completing) || (id < end && !(push_valid && push_last));
    let push = push_valid && push_ready;

    // Bedrock always drives the final position from the live bus. On an
    // early last, bypass the current position too. Unused tail bits need
    // not be zero, and may include slices of an earlier word.
    let buffered = push_data ++ state.slices;
    let pop_data = for (i, data): (u32, bits[POP_WIDTH]) in 0..R {
        let lane = if MSB_FIRST { R - 1 - i } else { i };
        let slice = if push_last && (id as u32) == i {
            push_data
        } else {
            buffered[(i * PUSH_WIDTH)+:bits[PUSH_WIDTH]]
        };
        bit_slice_update(data, lane * PUSH_WIDTH, slice)
    }(bits[POP_WIDTH]:0);
    let output = Output<PUSH_WIDTH, POP_WIDTH, METADATA_WIDTH> {
        push_ready,
        pop_valid: push_valid && completing,
        pop_data,
        pop_last: push_last,
        pop_last_dont_care_count: if push_last { end - id } else { 0 },
        pop_metadata: push_metadata,
    };

    // Build the saved prefix high to low, with one load enable per slice.
    // The final position is always live and has no storage.
    let slices = for (i, saved): (u32, bits[POP_WIDTH - PUSH_WIDTH]) in 1..R {
        let lane = R - 1 - i;
        let value = if push && !push_last && (id as u32) == lane {
            push_data
        } else {
            buffered[(lane * PUSH_WIDTH)+:bits[PUSH_WIDTH]]
        };
        (saved ++ value) as bits[POP_WIDTH - PUSH_WIDTH]
    }(bits[POP_WIDTH - PUSH_WIDTH]:0);
    let next = if R == 1 {
        id
    } else {
        let pop = pop_ready && output.pop_valid;
        let (_, after) =
            counter::transfer<I, 1, false>(end, 1, id, pop, 0, push && !pop, 1, false, 0);
        after
    };
    (output, State<PUSH_WIDTH, POP_WIDTH> { index: next as bits[ceillog2(R)], slices })
}
