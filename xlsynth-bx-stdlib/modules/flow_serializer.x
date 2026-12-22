// SPDX-License-Identifier: Apache-2.0

import counter;
import mux_bin;

/// A narrow slice of the live input word, with its metadata repeated.
/// push_ready acknowledges the whole word, not each outgoing slice.
pub struct Output<POP_WIDTH: u32, METADATA_WIDTH: u32> {
    push_ready: bool,
    pop_valid: bool,
    pop_data: bits[POP_WIDTH],
    pop_last: bool,
    pop_metadata: bits[METADATA_WIDTH],
}

/// Returns (outputs, next slice index) for br_flow_serializer. Hold the
/// entire offer stable until push_ready. On a final word the tail count
/// must be smaller than the ratio; on other words it is ignored. MSB_FIRST
/// reverses the order of slices, never the bits within a slice.
pub fn transfer<PUSH_WIDTH: u32, POP_WIDTH: u32, METADATA_WIDTH: u32, MSB_FIRST: bool = {false}>
    (index: bits[ceillog2(PUSH_WIDTH / POP_WIDTH)], push_valid: bool, push_data: bits[PUSH_WIDTH],
     push_last: bool,
     push_last_dont_care_count: bits[mux_bin::select_width(PUSH_WIDTH / POP_WIDTH)],
     push_metadata: bits[METADATA_WIDTH], pop_ready: bool)
    -> (Output<POP_WIDTH, METADATA_WIDTH>, bits[ceillog2(PUSH_WIDTH / POP_WIDTH)]) {
    const_assert!(POP_WIDTH >= 1 && PUSH_WIDTH >= POP_WIDTH && PUSH_WIDTH % POP_WIDTH == 0);
    const_assert!(METADATA_WIDTH >= 1);
    const R = PUSH_WIDTH / POP_WIDTH;
    const I = mux_bin::select_width(R);
    let id = index as bits[I];
    let end = (R - 1) as bits[I];
    let skip = if push_last && R > 1 { push_last_dont_care_count } else { 0 };
    let done = id + skip == end;

    // Array element zero is the most significant slice in DSLX.
    let lane = if MSB_FIRST { id } else { end - id };
    let slices = push_data as bits[POP_WIDTH][R];
    let word = mux_bin::mux_bin<R, POP_WIDTH>(lane, slices);
    let output = Output<POP_WIDTH, METADATA_WIDTH> {
        // Like Bedrock, this may depend on last and the count even when idle.
        push_ready: pop_ready && done,
        pop_valid: push_valid,
        pop_data: word.out_data,
        pop_last: push_last && done,
        pop_metadata: push_metadata,
    };
    let next = if R == 1 {
        index
    } else {
        // Wrap at the full word boundary; reinitialize on an early last.
        let take = pop_ready && push_valid;
        let (_, after) = counter::transfer<I, 1>(
            end, 1, id, take && output.pop_last, 0, take && !output.pop_last, 1, false, 0);
        after as bits[ceillog2(R)]
    };
    (output, next)
}
