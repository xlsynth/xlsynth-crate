// SPDX-License-Identifier: Apache-2.0

/// Tap i occupies the word starting at bit i * W. The last tap drives out_data.
pub struct Output<W: u32, N: u32> { out_data: bits[W], out_stages: bits[W * (N + 1)] }

/// Fill the N registered taps with the same word.
pub fn initial<W: u32, N: u32>(value: bits[W]) -> bits[W * N] {
    for (i, history): (u32, bits[W * N]) in 0..N {
        bit_slice_update(history, i * W, value)
    }(bits[W * N]:0)
}

/// Returns the live taps and proposed history for either delay line.
/// The low word of history holds tap 1. Prepending history to the input
/// exposes all taps. Dropping the oldest word advances every stage.
pub fn transfer<W: u32, N: u32>
    (history: bits[W * N], in_data: bits[W]) -> (Output<W, N>, bits[W * N]) {
    const_assert!(W >= 1);
    let out_stages = history ++ in_data;
    let out_data = out_stages[-(W as s32):];
    (Output<W, N> { out_data, out_stages }, out_stages as bits[W * N])
}
