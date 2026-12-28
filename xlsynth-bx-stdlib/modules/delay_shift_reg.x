// SPDX-License-Identifier: Apache-2.0

/// The current stages, with stage zero in the low word and the last stage on shift_out.
pub struct Output<W: u32, N: u32> { value: bits[W * N], shift_out: bits[W] }

/// Reinit selects the words to shift, not a replacement for the shift result.
/// Truncation drops the oldest word, leaving just shift_in when N is one.
pub fn transfer<W: u32, N: u32>
    (stages: bits[W * N], reinit: bool, initial_value: bits[W * N], shift_en: bool,
     shift_in: bits[W]) -> (Output<W, N>, bits[W * N]) {
    const_assert!(W >= 1 && N >= 1);
    let output = Output<W, N> { value: stages, shift_out: stages[-(W as s32):] };
    let base = if reinit { initial_value } else { stages };
    let next = if shift_en { (base ++ shift_in) as bits[W * N] } else { base };
    (output, next)
}
