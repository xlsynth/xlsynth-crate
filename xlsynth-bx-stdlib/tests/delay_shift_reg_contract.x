// SPDX-License-Identifier: Apache-2.0

import delay_shift_reg;

/// Check each stage against its own word or its predecessor. For a simultaneous
/// reload and shift, the predecessor comes from the load port, not stored state.
fn stages_match<W: u32, N: u32>
    (before: bits[W * N], reinit: bool, initial_value: bits[W * N], shift_en: bool,
     shift_in: bits[W]) -> bool {
    let (ports, after) =
        delay_shift_reg::transfer<W, N>(before, reinit, initial_value, shift_en, shift_in);
    let (last, _, ok) = for (i, (prev, prev_init, ok)): (u32, (bits[W], bits[W], bool)) in 0..N {
        let word = before[(i * W)+:bits[W]];
        let init = initial_value[(i * W)+:bits[W]];
        let expected = if reinit {
            if shift_en { prev_init } else { init }
        } else {
            if shift_en { prev } else { word }
        };
        (word, init, ok && after[(i * W)+:bits[W]] == expected)
    }((shift_in, shift_in, true));
    ok && ports.value == before && ports.shift_out == last
}

#[quickcheck(exhaustive)]
fn qc_one_stage(before: u1, reinit: bool, init: u1, shift_en: bool, input: u1) -> bool {
    stages_match<1, 1>(before, reinit, init, shift_en, input)
}

#[quickcheck]
fn qc_three_bytes(before: u24, reinit: bool, init: u24, shift_en: bool, input: u8) -> bool {
    stages_match<8, 3>(before, reinit, init, shift_en, input)
}

#[quickcheck]
fn qc_wide
    (before: bits[325], reinit: bool, init: bits[325], shift_en: bool, input: bits[65]) -> bool {
    stages_match<65, 5>(before, reinit, init, shift_en, input)
}
