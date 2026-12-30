// SPDX-License-Identifier: Apache-2.0

//! Check that naming a single subexpression preserves BX inference.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Err(error) = xlsynth_bx_fuzz::check_let_extraction(data) {
        panic!("{error}");
    }
});
