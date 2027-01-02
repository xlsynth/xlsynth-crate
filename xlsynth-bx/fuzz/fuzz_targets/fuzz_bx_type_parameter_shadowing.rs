// SPDX-License-Identifier: Apache-2.0

//! Check that a hidden type formal cannot affect the meaning of a local.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Err(message) = xlsynth_bx_fuzz::check_type_parameter_shadowing(data) {
        panic!("{message}");
    }
});
