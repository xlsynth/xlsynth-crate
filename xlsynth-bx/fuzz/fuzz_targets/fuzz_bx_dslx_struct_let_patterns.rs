// SPDX-License-Identifier: Apache-2.0

//! Compare BX record bindings to native DSLX bindings and explicit field reads.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Err(error) = xlsynth_bx_fuzz::check_struct_let_patterns(data) {
        panic!("{error}");
    }
});
