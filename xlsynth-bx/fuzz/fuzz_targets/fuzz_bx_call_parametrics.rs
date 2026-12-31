// SPDX-License-Identifier: Apache-2.0

//! Vary call syntax independently of the visible binding and loop count.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Err(message) = xlsynth_bx_fuzz::check_call_parametrics(data) {
        panic!("{message}");
    }
});
