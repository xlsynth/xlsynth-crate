// SPDX-License-Identifier: Apache-2.0

//! Check that BX can discard into `_` but cannot read it back.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Err(message) = xlsynth_bx_fuzz::check_sink_only_wildcard(data) {
        panic!("{message}");
    }
});
