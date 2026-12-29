// SPDX-License-Identifier: Apache-2.0

#![no_main]

//! Compare loop-carried PIR array updates with unrolled RTL in Vastly.

use libfuzzer_sys::fuzz_target;
use xlsynth_codegen_fuzz::counted_for_array_updates;

fuzz_target!(|data: &[u8]| {
    counted_for_array_updates::check(data);
});
