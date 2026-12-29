// SPDX-License-Identifier: Apache-2.0

#![no_main]

use libfuzzer_sys::fuzz_target;
use vastly_fuzz::vast_assignments;

fuzz_target!(|data: &[u8]| vast_assignments::check(data));
