// SPDX-License-Identifier: Apache-2.0

#![no_main]

#[path = "../../tests/common/block_equiv.rs"]
mod block_equiv;

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| block_equiv::compare_random_block(data));
