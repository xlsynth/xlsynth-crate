// SPDX-License-Identifier: Apache-2.0

#![no_main]

#[path = "../../tests/common/block_equiv.rs"]
mod block_equiv;

use libfuzzer_sys::fuzz_target;

// Checks pre-edge outputs, state commits, events, and rollback after failed
// clocks.
fuzz_target!(|data: &[u8]| block_equiv::check_random_block(data));
