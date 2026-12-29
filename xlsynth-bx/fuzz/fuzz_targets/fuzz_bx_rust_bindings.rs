// SPDX-License-Identifier: Apache-2.0

#![no_main]

#[path = "../../tests/support/exchange.rs"]
mod exchange;

use libfuzzer_sys::fuzz_target;
use xlsynth_pir::ir_random::{DepletableBytes, EntropySource};
use xlsynth_pir_compiler::block::CompiledBlock;

// Reuse the JIT code, never the register state, across fuzz inputs.
thread_local! {
    static BLOCK: CompiledBlock = exchange::compile().expect("compile exchange");
}

fuzz_target!(|data: &[u8]| {
    let mut bytes = DepletableBytes::new(data);
    let seed = bytes.take_u64();
    let holds = bytes.take_u64();
    BLOCK.with(|block| exchange::compare_trace(block, seed, holds).unwrap());
});
