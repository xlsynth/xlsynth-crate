// SPDX-License-Identifier: Apache-2.0
fn split(samples: u4[2]) -> (u3, u5) {
    (samples[u32:0] as u3, samples[u32:1] as u5)
}
fn join_bits(lo: u3, hi: u5) -> u8 { lo ++ hi }
fn combine(lo: u3, hi: u5) -> u8 { join_bits(lo, hi) }
