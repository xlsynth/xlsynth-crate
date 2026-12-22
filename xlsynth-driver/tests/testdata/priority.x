// SPDX-License-Identifier: Apache-2.0

// Exercise the one-hot result of 1 << std::clog2(x) without importing the
// standard library on every invocation of the driver.
pub fn main(x: u32) -> u32 {
    let amount = if x >= u32:1 { u32:32 - clz(x - u32:1) } else { u32:0 };
    u32:1 << amount
}
