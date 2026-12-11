// SPDX-License-Identifier: Apache-2.0

pub fn add(a: u32, b: u32) -> u32 {
    a + b
}

pub fn id<N: u32 = {32}>(x: bits[N]) -> bits[N] {
    x
}
