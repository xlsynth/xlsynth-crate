// SPDX-License-Identifier: Apache-2.0
pub struct Tag<N: u32, Flag: bool = {N != u32:0}, X: u8 = {u8:2}> { data: uN[N] }
