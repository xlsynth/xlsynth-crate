// SPDX-License-Identifier: Apache-2.0

pub struct Tag<N: u32 = {u32:7}, M: u32 = {N + N}> { value: u8 }
pub type Seven = Tag<7>;
pub fn make(x: u8) -> Seven { Seven { value: x } }
