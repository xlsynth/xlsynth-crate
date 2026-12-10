// SPDX-License-Identifier: Apache-2.0
pub struct Tagged<A: u32, B: u32 = {A + A}> { tag: u8 }
pub type Short = Tagged<u32:3>;
pub type Full = Tagged<u32:3, u32:6>;
