// SPDX-License-Identifier: Apache-2.0

pub fn widen(x:u8) -> u16 { x as u16 }
pub fn square(x:u16) -> u32 { let wide = x as u32; wide * wide }
