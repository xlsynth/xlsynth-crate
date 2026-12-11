// SPDX-License-Identifier: Apache-2.0

struct Hidden { x:u8 }
pub struct Wrap { h:Hidden }
pub type Pair = (Hidden,u8);
pub fn consume<N:u32>(p:Pair)->u8 { p.0.x + p.1 + (N as u8) }
pub fn nested<N:u32>(p:(Pair,bool))->u8 { p.0.0.x + p.0.1 + (p.1 as u8) + (N as u8) }
