// SPDX-License-Identifier: Apache-2.0

pub fn fixed() -> u13 { u13:0 }
pub fn echo<N:u32>(x:uN[N]) -> uN[N] { x }
struct Packet { payload:u11 }
pub type Wire = Packet;
pub fn packet<N:u32>(x:uN[N]) -> Wire { Packet { payload:x as u11 } }
