// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub struct Pair<N: u32, M: u32> { x: u8 }
pub type Alias = Pair<1, 2>;
pub struct Plain { x: u8 }
struct Hidden<N: u32> { x: u8 }
pub fn value() -> u8 { u8:0 }
pub struct Small<N: u8> { x: u8 }
pub struct Generic<N: u32, T: type = u8> { x: T }
