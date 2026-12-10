// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub struct Word { payload:u7 }
pub fn make() -> Word { Word { payload:u7:0 } }
pub fn filled<N:u32>() -> Word { Word { payload:N as u7 } }
pub fn measure<T:type>(value:T) -> u13 { u13:0 }
