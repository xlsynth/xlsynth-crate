// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub struct Tag<N:u32> { value:u8 }
pub type Item = Tag<8>;
pub fn flag<T:type>() -> bool { true }
