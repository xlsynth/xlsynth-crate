// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub fn size<T:type, N:u32, U:type>() -> u32 { bit_count<T>() + N + bit_count<U>() }
