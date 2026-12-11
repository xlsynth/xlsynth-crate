// SPDX-License-Identifier: Apache-2.0

enum Event { Idle, Data(u8), }
pub struct Tag<N: u32> { value: u8 }
pub fn tag<N: u32>(x: Tag<N>) -> u32 { N + (x.value as u32) }
