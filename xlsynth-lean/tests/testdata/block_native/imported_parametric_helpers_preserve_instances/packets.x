// SPDX-License-Identifier: Apache-2.0

#![feature(generics)]
pub struct Packet<N: u32> { value: bits[N], enabled: bool }
pub struct Fallback<N: u32> { value: bits[N], enabled: bool }
pub fn choose<N: u32>(packet: Packet<N>, fallback: bits[N]) -> Packet<N> {
    Packet<N> { value: if packet.enabled { packet.value } else { fallback }, ..packet }
}
pub fn bias<K: u32>(x: u6) -> u6 { x + (K as u6) }
pub fn passthrough<T: type>(x: T) -> T { x }
