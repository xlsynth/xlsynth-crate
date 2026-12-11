// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub struct Tag<N: u32> { value: u8 }
pub type Item = Tag<2>;
fn echo<T: type>(v: T) -> T { v }
impl Tag<N> {
    fn through(self: Self) -> u8 { echo(self).value }
    fn add(self: Self, x: u8) -> u8 { self.value + x }
    fn callback(x: u8) -> u8 { x }
}
pub fn opaque<N: u32>(x: Tag<N>) -> u8 { x.through() }
pub fn mapped<N: u32>(x: Tag<N>) -> u8 { map([x.value], (Tag<N>::callback))[u32:0] }
pub fn grouped<N: u32>(x: Tag<N>) -> u8 { (Tag<N>::callback)(x.value) }
pub fn nominal(x: Item) -> u8 { echo(x).value }
pub fn tuple_arg(x: Item) -> u8 { echo((x.value, x.value)).0 }
fn value<N: u32>(x: Tag<N>) -> u8 { x.value }
fn value__2(x: u8) -> u8 { !x }
pub fn typed_sibling(x: Item) -> u8 { echo(value__2(x.value)) }
pub fn collision(x: Item) -> u8 { value(x) + value__2(x.value) }
struct A { x: u8 }
impl A { fn same(self) -> u8 { self.x } }
fn A__same(v: u8) -> u8 { !v }
pub fn ordinary_collision(v: Item) -> u8 { A { x: v.value }.same() + A__same(v.value) }
