// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub enum Flag : u1 { On = 1 }
enum Mode: u8 { A = 1 }
fn through<T: type>(x: T, arr: u8[2]) -> u8[2] {
    map(arr, |i| i + (x as u8))
}
pub fn inc(x: u8) -> u8 { through<Mode>(Mode::A, [x, x])[u32:0] }
