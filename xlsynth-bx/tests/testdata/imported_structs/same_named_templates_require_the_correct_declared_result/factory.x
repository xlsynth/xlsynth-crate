// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
import right;
pub fn make<T: type = right::Tag<2>>(_x: u8) -> T { zero!<T>() }
pub fn declared(x: u8) -> right::Tag<2> { right::Tag<2> { value: x } }
