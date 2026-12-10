// SPDX-License-Identifier: Apache-2.0

pub struct A { value:u8 }
pub struct B { value:u8 }
pub fn wrap(x:u8)->A { A { value:x } }
pub fn unpack(x:A)->u8 { x.value }
pub fn other(x:B)->u8 { x.value }
