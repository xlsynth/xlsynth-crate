// SPDX-License-Identifier: Apache-2.0

pub fn identity(x: u8) -> u8 { x }
pub const ALIAS = identity;
pub struct Payload { x: u8 }
pub fn sink(_x: u8) { () }
pub fn checked(x: u8) -> u8 { if x == u8:0 { fail!("zero", x) } else { x } }
