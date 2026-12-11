// SPDX-License-Identifier: Apache-2.0

pub struct Packet { Packet: u8, recOn: u8, valid: bool }
pub fn read(p: Packet) -> u8 { p.recOn }
