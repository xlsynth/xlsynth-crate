// SPDX-License-Identifier: Apache-2.0

pub enum Event { Idle, Data(u8), }
pub type Message = Event;
pub fn map(x: u8) -> u8 { x + u8:1 }
