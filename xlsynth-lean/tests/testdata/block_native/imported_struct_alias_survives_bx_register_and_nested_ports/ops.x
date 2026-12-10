// SPDX-License-Identifier: Apache-2.0

pub struct Packet { zebra: u8, apple: u8 }
pub type Inner = Packet;
pub type Alias = Inner;
pub fn id(x: Alias) -> Alias { x }
