// SPDX-License-Identifier: Apache-2.0

enum Event { Idle, Data(u8), }
pub struct Header' { tag': u8, tag!: u8 }
pub fn read(h: Header') -> u8 { h.tag' - h.tag! }
