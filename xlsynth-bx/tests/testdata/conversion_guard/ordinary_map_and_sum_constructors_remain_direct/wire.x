// SPDX-License-Identifier: Apache-2.0

import events as foreign;
pub struct Tag<N: u32> { x: u8 }
pub type Two = Tag<2>;
enum Event { Idle, Data(u8), }
type Imported = foreign::Message;
fn map(x: u8) -> u8 { x + u8:2 }
pub fn direct(x: Two) -> (u8, u8, u8) {
    type Local = Imported;
    let first = Event::Data(map(x.x));
    let second = Local::Data(foreign::map(x.x));
    let third = foreign::Event::Data(x.x);
    (match first { Event::Data(v) => v, _ => u8:0 },
     match second { Local::Data(v) => v, _ => u8:0 },
     match third { foreign::Event::Data(v) => v, _ => u8:0 })
}
