// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub enum Mode : u2 { A=0, B=1 }
pub fn eq<T: type>(x: T, y: T) -> bool { x == y }
pub fn hidden(x: Mode) -> (bool, bool) {
    (
        eq((x, (u8:0, u8:1), u8:2), (Mode::A, (u8:0, u8:1), u8:2)),
        eq((x, (u8:0, u8:1, u8:2)), (Mode::B, (u8:0, u8:1, u8:2))),
    )
}
pub fn mapped(x: Mode) -> (bool, bool) {
    map([x], hidden)[u32:0]
}
pub fn lambda(x: Mode) -> (bool, bool) {
    map([x], |v: Mode| -> (bool,bool) {
        (
            eq((v, (u8:0, u8:1), u8:2), (Mode::A, (u8:0, u8:1), u8:2)),
            eq((v, (u8:0, u8:1, u8:2)), (Mode::B, (u8:0, u8:1, u8:2))),
        )
    })[u32:0]
}
struct Pair<N:u32> { v:uN[N] }
impl Pair<N> {
    fn compare(x:Mode)->(bool,bool) { hidden(x) }
}
type Two=Pair<u32:2>;
pub fn via<N:u32>(v:uN[N], x:Mode)->(bool,bool) {
    let _ = '\x00';
    Two::compare(x)
}
pub fn mapped_via<N:u32>(v:uN[N], x:Mode)->(bool,bool) {
    map([x], Two::compare)[u32:0]
}
fn ordinary(x:Mode)->bool { x == Mode::A }
pub fn mapped_ok<N:u32>(v:uN[N], x:Mode)->bool {
    map([x], ordinary)[u32:0]
}
pub fn low_byte<T:type>(x:T)->bool {
    let b = '\x00';
    b == u8:0
}
pub fn high_byte<T:type>(x:T)->bool {
    let b = '\xff';
    b == u8:255
}
