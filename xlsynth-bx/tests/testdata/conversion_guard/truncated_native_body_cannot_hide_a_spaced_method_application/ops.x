// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
pub enum Mode:u2 { A=0 }
struct Pair<N:u32> { x:uN[N] }
impl Pair<N> { fn choose<K:u32>(x:Mode)->bool { x==Mode::A } }
pub fn via<N:u32>(v:uN[N],x:Mode)->bool {
    let _ = '\x00';
    type P=Pair<N>;
    P::choose <u32:1> (x)
}
