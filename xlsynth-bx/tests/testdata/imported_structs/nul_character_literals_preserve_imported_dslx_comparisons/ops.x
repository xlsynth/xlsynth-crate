// SPDX-License-Identifier: Apache-2.0

pub enum Mode:u2 { A=0, B=3 }
fn copy<N:u32>(x:uN[N])->uN[N] { x }
pub fn safe(x:Mode)->bool { let _ = '\x00'; (x as u2) < u2:1 }
pub fn shift(x:Mode)->u2 { let _ = '\x00'; (x as u2) >> u1:1 }
pub fn sibling(x:Mode)->bool { copy<u32:2>(x as u2) >= u2:1 }
