// SPDX-License-Identifier: Apache-2.0

pub enum Mode:u3 { A=0 }
pub struct Config<N:u32> { x:uN[N] }
type Operand = (u8, Config<8>[0], Mode[0]);
pub fn f<N:u32>(_:Operand)->u32 { N }
