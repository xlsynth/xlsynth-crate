// SPDX-License-Identifier: Apache-2.0

const W = u32:80;
type Word = sN[W];
pub enum Mode: u2 { A = 0, B = 1 }
pub struct Config<N: u32> { x: uN[N], modes: Mode[2] }
type Operand = (u8, Config<8>);
pub fn inspect<N: u32, K: Word, C: Config<8>, M: Mode>(x: Operand) -> (uN[N], Word, u8, Mode) { (x.0 as uN[N], K, C.x, M) }
