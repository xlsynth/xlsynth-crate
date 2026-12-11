// SPDX-License-Identifier: Apache-2.0

pub struct Word<S: bool, N: u32> { data: xN[S][N] }
pub fn make<S: bool, N: u32>(x: xN[S][N]) -> Word<S, N> { Word<S, N> { data: x } }
pub fn widen<S: bool, N: u32>(w: Word<S, N>) -> s16 { w.data as s16 }
