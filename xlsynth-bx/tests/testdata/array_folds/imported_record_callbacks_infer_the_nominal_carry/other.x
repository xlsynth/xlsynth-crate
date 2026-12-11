// SPDX-License-Identifier: Apache-2.0

pub struct R<N: u32> { word: uN[N] }
pub fn make<N: u32>(x: uN[N]) -> R<N> { R { word: x } }
pub fn step<N: u32>(a: R<N>, x: uN[N]) -> R<N> { make(a.word + x) }
