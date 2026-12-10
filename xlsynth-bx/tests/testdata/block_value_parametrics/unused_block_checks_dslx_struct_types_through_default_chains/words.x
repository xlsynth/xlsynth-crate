// SPDX-License-Identifier: Apache-2.0

const BASE = u32:3;
fn width(v: u32) -> u32 { v + u32:5 }
pub struct Known<N: u32, V: u32 = {BASE}, W: u32 = {width(V)}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
pub struct Dependent<N: u32, V: u32 = {N}, W: u32 = {width(V)}, X: uN[W] = {uN[W]:0}> { data: uN[N] }
