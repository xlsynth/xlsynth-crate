// SPDX-License-Identifier: Apache-2.0
#![feature(generics)]
const EXTRA = u32:2;
pub fn configure<T:type, N:u32, W:uN[N+EXTRA]>(item:T, items:T[N]) -> T[N] { items }
pub fn chosen<T:type, V:T>() -> T { V }
pub fn widths<T:type, N:u32, M:u32={N+u32:1}, U:type=T>(x:uN[M]) -> uN[M] { x }
struct Count { N:u32, a:u32 }
pub fn scoped<T:type, N:u32>(a:u8[13], labels:T[Count {N:1, a:1}.N],
    local:T[if true { let N=u32:1; N } else { u32:1 }], b:uN[array_size(a)]) -> uN[array_size(a)] { b }
