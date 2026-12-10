// SPDX-License-Identifier: Apache-2.0

pub fn id<N:u32>(x:uN[N])->uN[N] { x }
pub fn last<U:u32, N:u32>(x:uN[U], a:uN[N], b:uN[N])->uN[N] { b }
pub fn same<N:u32>(a:uN[N], b:uN[N])->uN[N] { b }
pub fn word(a:u16)->u16 { a }
