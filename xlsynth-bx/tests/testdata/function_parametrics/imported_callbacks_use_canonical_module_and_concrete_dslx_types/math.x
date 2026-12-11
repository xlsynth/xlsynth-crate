// SPDX-License-Identifier: Apache-2.0

pub fn combine<N:u32>(x:uN[N], y:uN[N]) -> uN[N] { x-y }
fn private(x:u8, y:u8) -> u8 { x+y }
pub fn signed_result(x:u8, y:u8) -> s8 { (x+y) as s8 }
