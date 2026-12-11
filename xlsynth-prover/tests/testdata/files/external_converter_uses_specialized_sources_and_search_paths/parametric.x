// SPDX-License-Identifier: Apache-2.0

import arithmetic;
pub fn main<N: u32>(x: u32) -> u32 { arithmetic::bump(x) + N }
