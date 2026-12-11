// SPDX-License-Identifier: Apache-2.0

pub struct Tagged<W: u32, M: bool = {W == u32:8}> { value: uN[W] }
pub type Marked = Tagged<8>;
pub type Plain = Tagged<8, false>;
pub fn marked<W: u32, M: bool>(_v: Tagged<W, M>) -> bool { M }
pub fn pair(a: Marked, b: Plain) -> (Plain, Marked[1]) { (b, [a]) }
