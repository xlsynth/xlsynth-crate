// SPDX-License-Identifier: Apache-2.0
pub struct Format<N: u32> { value: uN[N] }
pub type Byte = Format<8>;
pub struct Small<N: u8> { value: u8 }
pub type NarrowBinding = Small<u8:2>;
struct Hidden<N: u32> { value: u8 }
pub type HiddenBinding = Hidden<2>;
