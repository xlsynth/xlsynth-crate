// SPDX-License-Identifier: Apache-2.0

type Enabled = bool;
type Width = u32;
pub struct Tag<Z: Width, B: Enabled = {Z == u32:4}> { x: u8 }
pub type DefaultTag = Tag<4>;
pub struct Frame { tags: DefaultTag[1] }
pub fn frame() -> Frame { zero!<Frame>() }
const W = u32:8;
pub struct SizedTag<W: Width, V: uN[W]> { x: u8 }
pub type WideTag = SizedTag<32, u32:13>;
pub fn flag() -> SizedTag<1, true> { zero!<SizedTag<1, true>>() }
pub struct Unsupported<T: s1> { x: u8 }
