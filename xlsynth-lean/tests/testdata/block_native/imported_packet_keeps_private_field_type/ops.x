// SPDX-License-Identifier: Apache-2.0

struct Internal { value: u8 }
pub struct Packet { inner: Internal }
pub fn pick(x: Packet) -> u8 { x.inner.value }
