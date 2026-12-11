// SPDX-License-Identifier: Apache-2.0

struct Hidden { flag: bool }
struct Inner { item: Hidden }
pub type Visible = Inner;
pub struct Packet { inner: Visible, count: s8 }
