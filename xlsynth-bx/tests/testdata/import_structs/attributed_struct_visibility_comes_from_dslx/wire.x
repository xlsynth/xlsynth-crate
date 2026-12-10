// SPDX-License-Identifier: Apache-2.0
#[sv_type("hidden\npub struct Decoy")]
struct Hidden { tag: u8 }
#[sv_type("pkg::visible_t")]
pub struct Visible { tag: u8 }
pub struct Frame { hidden: Hidden, visible: Visible }
