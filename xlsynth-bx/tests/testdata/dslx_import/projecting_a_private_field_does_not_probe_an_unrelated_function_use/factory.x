// SPDX-License-Identifier: Apache-2.0
#![feature(type_inference_v1)]
#![feature(use_syntax)]
use helper::read;
struct Hidden { tag: u8 }
pub struct Frame { hidden: Hidden }
pub fn make() -> Frame { zero!<Frame>() }
