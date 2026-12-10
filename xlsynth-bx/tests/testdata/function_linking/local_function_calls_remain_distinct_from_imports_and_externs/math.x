// SPDX-License-Identifier: Apache-2.0

fn offset(x: u8) -> u8 { x + u8:2 }
pub fn transform(x: u8) -> u8 { offset(x) * u8:3 }
