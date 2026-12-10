// SPDX-License-Identifier: Apache-2.0

fn foo_cycle0(x: u8) -> u8 { gate!(x != u8:0, x + u8:1) }
fn foo_cycle1(x: u8) -> u8 { gate!(x != u8:0, x + u8:2) }
