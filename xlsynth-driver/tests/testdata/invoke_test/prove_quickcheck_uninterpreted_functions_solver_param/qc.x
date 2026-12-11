// SPDX-License-Identifier: Apache-2.0
fn g(x: u8) -> u8 { x + x }
fn h(x: u8) -> u8 { x - x }
#[quickcheck] fn qc_equiv(x: u8) -> bool { g(x) == h(x) }
