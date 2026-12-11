// SPDX-License-Identifier: Apache-2.0

fn helper(x: u8) -> u8 { x }
#[quickcheck] fn property(x: u8) -> bool { helper(x) == x }
