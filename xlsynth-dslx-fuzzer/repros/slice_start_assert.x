// SPDX-License-Identifier: Apache-2.0

pub fn main(x: u2, i: u1) -> u1 {
    x[{ assert!(i, "check"); i }+:u1]
}

#[test]
fn select_high_bit() { assert_eq(main(u2:2, u1:1), true); }
