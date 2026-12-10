// SPDX-License-Identifier: Apache-2.0

fn ordinary(x: u8) -> u8 { x }

#[test]
fn unit_test() {
    assert_eq(ordinary(u8:1), u8:1)
}

#[quickcheck]
fn qc_reflexive(x: u8) -> bool { ordinary(x) == x }
