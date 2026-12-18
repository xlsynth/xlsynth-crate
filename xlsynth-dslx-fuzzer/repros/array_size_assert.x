// SPDX-License-Identifier: Apache-2.0

fn check(x: bool) -> bool { assert!(x, "check"); x }

pub fn main(x: bool) -> u32 {
    array_size([check(x)])
}

#[test]
fn size() { assert_eq(main(false), u32:1); }
