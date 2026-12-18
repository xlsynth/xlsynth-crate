// SPDX-License-Identifier: Apache-2.0

fn pick<N: u32>(x: u2) -> u1 { x[N+:u1] }

pub fn main(x: u2) -> (u1, u1, u1, u1) {
    let n = u32:0;
    let i = ({ let n = u32:1; n }) ^ n;
    (x[i+:u1], x[(i..=i)[0]+:u1], x[i as s32:(i as s32) + s32:1], pick<{i}>(x))
}

#[test]
fn select_high_bit() { assert_eq(main(u2:2), (true, true, true, true)); }
