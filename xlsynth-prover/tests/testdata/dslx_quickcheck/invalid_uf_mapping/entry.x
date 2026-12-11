// SPDX-License-Identifier: Apache-2.0

fn helper(x: u1) -> u1 { x }
#[quickcheck] fn p(x: u1) -> bool { helper(x) == x }
