// SPDX-License-Identifier: Apache-2.0

fn helper(x: u8) -> bool {
    if x == u8:0 { fail!("reject_zero", false) } else { true }
}
#[quickcheck] fn property(x: u8) -> bool { helper(x) }
