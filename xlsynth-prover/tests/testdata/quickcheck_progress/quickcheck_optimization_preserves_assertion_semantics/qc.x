// SPDX-License-Identifier: Apache-2.0

fn helper(x: u8) -> bool {
    if x == u8:0 { fail!("reject_zero", true) } else { true }
}
#[quickcheck] fn assertion_failure(x: u8) -> bool { helper(x) }
#[quickcheck] fn return_failure(x: u8) -> bool { x != u8:0 }
#[quickcheck] fn passing(x: u8) -> bool { x == x }
