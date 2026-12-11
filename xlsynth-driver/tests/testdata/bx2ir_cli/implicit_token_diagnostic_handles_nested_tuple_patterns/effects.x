// SPDX-License-Identifier: Apache-2.0
pub fn inner(x: ((u8,), u8)) -> u8 {
    let ((a,), b) = x;
    assert!(a == b, "x");
    a + b
}
