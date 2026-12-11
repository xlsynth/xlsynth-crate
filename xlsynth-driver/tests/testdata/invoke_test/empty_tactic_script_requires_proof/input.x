// SPDX-License-Identifier: Apache-2.0

fn main(x: u8) -> u8 { x }
#[quickcheck] fn qc_identity(x: u8) -> bool { main(x) == x }
