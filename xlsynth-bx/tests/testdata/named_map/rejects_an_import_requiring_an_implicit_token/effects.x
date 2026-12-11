// SPDX-License-Identifier: Apache-2.0

pub fn checked(x:u8)->u8 { assert!(x != u8:0, "zero"); x }
