// SPDX-License-Identifier: Apache-2.0
import other;
struct Hidden { v: u8 }
pub type self = Hidden;
pub type value_t = Hidden;
pub fn make(x: u8) -> Hidden { Hidden { v: x } }
pub fn read(value: Hidden) -> u8 { value.v }
