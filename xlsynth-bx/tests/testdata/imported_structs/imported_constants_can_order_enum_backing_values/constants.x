// SPDX-License-Identifier: Apache-2.0

import ops;
const ORDERED = ops::before(ops::Mode::A, ops::Mode::B);
const WIDE = if ORDERED { sN[96]:-0x1_0000_0000_0000_0001 } else { sN[96]:0 };
const_assert!(ORDERED);
pub fn wide(x:ops::Mode)->sN[96] { if ops::before(x, ops::Mode::B) { WIDE } else { sN[96]:0 } }
