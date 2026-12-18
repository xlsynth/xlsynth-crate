// SPDX-License-Identifier: Apache-2.0

fn mark(x: bool) -> bool { trace_fmt!("visit_a"); x }

pub fn main(x: bool) -> bool[3] { [mark(x), ...] }

#[test]
fn repeat() { assert_eq(main(true), [true, true, true]); }
