// SPDX-License-Identifier: Apache-2.0
import std;
fn foo_cycle0() -> u32 { std::popcount(u32:123) }
fn foo_cycle1(x: u32) -> u32 { x }
