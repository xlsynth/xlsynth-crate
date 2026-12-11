// SPDX-License-Identifier: Apache-2.0
fn foo_cycle0(x: u32) -> u32 { x }
fn foo_cycle1<N: u32>(x: u32) -> u32 { x }
