// SPDX-License-Identifier: Apache-2.0

fn id<N: u32>(x: bits[N]) -> bits[N] { x }

fn call<N: u32>(x: bits[N]) -> bits[N] { id(x) }
