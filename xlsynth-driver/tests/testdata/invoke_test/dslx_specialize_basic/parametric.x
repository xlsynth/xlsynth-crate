// SPDX-License-Identifier: Apache-2.0

fn id<N: u32>(x: bits[N]) -> bits[N] { x }

fn helper<M: u32>(x: bits[M]) -> bits[M] { id(x) }

fn call() -> bits[32] { helper(bits[32]:0x0) }
