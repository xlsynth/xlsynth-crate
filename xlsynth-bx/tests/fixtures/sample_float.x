// SPDX-License-Identifier: Apache-2.0

pub struct APFloat<E: u32, F: u32> {
    sign: u1,
    bexp: uN[E],
    fraction: uN[F],
}
