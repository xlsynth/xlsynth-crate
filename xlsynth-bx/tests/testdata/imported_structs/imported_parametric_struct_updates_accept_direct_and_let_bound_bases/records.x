// SPDX-License-Identifier: Apache-2.0

pub struct Record<N: u32> { value: uN[N], width: u32 }
fn base<N: u32>() -> Record<N> { Record<N> { value: uN[N]:0, width: N } }
pub fn direct<N: u32>(value: uN[N]) -> Record<N> { Record<N> { value, ..base<N>() } }
pub fn bound<N: u32>(value: uN[N]) -> Record<N> {
    let original = base<N>();
    Record<N> { value, ..original }
}
