// SPDX-License-Identifier: Apache-2.0
import std;
import wire;
pub fn scalar_and_array(x: wire::Item, y: u8[2][2]) -> u8 {
    std::enumerate(y[u32:0])[u32:0].1 + x.add(std::enumerate(y)[u32:0].1[u32:0])
}
