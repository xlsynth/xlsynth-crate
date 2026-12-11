// SPDX-License-Identifier: Apache-2.0

struct Row { value: u8 }
pub fn lanes(xs: u8[3]) -> u8 {
    let row = for (lane, carry): (u32, Row) in u32:1..u32:3 {
        Row { value: carry.value + xs[lane] }
    }(Row { value: u8:0 });
    row.value
}
