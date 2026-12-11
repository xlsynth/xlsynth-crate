// SPDX-License-Identifier: Apache-2.0
enum E : u2 {
    A = 0,
    B = 1,
    C = 2,
    D = 3,
}

fn main(sel: E, arr: u32[4]) -> u32 {
    arr[(sel as u32) + 1]
}
