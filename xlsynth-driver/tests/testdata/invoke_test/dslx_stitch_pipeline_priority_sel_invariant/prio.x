// SPDX-License-Identifier: Apache-2.0
fn f_cycle0(x0: u3, x4: u6) -> u6 {
    {
        let x6: u6 = match x0 {
            u3:0x3 | u3:0x4 => x4,
            u3:0x2 => u6:0x2a,
            _ => u6:0x8,
        };
        x6
    }
}

fn f_cycle1(x: u6) -> u6 {
    x
}
