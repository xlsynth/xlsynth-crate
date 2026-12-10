// SPDX-License-Identifier: Apache-2.0

        enum MyE : u2 { A = 0, B = 1 }

        fn target(e: MyE) -> u32 {
            match e {
                MyE::A => u32:0,
                MyE::B => u32:1,
            }
        }

        pub fn bad_top(raw: u2) -> u32 {
            let coerced = raw as MyE;
            target(coerced)
        }
