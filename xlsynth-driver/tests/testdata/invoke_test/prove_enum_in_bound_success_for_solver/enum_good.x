// SPDX-License-Identifier: Apache-2.0

        enum MyE : u2 { A = 0, B = 1 }

        fn target(e: MyE) -> u32 {
            match e {
                MyE::A => u32:0,
                MyE::B => u32:1,
            }
        }

        pub fn good_top(sel: u1) -> u32 {
            let choice = if sel == u1:0 { MyE::A } else { MyE::B };
            target(choice)
        }
