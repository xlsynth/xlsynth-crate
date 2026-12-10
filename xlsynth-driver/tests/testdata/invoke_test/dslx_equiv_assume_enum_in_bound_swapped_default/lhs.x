// SPDX-License-Identifier: Apache-2.0

        enum E : u3 { A = 0, B = 1 }
        fn f(e: E) -> u32 {
          match e {
            E::A => u32:0,
            _    => u32:1,
          }
        }
