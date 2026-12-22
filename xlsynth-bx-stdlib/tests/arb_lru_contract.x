// SPDX-License-Identifier: Apache-2.0

import arb_lru;
import arb_lru_model as model;

/// Every permutation describes a total order. Check the winner and the
/// resulting order, including the rank increase that bounds enabled losses.
fn preserves_order<N: u32>(rank: bits[model::width(N)][N], enable: bool, request: bits[N]) -> bool {
    let before = if model::valid(rank) { rank } else { model::initial<N>() };
    let (grant, after) = model::step(before, enable, request);
    let actual = arb_lru::transfer<N>(model::pairs(before), enable, request);
    let fair = for (i, ok): (u32, bool) in 0..N {
        // Rank counts lower-priority peers. Only an enabled win can lower it.
        let progress = if enable && grant[i+:u1] {
            after[i] == 0
        } else if enable && request[i+:u1] {
            after[i] > before[i]
        } else {
            after[i] >= before[i]
        };
        ok && progress
    }(true);
    model::valid(after) && actual == (grant, model::pairs(after)) && fair
}

#[quickcheck(exhaustive)]
fn qc_single(enable: bool, request: u1) -> bool {
    preserves_order<1>(model::initial<1>(), enable, request)
}

#[quickcheck(exhaustive)]
fn qc_two(rank: u2[2], enable: bool, request: u2) -> bool {
    preserves_order<2>(rank, enable, request)
}

#[quickcheck]
fn qc_five(rank: u3[5], enable: bool, request: u5) -> bool {
    preserves_order<5>(rank, enable, request)
}

#[quickcheck]
fn qc_six(rank: u3[6], enable: bool, request: u6) -> bool {
    preserves_order<6>(rank, enable, request)
}
