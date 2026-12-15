// SPDX-License-Identifier: Apache-2.0

import arb_lru;

/// Include N so a loss beyond the service bound can't wrap to zero.
pub fn width(n: u32) -> u32 { 32 - clz(n) }

/// A lane's rank counts lower-priority lanes. Lane zero starts highest.
pub fn initial<N: u32>() -> bits[width(N)][N] {
    for (i, rank): (u32, bits[width(N)][N]) in 0..N {
        update(rank, i, (N - 1 - i) as bits[width(N)])
    }(zero!<bits[width(N)][N]>())
}

/// N distinct ranks covering 0..N describe a strict total order.
pub fn valid<N: u32>(rank: bits[width(N)][N]) -> bool {
    let seen = for (i, mask): (u32, bits[N]) in 0..N {
        mask | (bits[N]:1 << rank[i])
    }(bits[N]:0);
    and_reduce(seen)
}

/// Project the model order onto the implementation's pair bits.
pub fn pairs<N: u32>(rank: bits[width(N)][N]) -> bits[arb_lru::pair_count(N)] {
    for (j, mask): (u32, bits[arb_lru::pair_count(N)]) in 1..N {
        for (i, mask): (u32, bits[arb_lru::pair_count(N)]) in 0..N {
            if i < j {
                bit_slice_update(mask, arb_lru::pair_count(j) + i, rank[i] > rank[j])
            } else {
                mask
            }
        }(mask)
    }(bits[arb_lru::pair_count(N)]:0)
}

/// Each lane at or above the highest requesting rank would win if it
/// requested. When idle, all lanes qualify, including the one at rank zero.
pub fn eligible<N: u32>(rank: bits[width(N)][N], request: bits[N]) -> bits[N] {
    let highest = for (i, best): (u32, bits[width(N)]) in 0..N {
        if request[i+:u1] && rank[i] > best { rank[i] } else { best }
    }(0);
    for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, rank[i] >= highest)
    }(0)
}

/// Select the highest requesting rank. On an enabled grant, assign the
/// winner rank zero and advance every lane previously below it by one.
pub fn step<N: u32>
    (rank: bits[width(N)][N], enable: bool, request: bits[N]) -> (bits[N], bits[width(N)][N]) {
    let (grant, highest) = for (i, best): (u32, (bits[N], bits[width(N)])) in 0..N {
        if request[i+:u1] && rank[i] >= best.1 { (bits[N]:1 << i, rank[i]) } else { best }
    }((bits[N]:0, bits[width(N)]:0));
    let next = for (i, result): (u32, bits[width(N)][N]) in 0..N {
        let promoted = rank[i] + ((rank[i] < highest) as bits[width(N)]);
        update(result, i, if grant[i+:u1] { 0 } else { promoted })
    }(rank);
    (grant, if enable { next } else { rank })
}
