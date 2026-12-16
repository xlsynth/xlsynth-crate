// SPDX-License-Identifier: Apache-2.0

import counter;

/// Bit width of an unsigned weight or balance with the given inclusive maximum.
pub fn weight_width(maximum: u32) -> u32 { 32 - clz(maximum) }

/// Lanes with a positive balance have priority over lanes with no balance.
pub fn funded<N: u32, A: u32>(balances: bits[A][N]) -> bits[N] {
    for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, balances[i] != 0)
    }(bits[N]:0)
}

/// Bedrock's weighted arbiters refill every lane when no requesting lane
/// has credit. Spend one unit on the winner and saturate the net change.
pub fn transfer<N: u32, MAX_WEIGHT: u32, MAX_ACCUMULATED_WEIGHT: u32>
    (balances: bits[weight_width(MAX_ACCUMULATED_WEIGHT)][N], enable: bool, request: bits[N],
     grant: bits[N], weights: bits[weight_width(MAX_WEIGHT)][N])
    -> bits[weight_width(MAX_ACCUMULATED_WEIGHT)][N] {
    const A = weight_width(MAX_ACCUMULATED_WEIGHT);
    const W = weight_width(MAX_WEIGHT);
    let refill = enable && request != 0 && (request & funded(balances)) == 0;
    for (i, next): (u32, bits[A][N]) in 0..N {
        let (_, value) = counter::transfer<A, W, false, true, true>(
            MAX_ACCUMULATED_WEIGHT as bits[A], MAX_WEIGHT as bits[W], balances[i], false, 0,
            refill, weights[i], enable && grant[i+:u1], 1);
        update(next, i, value)
    }(balances)
}
