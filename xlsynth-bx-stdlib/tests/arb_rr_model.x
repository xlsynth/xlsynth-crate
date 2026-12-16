// SPDX-License-Identifier: Apache-2.0

/// Walk a one-hot pointer around the ring, starting just after last_grant.
pub fn winner<N: u32>(last_grant: bits[N], candidates: bits[N]) -> bits[N] {
    let (_, grant) = for (_, state): (u32, (bits[N], bits[N])) in 0..N {
        let (pointer, found) = state;
        let next = (pointer << 1) | (pointer >> (N - 1));
        (next, if found == 0 { next & candidates } else { found })
    }((last_grant, bits[N]:0));
    grant
}

/// Ask which lanes would win if they asserted valid, including idle lanes.
pub fn eligible<N: u32>(last_grant: bits[N], valid: bits[N]) -> bits[N] {
    for (i, mask): (u32, bits[N]) in 0..N {
        let lane = bits[N]:1 << i;
        bit_slice_update(mask, i, winner(last_grant, valid | lane) == lane)
    }(bits[N]:0)
}

/// Count lanes preceding this lane in the circular search order.
pub fn ahead<N: u32>(last_grant: bits[N], lane: u32) -> u32 {
    let previous = ctz(last_grant) as u32;
    let end = if lane > previous { lane } else { lane + N };
    end - previous - 1
}
