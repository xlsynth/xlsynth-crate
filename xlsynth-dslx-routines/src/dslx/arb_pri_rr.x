// SPDX-License-Identifier: Apache-2.0

import bit_scans;

/// Bits needed for a priority in 0..p, with p >= 2.
pub fn priority_width(p: u32) -> u32 { 32 - clz(p - 1) }

/// Returns (grant, last_grant_after). Among requesting lanes, the largest
/// priority wins. Ties start just after the last enabled winner and wrap at N.
/// Only requesting lanes must supply priorities below P. Idle cycles and
/// disabled updates preserve the shared cursor. The grant is always live.
pub fn transfer<N: u32, P: u32>
    (last_grant: bits[N], enable_priority_update: bool, request: bits[N],
     request_priority: bits[priority_width(P)][N]) -> (bits[N], bits[N]) {
    const_assert!(N >= 2 && P >= 2);
    let wrapped = bit_scans::prefix_or_msb(last_grant);

    // Bedrock visits levels from highest to lowest priority. A wrapped
    // lane enters one level later. Its lower index puts it ahead of any
    // unwrapped lane with the next lower priority sharing that level.
    let levels = for (level, levels): (u32, bits[N * P]) in 0..P {
        let threshold = (P - 1 - level) as bits[priority_width(P)];
        let eligible = for (i, mask): (u32, bits[N]) in 0..N {
            let pri = request_priority[i];

            // The exact match at level zero keeps unused encodings out of
            // that level. They first appear at level one, as in Bedrock.
            let enters = (pri == threshold && !wrapped[i+:u1]) || (level != 0 && pri > threshold);
            bit_slice_update(mask, i, enters)
        }(bits[N]:0);
        bit_slice_update(levels, level * N, request & eligible)
    }(bits[N * P]:0);

    // The final level admits all requests, including wrapped priority zero.
    let winner = one_hot(request ++ levels, true);
    let grant = for (level, grant): (u32, bits[N]) in 0..P + 1 {
        grant | winner[(level * N)+:bits[N]]
    }(bits[N]:0);
    let next = if enable_priority_update && request != 0 { grant } else { last_grant };
    (grant, next)
}
