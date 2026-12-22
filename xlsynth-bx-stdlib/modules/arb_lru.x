// SPDX-License-Identifier: Apache-2.0

/// One bit per unordered pair of requesters. For i < j, bit pair_count(j) + i
/// is set when i has higher priority than j. All ones orders lanes by index.
pub fn pair_count(n: u32) -> u32 { n * (n - 1) / 2 }

/// Mask of peers ahead of lane i. The opposite comparison uses the same bit.
pub fn higher_priority<N: u32>(priority: bits[pair_count(N)], i: u32) -> bits[N] {
    for (j, mask): (u32, bits[N]) in 0..N {
        let ahead = if j < i {
            (priority >> (pair_count(i) + j)) as bool
        } else if j > i {
            !((priority >> (pair_count(j) + i)) as bool)
        } else {
            false
        };
        bit_slice_update(mask, j, ahead)
    }(bits[N]:0)
}

/// A lane can win when no higher-priority peer requests service.
pub fn can_grant<N: u32>(priority: bits[pair_count(N)], request: bits[N]) -> bits[N] {
    for (i, mask): (u32, bits[N]) in 0..N {
        bit_slice_update(mask, i, (request & higher_priority<N>(priority, i)) == 0)
    }(bits[N]:0)
}

/// Move the one-hot winner behind all peers, preserving their relative order.
pub fn demote<N: u32>(priority: bits[pair_count(N)], grant: bits[N]) -> bits[pair_count(N)] {
    for (j, state): (u32, bits[pair_count(N)]) in 1..N {
        for (i, state): (u32, bits[pair_count(N)]) in 0..N {
            let bit = pair_count(j) + i;
            if i < j && (grant[i+:u1] || grant[j+:u1]) {
                bit_slice_update(state, bit, grant[j+:u1])
            } else {
                state
            }
        }(state)
    }(priority)
}

/// Returns (can_grant, grant, priority_after). Flow control needs the full
/// can_grant mask because a lane may see ready before it asserts request.
pub fn transfer_with_can_grant<N: u32>
    (priority: bits[pair_count(N)], enable_priority_update: bool, request: bits[N])
    -> (bits[N], bits[N], bits[pair_count(N)]) {
    const_assert!(N >= 1);
    let eligible = can_grant<N>(priority, request);
    let grant = request & eligible;
    let next =
        if enable_priority_update && request != 0 { demote<N>(priority, grant) } else { priority };
    (eligible, grant, next)
}

/// Returns (grant, priority_after) for Bedrock's LRU arbiter. From a total
/// order, every nonempty request has exactly one winner. Idle cycles and
/// disabled updates preserve priority. The grant is independent of enable.
pub fn transfer<N: u32>
    (priority: bits[pair_count(N)], enable_priority_update: bool, request: bits[N])
    -> (bits[N], bits[pair_count(N)]) {
    let (_, grant, next) = transfer_with_can_grant<N>(priority, enable_priority_update, request);
    (grant, next)
}
