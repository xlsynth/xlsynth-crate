// SPDX-License-Identifier: Apache-2.0

import flow_join_select_multihot;

pub struct Output<N: u32> { push_ready: bits[N], pop_valid: bool }

/// Matches Bedrock RTL's br_flow_join. All inputs participate in every
/// transfer. With a fixed selection, a stalled offer cannot be withdrawn
/// as long as each producer holds valid until its transfer.
pub fn flow_join<N: u32>(push_valid: bits[N], pop_ready: bool) -> Output<N> {
    const_assert!(N >= 1);
    let joined = flow_join_select_multihot::flow_join_select_multihot<N, false>(
        !bits[N]:0, push_valid, pop_ready);
    Output<N> { push_ready: joined.push_ready, pop_valid: joined.pop_valid_unstable }
}

/// A lane is ready when the consumer is ready and all other inputs
/// are valid. Its own valid bit must not affect its ready bit.
fn matches_lanes<N: u32>(valid: bits[N], ready: bool) -> bool {
    let result = flow_join(valid, ready);
    for (i, ok): (u32, bool) in 0..N {
        let others_valid = and_reduce(valid | (bits[N]:1 << i));
        ok && result.push_ready[i+:u1] == (ready && others_valid)
    }(result.pop_valid == and_reduce(valid))
}

#[quickcheck(exhaustive)]
fn qc_join_one(valid: u1, ready: bool) -> bool { matches_lanes(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_join_two(valid: u2, ready: bool) -> bool { matches_lanes(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_join_five(valid: u5, ready: bool) -> bool { matches_lanes(valid, ready) }

#[quickcheck]
fn qc_join_wide(valid: u32, ready: bool) -> bool { matches_lanes(valid, ready) }
