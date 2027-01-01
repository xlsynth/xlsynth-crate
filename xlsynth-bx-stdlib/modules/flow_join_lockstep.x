// SPDX-License-Identifier: Apache-2.0

pub struct Output<N: u32> { push_ready: bits[N], pop_valid: bool }

/// Matches Bedrock RTL's br_flow_join_lockstep. All producers must agree
/// on valid every cycle. Only lane zero drives the consumer's valid bit.
pub fn flow_join_lockstep<N: u32>(push_valid: bits[N], pop_ready: bool) -> Output<N> {
    const_assert!(N >= 1);
    Output<N> { push_ready: signex(pop_ready, bits[N]:0), pop_valid: push_valid[0:1] }
}

// Leave valid unconstrained to distinguish lane zero from a reduction.
fn matches_lanes<N: u32>(valid: bits[N], ready: bool) -> bool {
    let result = flow_join_lockstep(valid, ready);
    for (i, ok): (u32, bool) in 0..N {
        ok && result.push_ready[i+:u1] == ready
    }(result.pop_valid == ((valid & 1) != 0))
}

#[quickcheck(exhaustive)]
fn qc_join_one(valid: u1, ready: bool) -> bool { matches_lanes(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_join_two(valid: u2, ready: bool) -> bool { matches_lanes(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_join_five(valid: u5, ready: bool) -> bool { matches_lanes(valid, ready) }

#[quickcheck]
fn qc_join_wide(valid: bits[65], ready: bool) -> bool { matches_lanes(valid, ready) }
