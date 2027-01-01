// SPDX-License-Identifier: Apache-2.0

pub struct Output<N: u32> { push_ready: bool, pop_valid: bits[N] }

/// Matches Bedrock RTL's br_flow_fork_lockstep. All consumers must agree
/// on ready every cycle. Only lane zero reports backpressure to the producer.
pub fn flow_fork_lockstep<N: u32>(push_valid: bool, pop_ready: bits[N]) -> Output<N> {
    const_assert!(N >= 1);
    Output<N> { push_ready: pop_ready[0:1], pop_valid: signex(push_valid, bits[N]:0) }
}

// Leave ready unconstrained to distinguish lane zero from a reduction.
fn matches_lanes<N: u32>(valid: bool, ready: bits[N]) -> bool {
    let result = flow_fork_lockstep(valid, ready);
    for (i, ok): (u32, bool) in 0..N {
        ok && result.pop_valid[i+:u1] == valid
    }(result.push_ready == ((ready & 1) != 0))
}

#[quickcheck(exhaustive)]
fn qc_fork_one(valid: bool, ready: u1) -> bool { matches_lanes(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_fork_two(valid: bool, ready: u2) -> bool { matches_lanes(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_fork_five(valid: bool, ready: u5) -> bool { matches_lanes(valid, ready) }

#[quickcheck]
fn qc_fork_wide(valid: bool, ready: bits[65]) -> bool { matches_lanes(valid, ready) }
