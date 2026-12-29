// SPDX-License-Identifier: Apache-2.0

/// Bedrock's br_arb_fixed_internal makes lane i eligible when no lower
/// index is requesting. A lane's own request never affects its eligibility,
/// so a flow arbiter can use this mask to generate ready.
pub fn can_grant<N: u32>(request: bits[N]) -> bits[N] {
    const_assert!(N >= 1);
    // Reduce each prefix directly rather than chaining eligibility across lanes.
    for (i, eligible): (u32, bits[N]) in 0..N {
        let lower_lanes = (bits[N]:1 << i) - 1;
        bit_slice_update(eligible, i, !or_reduce(request & lower_lanes))
    }(bits[N]:0)
}

/// Matches br_arb_fixed: grant the lowest-index request, or none if idle.
pub fn arb_fixed<N: u32>(request: bits[N]) -> bits[N] { request & can_grant(request) }

/// Subtracting one flips all bits through the first request. With no
/// requests it wraps, so every lane is eligible but none wins.
fn matches_priority<N: u32>(request: bits[N]) -> bool {
    let eligible = request ^ (request - bits[N]:1);
    can_grant(request) == eligible && arb_fixed(request) == (request & eligible)
}

#[quickcheck(exhaustive)]
fn qc_single_requester(request: u1) -> bool { matches_priority(request) }

#[quickcheck(exhaustive)]
fn qc_two_requesters(request: u2) -> bool { matches_priority(request) }

#[quickcheck(exhaustive)]
fn qc_seven_requesters(request: u7) -> bool { matches_priority(request) }

#[quickcheck]
fn qc_wide_request(request: bits[65]) -> bool { matches_priority(request) }
