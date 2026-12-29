// SPDX-License-Identifier: Apache-2.0

/// Reset priority puts requester zero first by recording requester N-1 as the last winner.
pub fn arb_rr_init<N: u32>() -> bits[N] {
    const_assert!(N >= 1);
    bits[N]:1 << (N - 1)
}

/// Search in circular order just after the one-hot last_grant. A lane is
/// eligible when no earlier lane requests service, regardless of its own request.
pub fn can_grant<N: u32>(last_grant: bits[N], request: bits[N]) -> bits[N] {
    const_assert!(N >= 1);
    // Only requesters above the last winner participate before the search wraps.
    let first_pass = for (i, pending): (u32, bits[N]) in 0..N {
        bit_slice_update(pending, i, request[i+:u1] && (last_grant >> i) == 0)
    }(bits[N]:0);
    for (i, eligible): (u32, bits[N]) in 0..N {
        // Before wraparound, only lower first-pass requests take precedence.
        // After wrapping, also defer to every first-pass request above this lane.
        // Bedrock always considers lane zero on this wrapped pass.
        let wrapped = i == 0 || (last_grant >> i) != 0;
        let lower_mask = (bits[N]:1 << i) - 1;
        let lower = (if wrapped { request } else { first_pass }) & lower_mask;
        let upper = first_pass >> (i + 1);
        bit_slice_update(eligible, i, lower == 0 && (!wrapped || upper == 0))
    }(bits[N]:0)
}

/// Returns (can_grant, grant, last_grant_after). Flow control needs the
/// whole eligibility mask, including idle lanes ahead of the winner.
pub fn transfer_with_can_grant<N: u32>
    (last_grant: bits[N], enable_priority_update: bool, request: bits[N])
    -> (bits[N], bits[N], bits[N]) {
    let eligible = can_grant(last_grant, request);
    let grant = request & eligible;
    let next = if N == 1 {
        arb_rr_init<N>()
    } else if enable_priority_update && request != 0 {
        grant
    } else {
        last_grant
    };
    (eligible, grant, next)
}

/// Returns (grant, last_grant_after). Only an enabled grant advances
/// priority. The BX register restores arb_rr_init on a reset edge.
pub fn transfer<N: u32>
    (last_grant: bits[N], enable_priority_update: bool, request: bits[N]) -> (bits[N], bits[N]) {
    let (_, grant, next) = transfer_with_can_grant(last_grant, enable_priority_update, request);
    (grant, next)
}

/// Walk the circular order from an independent index and take the first request.
fn matches_circular_order<N: u32>(previous: u32, enable: bool, request: bits[N]) -> bool {
    let last = bits[N]:1 << previous;
    let (grant, next) = transfer(last, enable, request);
    let expected = for (offset, winner): (u32, bits[N]) in 0..N {
        let lane = (previous + 1 + offset) % N;
        if winner == 0 && request[lane+:u1] { bits[N]:1 << lane } else { winner }
    }(bits[N]:0);
    let expected_next = if enable && expected != 0 { expected } else { last };
    grant == expected && next == expected_next
}

#[quickcheck(exhaustive)]
fn qc_single_requester(enable: bool, request: u1) -> bool {
    matches_circular_order(0, enable, request)
}

#[quickcheck(exhaustive)]
fn qc_three_requesters(previous: u2, enable: bool, request: u3) -> bool {
    matches_circular_order((previous as u32) % 3, enable, request)
}

#[quickcheck(exhaustive)]
fn qc_eight_requesters(previous: u3, enable: bool, request: u8) -> bool {
    matches_circular_order(previous as u32, enable, request)
}
