// SPDX-License-Identifier: Apache-2.0

/// Reset priority puts requester zero first by recording requester N-1 as the last winner.
pub fn arb_rr_init<N: u32>() -> bits[N] {
    const_assert!(N >= 1);
    bits[N]:1 << (N - 1)
}

/// Given the one-hot last grant and current inputs, returns (grant, next last grant).
///
/// Search from the lane after the last winner in increasing order, wrapping at N.
/// The grant depends only on the before-state and request. Reset restores initial
/// priority. Otherwise an enabled arbitration with a request records the winner,
/// and an idle or disabled arbitration preserves priority. With one requester
/// the grant is a passthrough and the clocked block needs no state.
pub fn arb_rr_step<N: u32>
    (last_grant: bits[N], rst: bool, enable_priority_update: bool, request: bits[N])
    -> (bits[N], bits[N]) {
    const_assert!(N >= 1);
    // Only requesters above the last winner participate before the search wraps.
    let first_pass = unroll_for! (i, pending): (u32, bits[N]) in 0..N {
        bit_slice_update(pending, i, request[i+:u1] && (last_grant >> i) == 0)
    }(bits[N]:0);
    let grant = unroll_for! (i, winners): (u32, bits[N]) in 0..N {
        // Before wraparound, only lower first-pass requests take precedence.
        // After wrapping, also defer to every first-pass request above this lane.
        // Bedrock always considers lane zero on this wrapped pass.
        let wrapped = i == 0 || (last_grant >> i) != 0;
        let lower_mask = (bits[N]:1 << i) - 1;
        let lower = (if wrapped { request } else { first_pass }) & lower_mask;
        let upper = first_pass >> (i + 1);
        let wins = request[i+:u1] && lower == 0 && (!wrapped || upper == 0);
        bit_slice_update(winners, i, wins)
    }(bits[N]:0);
    let next = if rst || N == 1 {
        arb_rr_init<N>()
    } else if enable_priority_update && request != 0 {
        grant
    } else {
        last_grant
    };
    (grant, next)
}

/// Walk the circular order from an independent index and take the first request.
fn matches_circular_order<N: u32>
    (previous: u32, rst: bool, enable: bool, request: bits[N]) -> bool {
    let last = bits[N]:1 << previous;
    let (grant, next) = arb_rr_step(last, rst, enable, request);
    let expected = for (offset, winner): (u32, bits[N]) in 0..N {
        let lane = (previous + 1 + offset) % N;
        if winner == 0 && request[lane+:u1] { bits[N]:1 << lane } else { winner }
    }(bits[N]:0);
    let expected_next = if rst {
        bits[N]:1 << (N - 1)
    } else if enable && expected != 0 {
        expected
    } else {
        last
    };
    grant == expected && next == expected_next
}

#[quickcheck(exhaustive)]
fn qc_single_requester(rst: bool, enable: bool, request: u1) -> bool {
    matches_circular_order(0, rst, enable, request)
}

#[quickcheck(exhaustive)]
fn qc_three_requesters(previous: u2, rst: bool, enable: bool, request: u3) -> bool {
    matches_circular_order((previous as u32) % 3, rst, enable, request)
}

#[quickcheck(exhaustive)]
fn qc_eight_requesters(previous: u3, rst: bool, enable: bool, request: u8) -> bool {
    matches_circular_order(previous as u32, rst, enable, request)
}
