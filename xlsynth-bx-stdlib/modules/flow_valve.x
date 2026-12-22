// SPDX-License-Identifier: Apache-2.0

/// Ready and valid signals for N independent lanes.
pub struct Output<N: u32> { push_ready: bits[N], pop_valid_unstable: bits[N] }

/// Matches Bedrock RTL's br_flow_valve. An enabled lane passes ready back
/// and valid forward. A disabled lane blocks both, so dropping its enable
/// can withdraw an offer even while the consumer is stalled.
pub fn flow_valve<N: u32>(en: bits[N], push_valid: bits[N], pop_ready: bits[N]) -> Output<N> {
    const_assert!(N >= 1);
    Output<N> { push_ready: pop_ready & en, pop_valid_unstable: push_valid & en }
}

/// Check both signals on every lane, including cycles without a transfer.
fn matches_lanes<N: u32>(en: bits[N], valid: bits[N], ready: bits[N]) -> bool {
    let result = flow_valve(en, valid, ready);
    for (i, ok): (u32, bool) in 0..N {
        let expected = if en[i+:u1] { (ready[i+:u1], valid[i+:u1]) } else { (false, false) };
        ok && (result.push_ready[i+:u1], result.pop_valid_unstable[i+:u1]) == expected
    }(true)
}

#[quickcheck(exhaustive)]
fn qc_valve_one(en: u1, valid: u1, ready: u1) -> bool { matches_lanes(en, valid, ready) }

#[quickcheck(exhaustive)]
fn qc_valve_two(en: u2, valid: u2, ready: u2) -> bool { matches_lanes(en, valid, ready) }

#[quickcheck(exhaustive)]
fn qc_valve_four(en: u4, valid: u4, ready: u4) -> bool { matches_lanes(en, valid, ready) }

#[quickcheck]
fn qc_valve_wide(en: u32, valid: u32, ready: u32) -> bool { matches_lanes(en, valid, ready) }
