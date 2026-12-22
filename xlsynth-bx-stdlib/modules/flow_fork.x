// SPDX-License-Identifier: Apache-2.0

import flow_fork_select_multihot;
import std;

/// Matches Bedrock RTL's br_flow_fork: every pop lane takes the same push
/// in the same cycle. Each lane's valid depends on the other lanes' ready
/// bits, never its own. With one lane this is a ready/valid passthrough.
pub fn flow_fork<N: u32>
    (push_valid: bool, pop_ready: bits[N]) -> flow_fork_select_multihot::Output<N> {
    const_assert!(N >= 1);
    flow_fork_select_multihot::flow_fork_select_multihot(push_valid, !bits[N]:0, pop_ready)
}

/// Either all lanes transfer or none do. During backpressure only a sole
/// stalled lane can see valid, even though it cannot transfer.
fn matches_broadcast<N: u32>(valid: bool, ready: bits[N]) -> bool {
    let result = flow_fork(valid, ready);
    let accepted = valid && result.push_ready;
    let transfers = if accepted { !bits[N]:0 } else { bits[N]:0 };
    let waiting = if valid && std::is_pow2(!ready) { !ready } else { bits[N]:0 };
    result.push_ready == and_reduce(ready) && (result.pop_valid_unstable & ready) == transfers &&
    (result.pop_valid_unstable & !ready) == waiting
}

#[quickcheck(exhaustive)]
fn qc_broadcast_one(valid: bool, ready: u1) -> bool { matches_broadcast(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_broadcast_two(valid: bool, ready: u2) -> bool { matches_broadcast(valid, ready) }

#[quickcheck(exhaustive)]
fn qc_broadcast_five(valid: bool, ready: u5) -> bool { matches_broadcast(valid, ready) }

#[quickcheck]
fn qc_broadcast_wide(valid: bool, ready: u32) -> bool { matches_broadcast(valid, ready) }
