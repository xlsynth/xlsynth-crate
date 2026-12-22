// SPDX-License-Identifier: Apache-2.0

import arb_multi_rr_contract;
import credit_sender;

/// Reference admission from a binary priority index and a fixed-width balance.
/// Debit the handshakes, including those funded entirely by returned credits.
pub fn model<N: u32, M: u32, P: u32, WITHHOLD: bool>
    (count: bits[ceillog2(M + 1)], previous: u32, request: bits[N], returned: bits[ceillog2(P + 1)],
     withhold: bits[ceillog2(M + 1)])
    -> (bits[N], bits[ceillog2(M + 1)], bits[ceillog2(M + 1)], u32) {
    type Balance = bits[ceillog2(M + 1)];
    let total = count + (returned as Balance);
    let reserved = if withhold < total { withhold } else { total };
    let available = total - reserved;
    let (ready, next) = if N == 1 {
        let funded = if WITHHOLD { available != 0 } else { count != 0 || returned != 0 };
        (funded as bits[N], previous)
    } else {
        let budget = if (available as u32) > N { N } else { available as u32 };
        let (grants, last) = arb_multi_rr_contract::model<N, N>(
            previous, true, request, budget as bits[ceillog2(N + 1)]);
        (grants.grant, last)
    };
    let remaining = for (lane, balance): (u32, Balance) in 0..N {
        balance - ((ready[lane+:u1] && request[lane+:u1]) as Balance)
    }(total);
    (ready, available, remaining, next)
}

fn matches<N: u32, M: u32, P: u32, WITHHOLD: bool>
    (count: bits[ceillog2(M + 1)], previous: u32, request: bits[N], returned: bits[ceillog2(P + 1)],
     withhold: bits[ceillog2(M + 1)]) -> bool {
    let state =
        credit_sender::State<N, M> { credit_count: count, lowest_prio: bits[N]:1 << previous };
    let (actual, next) =
        credit_sender::transfer<N, M, P, WITHHOLD>(state, request, returned, withhold);
    let (ready, available, remaining, last) =
        model<N, M, P, WITHHOLD>(count, previous, request, returned, withhold);
    actual.push_ready == ready && actual.credit_available == available &&
    next.credit_count == remaining && next.lowest_prio == (bits[N]:1 << last)
}

#[quickcheck(exhaustive)]
fn qc_unit(count: u1, request: u1, returned: u1, withhold: u1) -> bool {
    matches<1, 1, 1, true>(count, 0, request, returned, withhold) &&
    matches<1, 1, 1, false>(count, 0, request, returned, withhold)
}

#[quickcheck(exhaustive)]
fn qc_batch_return(count: u3, request: u1, returned: u2, withhold: u3) -> bool {
    matches<1, 5, 3, true>(count, 0, request, returned, withhold) &&
    matches<1, 5, 3, false>(count, 0, request, returned, withhold)
}

#[quickcheck(exhaustive)]
fn qc_three_flows(count: u3, previous: u2, request: u3, returned: u1, withhold: u3) -> bool {
    previous >= 3 || matches<3, 5, 1, true>(count, previous as u32, request, returned, withhold)
}

#[quickcheck]
fn qc_four_flows(count: u5, previous: u2, request: u4, returned: u4, withhold: u5) -> bool {
    matches<4, 16, 8, false>(count, previous as u32, request, returned, withhold)
}
