// SPDX-License-Identifier: Apache-2.0

import credit_counter_contract;
import credit_sender_vc as vc;

/// Account for each VC separately. Debit the push handshake, not the grant
/// input or a later pop. Keep both arbitration inputs independent here.
pub fn model<N: u32, W: u32, M: u32, P: u32>
    (count: bits[ceillog2(M + 1)][N], eligible: bits[N], grant: bits[N], valid: bits[N],
     data: bits[W][N], returned: bits[ceillog2(P + 1)][N], reserve: bits[ceillog2(M + 1)][N])
    -> (vc::Live<N, W, M>, bits[ceillog2(M + 1)][N]) {
    type Balance = bits[ceillog2(M + 1)];
    type Tag = bits[ceillog2(N)];
    let (request, ready, available, next) =
        for (i, (req, rdy, left, after)): (u32, (bits[N], bits[N], Balance[N], Balance[N])) in 0..N {
            let total = count[i] + (returned[i] as Balance);
            let held = if total < reserve[i] { total } else { reserve[i] };
            let funded = total != held;
            let ready_i = funded && eligible[i+:u1];
            let spent = valid[i+:u1] && ready_i;
            (
                bit_slice_update(req, i, funded && valid[i+:u1]),
                bit_slice_update(rdy, i, ready_i), update(left, i, total - held),
                update(after, i, total - (spent as Balance)),
            )
        }((0, 0, count, count));

    // Compare every bit even for out-of-contract multi-hot grant masks.
    let (word, tag) = for (i, (word, tag)): (u32, (bits[W], Tag)) in 0..N {
        if grant[i+:u1] { (word | data[i], tag | (i as Tag)) } else { (word, tag) }
    }((0, 0));
    let ports = vc::Live<N, W, M> {
        request,
        enable_priority_update: true,
        push_ready: ready,
        pop_valid: or_reduce(request),
        pop_data: word,
        pop_vc: tag,
        credit_available: available,
    };
    (ports, next)
}

fn matches<N: u32, W: u32, M: u32, P: u32>
    (count: bits[ceillog2(M + 1)][N], eligible: bits[N], grant: bits[N], valid: bits[N],
     data: bits[W][N], returned: bits[ceillog2(P + 1)][N], reserve: bits[ceillog2(M + 1)][N])
    -> bool {
    let (live, next) =
        vc::transfer<N, W, M, P>(count, eligible, grant, valid, data, returned, reserve);
    let expected = model<N, W, M, P>(count, eligible, grant, valid, data, returned, reserve);

    // Under the arbiter contract the sole winner spends exactly one credit.
    // Check conservation without wrapping whenever the return fits first.
    let legal = grant == (live.request & eligible) && (grant & (grant - 1)) == 0 &&
                (live.request == 0 || grant != 0);
    type Wide = bits[ceillog2(M + 1) + 1];
    let funded = for (i, ok): (u32, bool) in 0..N {
        let fits = credit_counter_contract::increment_fits(
            count[i], true, returned[i], M as bits[ceillog2(M + 1)]);
        let total = (count[i] as Wide) + (returned[i] as Wide);
        let spent = grant[i+:u1] as Wide;
        ok && (!fits || (next[i] as Wide) + spent == total)
    }(true);
    (live, next) == expected && (!legal || (funded && (valid & live.push_ready) == grant))
}

#[quickcheck(exhaustive)]
fn qc_default
    (count: u1[2], eligible: u2, grant: u2, valid: u2, data: u1[2], returned: u1[2], reserve: u1[2])
    -> bool {
    matches<2, 1, 1, 1>(count, eligible, grant, valid, data, returned, reserve)
}

#[quickcheck]
fn qc_three_vcs
    (count: u3[3], eligible: u3, grant: u3, valid: u3, data: u8[3], returned: u2[3], reserve: u3[3])
    -> bool {
    matches<3, 8, 5, 3>(count, eligible, grant, valid, data, returned, reserve)
}

#[quickcheck]
fn qc_four_vcs
    (count: u5[4], eligible: u4, grant: u4, valid: u4, data: u64[4], returned: u3[4], reserve: u5[4])
    -> bool {
    matches<4, 64, 16, 4>(count, eligible, grant, valid, data, returned, reserve)
}
