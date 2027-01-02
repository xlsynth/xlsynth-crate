// SPDX-License-Identifier: Apache-2.0

import credit_counter_contract;
import fifo_shared_pop_ctrl_credit_ext_arbiter as fifo;

/// Follow each FIFO to its bank by address modulo P. Account for the
/// accepted head independently of the mask used to select read data.
pub fn model<P: u32, N: u32, D: u32, M: u32, ALWAYS: bool>
    (count: bits[ceillog2(M + 1)][N], valid: bits[N], head: bits[ceillog2(D)][N], returned: bits[N],
     reserve: bits[ceillog2(M + 1)][N], grant: bits[N][P], eligible: bits[N][P])
    -> (fifo::Live<P, N, D, M>, bits[ceillog2(M + 1)][N]) {
    type Balance = bits[ceillog2(M + 1)];
    type Address = bits[ceillog2(D)];
    type Tag = bits[ceillog2(N)];
    type Live = fifo::Live<P, N, D, M>;
    let (live, next) = for (i, (live, next)): (u32, (Live, Balance[N])) in 0..N {
        let bank = (head[i] as u32) % P;
        let total = count[i] + (returned[i+:u1] as Balance);
        let held = if total < reserve[i] { total } else { reserve[i] };
        let ready = total > held && eligible[bank][i+:u1];
        let request = valid[i+:u1] && total > held;
        let mask = bit_slice_update(live.arb_request[bank], i, request);
        let live = Live {
            head_ready: bit_slice_update(live.head_ready, i, ready),
            credit_available_pop: update(live.credit_available_pop, i, total - held),
            arb_request: update(live.arb_request, bank, mask),
            ..live
        };
        (live, update(next, i, total - ((ready && valid[i+:u1]) as Balance)))
    }((zero!<Live>(), count));

    // Check the raw address and tag even for idle ports and illegal grants.
    let live = for (p, live): (u32, Live) in 0..P {
        let (issue, addr, tag) = for (i, (issue, addr, tag)): (u32, (bool, Address, Tag)) in 0..N {
            let read = live.arb_request[p][i+:u1] && (ALWAYS || eligible[p][i+:u1]);
            let win = grant[p][i+:u1];
            (
                issue || read, if win { addr | head[i] } else { addr },
                if win { tag | (i as Tag) } else { tag },
            )
        }((false, 0, 0));
        Live {
            data_ram_rd_addr_valid: bit_slice_update(live.data_ram_rd_addr_valid, p, issue),
            data_ram_rd_addr: update(live.data_ram_rd_addr, p, addr),
            fifo_id: update(live.fifo_id, p, tag),
            ..live
        }
    }(live);
    (live, next)
}

fn matches<P: u32, N: u32, D: u32, M: u32, ALWAYS: bool>
    (count: bits[ceillog2(M + 1)][N], valid: bits[N], head: bits[ceillog2(D)][N], returned: bits[N],
     reserve: bits[ceillog2(M + 1)][N], grant: bits[N][P], eligible: bits[N][P]) -> bool {
    let (live, next) =
        fifo::transfer<P, N, D, M, ALWAYS>(count, valid, head, returned, reserve, grant, eligible);
    let expected =
        model<P, N, D, M, ALWAYS>(count, valid, head, returned, reserve, grant, eligible);

    // Under the arbiter contract, the winners on distinct banks are disjoint
    // and each winner spends one credit, including a same-cycle return.
    let (legal, winners, issued) =
        for (p, (legal, seen, ok)): (u32, (bool, bits[N], bool)) in 0..P {
            let g = grant[p];
            let req = live.arb_request[p];
            let permitted =
                g == (req & eligible[p]) && (g & (g - 1)) == 0 && (!ALWAYS || req == 0 || g != 0);
            (
                legal && permitted, seen | g,
                ok && (seen & g) == 0 && live.data_ram_rd_addr_valid[p+:u1] == (g != 0),
            )
        }((true, 0, true));
    type Wide = bits[ceillog2(M + 1) + 1];
    let conserved = for (i, ok): (u32, bool) in 0..N {
        let fits = credit_counter_contract::increment_fits(
            count[i], returned[i+:u1], u1:1, M as bits[ceillog2(M + 1)]);
        let total = (count[i] as Wide) + (returned[i+:u1] as Wide);
        ok && (!fits || (next[i] as Wide) + (winners[i+:u1] as Wide) == total)
    }(true);
    (live, next) == expected &&
    (!legal || (issued && winners == (valid & live.head_ready) && conserved))
}

#[quickcheck(exhaustive)]
fn qc_default
    (count: u1[2], valid: u2, head: u1[2], returned: u2, reserve: u1[2], grant: u2[1],
     eligible: u2[1]) -> bool {
    matches<1, 2, 2, 1, true>(count, valid, head, returned, reserve, grant, eligible)
}

#[quickcheck]
fn qc_two_banks
    (count: u3[3], valid: u3, head: u3[3], returned: u3, reserve: u3[3], grant: u3[2],
     eligible: u3[2]) -> bool {
    matches<2, 3, 5, 4, true>(count, valid, head, returned, reserve, grant, eligible)
}

#[quickcheck]
fn qc_delayed_grants
    (count: u2[4], valid: u4, head: u5[4], returned: u4, reserve: u2[4], grant: u4[4],
     eligible: u4[4]) -> bool {
    matches<4, 4, 32, 2, false>(count, valid, head, returned, reserve, grant, eligible)
}
