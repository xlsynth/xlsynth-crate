// SPDX-License-Identifier: Apache-2.0

import credit_counter;
import credit_receiver;
import flow_xbar_core as xbar;
import mux_bin;
import mux_onehot;
import onehot2bin;

/// Read issues before the optional deallocation register and FIFO ID delay.
pub struct Live<P: u32, N: u32, D: u32, MAX_CREDIT: u32> {
    head_ready: bits[N],
    credit_available_pop: bits[credit_receiver::credit_width(MAX_CREDIT)][N],
    arb_request: bits[N][P],
    data_ram_rd_addr_valid: bits[P],
    data_ram_rd_addr: bits[ceillog2(D)][P],
    fifo_id: bits[ceillog2(N)][P],
}

/// Each funded head requests the read port selected by its low address bits.
/// A read spends credit at issue, not when the RAM returns its data. The
/// arbiter drives ready through can_grant and selects the address with grant.
pub fn transfer<P: u32, N: u32, D: u32, MAX_CREDIT: u32, ALWAYS_GRANTS: bool>
    (credit_count_pop: bits[credit_receiver::credit_width(MAX_CREDIT)][N], head_valid: bits[N],
     head: bits[ceillog2(D)][N], pop_credit: bits[N],
     credit_withhold_pop: bits[credit_receiver::credit_width(MAX_CREDIT)][N], arb_grant: bits[N][P],
     arb_can_grant: bits[N][P])
    -> (Live<P, N, D, MAX_CREDIT>, bits[credit_receiver::credit_width(MAX_CREDIT)][N]) {
    const_assert!(P >= 1 && (P & (P - 1)) == 0 && N >= 2 && D >= 2 && D >= P && MAX_CREDIT >= 1);
    const A = ceillog2(D);
    const C = credit_receiver::credit_width(MAX_CREDIT);
    type Port = bits[mux_bin::select_width(P)];
    type Balances = bits[C][N];
    type Issue = Live<P, N, D, MAX_CREDIT>;

    // Keep the request path independent of the external arbiter's feedback.
    let (available, funded, port) =
        for (i, (amounts, mask, dest)): (u32, (Balances, bits[N], Port[N])) in 0..N {
            let amount = credit_counter::available_after_withhold(
                credit_count_pop[i] + (pop_credit[i+:u1] as bits[C]), credit_withhold_pop[i]);
            (
                update(amounts, i, amount), bit_slice_update(mask, i, amount != 0),
                update(dest, i, head[i] as Port),
            )
        }((credit_count_pop, 0, zero!<Port[N]>()));

    let buffers = zero!<xbar::Buffers<N, P, A, false, false>>();
    type Mask = bits[N][P];
    let (requests, selected) = for (p, (req, sel)): (u32, (Mask, Mask)) in 0..P {
        let route = xbar::route(buffers, p, head_valid & funded, head, port, !bits[P]:0);
        (update(req, p, route.requests), update(sel, p, route.selected))
    }((zero!<Mask>(), zero!<Mask>()));

    // Route ready even for an idle head. With delayed grants, a request
    // alone cannot start a read or advance the corresponding tag pipeline.
    type Addresses = bits[A][P];
    type Ids = bits[ceillog2(N)][P];
    let (ready, valid, addresses, ids) =
        for (p, (rdy, rd, addr, tags)): (u32, (bits[N], bits[P], Addresses, Ids)) in 0..P {
            let eligible = arb_can_grant[p];
            let issue = if ALWAYS_GRANTS { requests[p] } else { requests[p] & eligible };
            (
                rdy | (selected[p] & eligible & funded), bit_slice_update(rd, p, issue != 0),
                update(addr, p, mux_onehot::mux_onehot(arb_grant[p], head)),
                update(tags, p, onehot2bin::onehot2bin(arb_grant[p]).out_data),
            )
        }((0, 0, zero!<Addresses>(), zero!<Ids>()));

    let accepted = head_valid & ready;
    let next = for (i, counts): (u32, Balances) in 0..N {
        let (_, balance) = credit_counter::transfer<C, 1, true, true, false>(
            credit_count_pop[i], pop_credit[i+:u1], 1, accepted[i+:u1], 1, credit_withhold_pop[i]);
        update(counts, i, balance)
    }(credit_count_pop);
    let live = Issue {
        head_ready: ready,
        credit_available_pop: available,
        arb_request: requests,
        data_ram_rd_addr_valid: valid,
        data_ram_rd_addr: addresses,
        fifo_id: ids,
    };
    (live, next)
}
