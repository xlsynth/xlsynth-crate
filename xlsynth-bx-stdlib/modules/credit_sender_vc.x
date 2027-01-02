// SPDX-License-Identifier: Apache-2.0

import credit_counter;
import credit_receiver;
import mux_onehot;
import onehot2bin;

/// Arbitration, admission and the shared word before optional pop retiming.
pub struct Live<N: u32, W: u32, MAX_CREDIT: u32> {
    request: bits[N],
    enable_priority_update: bool,
    push_ready: bits[N],
    pop_valid: bool,
    pop_data: bits[W],
    pop_vc: bits[ceillog2(N)],
    credit_available: bits[credit_receiver::credit_width(MAX_CREDIT)][N],
}

/// Returns the live outputs and the proposed balances for br_credit_sender_vc.
/// Each VC can spend a return immediately, after withholding. The external
/// arbiter must grant exactly one request when any exist, with
/// grant == (request & can_grant). Eligible idle VCs can still see ready.
pub fn transfer<N: u32, W: u32, MAX_CREDIT: u32, POP_MAX: u32 = {1}>
    (credit_count: bits[credit_receiver::credit_width(MAX_CREDIT)][N], can_grant: bits[N],
     grant: bits[N], push_valid: bits[N], push_data: bits[W][N],
     pop_credit: bits[credit_receiver::credit_width(POP_MAX)][N],
     credit_withhold: bits[credit_receiver::credit_width(MAX_CREDIT)][N])
    -> (Live<N, W, MAX_CREDIT>, bits[credit_receiver::credit_width(MAX_CREDIT)][N]) {
    const_assert!(N >= 2 && W >= 1 && 1 <= POP_MAX && POP_MAX <= MAX_CREDIT);
    const V = credit_receiver::credit_width(MAX_CREDIT);
    const C = credit_receiver::credit_width(POP_MAX);
    type Balances = bits[V][N];

    // Keep the request path independent of can_grant and grant so an
    // external arbiter can feed both back in the same cycle.
    let (funded, available) = for (i, (mask, amounts)): (u32, (bits[N], Balances)) in 0..N {
        let amount = credit_counter::available_after_withhold(
            credit_count[i] + (pop_credit[i] as bits[V]), credit_withhold[i]);
        (bit_slice_update(mask, i, amount != 0), update(amounts, i, amount))
    }((0, credit_count));
    let request = push_valid & funded;
    let next = for (i, counts): (u32, Balances) in 0..N {
        let debit = push_valid[i+:u1] && can_grant[i+:u1];
        let (_, balance) = credit_counter::transfer<V, C, true, true, false>(
            credit_count[i], pop_credit[i] != 0, pop_credit[i], debit, 1, credit_withhold[i]);
        update(counts, i, balance)
    }(credit_count);
    let live = Live<N, W, MAX_CREDIT> {
        request,
        enable_priority_update: true,
        push_ready: can_grant & funded,
        pop_valid: request != 0,
        pop_data: mux_onehot::mux_onehot(grant, push_data),
        pop_vc: onehot2bin::onehot2bin(grant).out_data,
        credit_available: available,
    };
    (live, next)
}
