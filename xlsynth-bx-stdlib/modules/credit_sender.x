// SPDX-License-Identifier: Apache-2.0

import arb_multi_rr;
import credit_counter;
import credit_receiver;

/// Unspent credits and the one-hot last winner. A single flow needs no priority state.
pub struct State<N: u32, MAX_CREDIT: u32> {
    credit_count: bits[credit_receiver::credit_width(MAX_CREDIT)],
    lowest_prio: bits[N],
}

/// A valid push spends one credit when its lane is ready.
pub struct Admission<N: u32, MAX_CREDIT: u32> {
    push_ready: bits[N],
    credit_available: bits[credit_receiver::credit_width(MAX_CREDIT)],
}

/// Returns admission decisions and proposed state for Bedrock's br_credit_sender.
/// Returned credits can fund pushes immediately, but credit_count + pop_credit
/// must fit MAX_CREDIT before any push spends credit. Withholding reserves
/// part of the pool. WITHHOLD=false promises a zero credit_withhold.
/// A single flow can be ready while idle. Multiple flows share the pool in
/// circular order and only granted lanes are ready. BX handles payload timing.
pub fn transfer<N: u32, MAX_CREDIT: u32, POP_MAX: u32 = {1}, WITHHOLD: bool = {true}>
    (state: State<N, MAX_CREDIT>, push_valid: bits[N],
     pop_credit: bits[credit_receiver::credit_width(POP_MAX)],
     credit_withhold: bits[credit_receiver::credit_width(MAX_CREDIT)])
    -> (Admission<N, MAX_CREDIT>, State<N, MAX_CREDIT>) {
    const_assert!(1 <= N && N <= MAX_CREDIT && 1 <= POP_MAX && POP_MAX <= MAX_CREDIT);
    const V = credit_receiver::credit_width(MAX_CREDIT);
    const C = credit_receiver::credit_width(if N > POP_MAX { N } else { POP_MAX });
    let (grant, spend, lowest_prio) = const if N == 1 {
        (push_valid, bits[C]:1, bits[N]:1)
    } else {
        let available = credit_counter::available_after_withhold(
            state.credit_count + (pop_credit as bits[V]), credit_withhold);
        let allowed = if available < N as bits[V] { available } else { N as bits[V] };
        let (winners, last) = arb_multi_rr::transfer<N, N>(
            state.lowest_prio, true, push_valid, allowed as bits[arb_multi_rr::count_width(N)]);
        (winners.grant, winners.grant_count as bits[C], last)
    };
    let (pool, credit_count) = credit_counter::transfer<V, C, {N == 1}, WITHHOLD, false>(
        state.credit_count, pop_credit != 0, pop_credit as bits[C], push_valid != 0, spend,
        credit_withhold);
    let push_ready = if N == 1 { pool.decr_ready as bits[N] } else { grant };
    (
        Admission<N, MAX_CREDIT> { push_ready, credit_available: pool.available },
        State<N, MAX_CREDIT> { credit_count, lowest_prio },
    )
}
