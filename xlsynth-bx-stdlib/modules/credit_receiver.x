// SPDX-License-Identifier: Apache-2.0

import credit_counter;

/// Number of bits required for a positive inclusive credit limit.
pub fn credit_width(maximum: u32) -> u32 { 32 - clz(maximum) }

/// The shared credit pool and credits pending delivery to the sender.
/// With REGISTER_PUSH disabled, the transition ignores and clears push_credit.
pub struct State<MAX_CREDIT: u32, PUSH_MAX: u32> {
    credit_count: bits[credit_width(MAX_CREDIT)],
    push_credit: bits[credit_width(PUSH_MAX)],
}

/// pop_valid[i] qualifies pop_data[i]. All flows share one credit pool.
pub struct Output<N: u32, W: u32, MAX_CREDIT: u32, PUSH_MAX: u32> {
    push_receiver_in_reset: bool,
    push_credit: bits[credit_width(PUSH_MAX)],
    pop_valid: bits[N],
    pop_data: bits[W][N],
    credit_count: bits[credit_width(MAX_CREDIT)],
    credit_available: bits[credit_width(MAX_CREDIT)],
}

/// Forwards each push to its pop lane and computes the next credit balance.
/// The attached buffer returns pop_credit. The receiver can release those
/// credits immediately, up to PUSH_MAX, unless credits are withheld or stalled.
/// REGISTER_PUSH delays delivery by one cycle. The balance is debited on
/// release. The BX block supplies push_receiver_in_reset, which is false here.
///
/// Credit and change limits are inclusive. Returns must fit MAX_CREDIT before
/// release. Only send words backed by credit. Without REGISTER_PUSH, return
/// at most the credits outstanding before this cycle: an older credit can
/// bypass the buffer, but a new release cannot. WITHHOLD=false promises a zero
/// credit_withhold input and specializes single-credit admission as in Bedrock.
pub fn transfer
    <N: u32, W: u32, MAX_CREDIT: u32, PUSH_MAX: u32 = {1}, POP_MAX: u32 = {1},
     REGISTER_PUSH: bool = {false}, WITHHOLD: bool = {true}>
    (state: State<MAX_CREDIT, PUSH_MAX>, push_credit_stall: bool, push_valid: bits[N],
     push_data: bits[W][N], pop_credit: bits[credit_width(POP_MAX)],
     credit_withhold: bits[credit_width(MAX_CREDIT)])
    -> (Output<N, W, MAX_CREDIT, PUSH_MAX>, State<MAX_CREDIT, PUSH_MAX>) {
    const_assert!(N >= 1 && W >= 1 && MAX_CREDIT >= N);
    const_assert!(PUSH_MAX >= 1 && PUSH_MAX <= MAX_CREDIT && POP_MAX >= 1 && POP_MAX <= MAX_CREDIT);
    const V = credit_width(MAX_CREDIT);
    const C = credit_width(if PUSH_MAX > POP_MAX { PUSH_MAX } else { POP_MAX });
    type Push = bits[credit_width(PUSH_MAX)];

    // Unit mode always requests one credit and relies on decr_ready.
    // Multi-credit mode caps the request at the amount available this cycle.
    let available = credit_counter::available_after_withhold(
        state.credit_count + (pop_credit as bits[V]), credit_withhold);
    let request = if PUSH_MAX == 1 || available >= PUSH_MAX as bits[V] {
        PUSH_MAX as Push
    } else {
        available as Push
    };
    let (pool, credit_count) = credit_counter::transfer<V, C, {PUSH_MAX == 1}, WITHHOLD, false>(
        state.credit_count, pop_credit != 0, pop_credit as bits[C], !push_credit_stall,
        request as bits[C], credit_withhold);
    let released = if !push_credit_stall && pool.decr_ready { request } else { 0 };
    let output = Output<N, W, MAX_CREDIT, PUSH_MAX> {
        push_receiver_in_reset: false,
        push_credit: if REGISTER_PUSH { state.push_credit } else { released },
        pop_valid: push_valid,
        pop_data: push_data,
        credit_count: pool.value,
        credit_available: pool.available,
    };
    let next = State<MAX_CREDIT, PUSH_MAX> {
        credit_count,
        push_credit: if REGISTER_PUSH { released } else { 0 },
    };
    (output, next)
}
