// SPDX-License-Identifier: Apache-2.0

import credit_receiver;

/// One transition, including an arbitrary before-state of the push outputs.
struct Transaction<N: u32, W: u32, M: u32, P: u32, Q: u32> {
    state: credit_receiver::State<M, P>,
    rst: bool,
    sender_reset: bool,
    stall: bool,
    valid: bits[N],
    data: bits[W][N],
    returned: bits[ceillog2(Q + 1)],
    initial: bits[ceillog2(M + 1)],
    withhold: bits[ceillog2(M + 1)],
}

/// The before-state, returns and control inputs completely determine both
/// credit interfaces and the after-state. Each flow's data goes only to its
/// own pop lane, even when reset or an idle valid bit makes it unobservable.
/// There are no assumptions on encoded balances, payloads or reset skew.
fn matches<N: u32, W: u32, M: u32, P: u32, Q: u32, WITHHOLD: bool>
    (t: Transaction<N, W, M, P, Q>) -> bool {
    type Balance = bits[ceillog2(M + 1)];
    type Wide = bits[ceillog2(M + 1) + 1];
    let (direct, next) = credit_receiver::credit_receiver_step<N, W, M, P, Q, false, WITHHOLD>(
        t.state, t.rst, t.sender_reset, t.stall, t.valid, t.data, t.returned, t.initial, t.withhold);
    let (registered, delayed) = credit_receiver::credit_receiver_step<
        N, W, M, P, Q, true, WITHHOLD>(
        t.state, t.rst, t.sender_reset, t.stall, t.valid, t.data, t.returned, t.initial, t.withhold);
    let reset = t.rst || t.sender_reset;
    let flows = direct.pop_valid == (if reset { 0 } else { t.valid }) && direct.pop_data == t.data;

    // Returns can fund a release immediately. Partition the replenished
    // balance into reserved and spendable amounts without overflow.
    let balance = t.state.credit_count + (t.returned as Balance);
    let reserved = if t.withhold > balance { balance } else { t.withhold };
    let available = direct.credit_available;
    let funded = direct.credit_count == t.state.credit_count &&
                 (reserved as Wide) + (available as Wide) == balance as Wide;
    let sent = direct.push_credit as Balance;
    let limit = P as Balance;
    let release = if reset || t.stall {
        sent == 0
    } else if P == 1 && !WITHHOLD {
        // Bedrock's unit-release shortcut tests the two sources separately.
        // This can differ from testing availability on out-of-contract inputs.
        (sent != 0) == (t.state.credit_count != 0 || t.returned != 0)
    } else {
        sent <= limit && sent <= available && (sent == limit || sent == available)
    };
    let accounted =
        if reset { next.credit_count == t.initial } else { next.credit_count + sent == balance };

    // Retiming changes only the two push outputs. The receiver reports its
    // local reset, and a previous release remains visible during a new stall.
    let expected = credit_receiver::Output<N, W, M, P> {
        push_receiver_in_reset: t.state.push_receiver_in_reset,
        push_credit: t.state.push_credit,
        ..direct
    };
    let retimed = registered == expected && delayed.credit_count == next.credit_count &&
                  delayed.push_receiver_in_reset == t.rst &&
                  delayed.push_credit == direct.push_credit;
    flows && funded && release && accounted && retimed && direct.push_receiver_in_reset == t.rst &&
    !next.push_receiver_in_reset && next.push_credit == 0
}

#[quickcheck(exhaustive)]
fn qc_receiver_unit(t: Transaction<1, 1, 1, 1, 1>) -> bool {
    matches<1, 1, 1, 1, 1, true>(t) && matches<1, 1, 1, 1, 1, false>(t)
}

#[quickcheck]
fn qc_receiver_unit_batch_return(t: Transaction<3, 7, 5, 1, 4>) -> bool {
    matches<3, 7, 5, 1, 4, true>(t) && matches<3, 7, 5, 1, 4, false>(t)
}

#[quickcheck]
fn qc_receiver_batch(t: Transaction<2, 8, 8, 5, 2>) -> bool {
    matches<2, 8, 8, 5, 2, true>(t) && matches<2, 8, 8, 5, 2, false>(t)
}

#[quickcheck]
fn qc_receiver_wide(t: Transaction<4, 65, 256, 3, 128>) -> bool {
    matches<4, 65, 256, 3, 128, true>(t)
}
