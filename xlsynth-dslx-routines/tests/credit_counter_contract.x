// SPDX-License-Identifier: Apache-2.0

import credit_counter;

struct Transaction<V: u32, C: u32> {
    value: bits[V],
    rst: bool,
    incr_valid: bool,
    incr: bits[C],
    decr_valid: bool,
    decr: bits[C],
    initial_value: bits[V],
    withhold: bits[V],
}

/// The balance after replenishment partitions into reserved and available
/// credits. Between reset edges the change in balance accounts for exactly
/// the qualified increment and the accepted debit, modulo the counter width.
fn balances_match<V: u32, C: u32, UNIT: bool, WITHHOLD: bool, ZERO_INCR: bool>
    (t: Transaction<V, C>, result: (credit_counter::Output<V>, bits[V])) -> bool {
    let (ports, next) = result;
    type Balance = bits[V];
    type Wide = bits[V + 1];
    let added = if t.incr_valid { t.incr as Balance } else { 0 };
    let funded = t.value + added;
    let reserved = if funded < t.withhold { funded } else { t.withhold };
    let requested = if t.decr_valid { t.decr as Balance } else { 0 };
    let ready = if !UNIT {
        (requested as Wide) + (reserved as Wide) <= funded as Wide
    } else if WITHHOLD {
        funded > reserved
    } else {
        t.value != 0 || (t.incr_valid && (!ZERO_INCR || t.incr != 0))
    };
    let spent = if ready { requested } else { 0 };
    ports.value == t.value && ports.decr_ready == ready &&
    (ports.available as Wide) + (reserved as Wide) == funded as Wide &&
    (if t.rst { next == t.initial_value } else { next + spent == funded })
}

#[quickcheck(exhaustive)]
fn qc_single_credit(t: Transaction<1, 1>) -> bool {
    let result = credit_counter::credit_counter_step(
        t.value, t.rst, t.incr_valid, t.incr, t.decr_valid, t.decr, t.initial_value, t.withhold);
    balances_match<1, 1, true, true, true>(t, result)
}

#[quickcheck]
fn qc_unit_decrement_modes(t: Transaction<4, 2>) -> bool {
    let with_withhold = credit_counter::credit_counter_step<4, 2, true, true, true>(
        t.value, t.rst, t.incr_valid, t.incr, t.decr_valid, t.decr, t.initial_value, t.withhold);
    let without_withhold = credit_counter::credit_counter_step<4, 2, true, false>(
        t.value, t.rst, t.incr_valid, t.incr, t.decr_valid, t.decr, t.initial_value, t.withhold);
    let nonzero_increment = credit_counter::credit_counter_step<4, 2, true, false, false>(
        t.value, t.rst, t.incr_valid, t.incr, t.decr_valid, t.decr, t.initial_value, t.withhold);
    balances_match<4, 2, true, true, true>(t, with_withhold) &&
    balances_match<4, 2, true, false, true>(t, without_withhold) &&
    balances_match<4, 2, true, false, false>(t, nonzero_increment)
}

#[quickcheck]
fn qc_variable_decrement(t: Transaction<4, 2>) -> bool {
    let result = credit_counter::credit_counter_step<4, 2>(
        t.value, t.rst, t.incr_valid, t.incr, t.decr_valid, t.decr, t.initial_value, t.withhold);
    balances_match<4, 2, false, true, true>(t, result)
}

#[quickcheck]
fn qc_wide_balance(t: Transaction<40, 33>) -> bool {
    let result = credit_counter::credit_counter_step<40, 33, false, true, true>(
        t.value, t.rst, t.incr_valid, t.incr, t.decr_valid, t.decr, t.initial_value, t.withhold);
    balances_match<40, 33, false, true, true>(t, result)
}
