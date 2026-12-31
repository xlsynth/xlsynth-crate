// SPDX-License-Identifier: Apache-2.0

import credit_counter;

/// Bedrock caller check, not a restriction on the fixed-width model below.
/// Neither a debit nor withholding creates room for an incoming credit.
pub fn increment_fits<V: u32, C: u32>
    (value: bits[V], incr_valid: bool, incr: bits[C], maximum: bits[V]) -> bool {
    const_assert!(C <= V);
    type Wide = bits[V + 1];
    let incoming = if incr_valid { incr as Wide } else { 0 };
    (value as Wide) + incoming <= maximum as Wide
}

/// A stored credit balance and one cycle of requests.
struct Transaction<V: u32, C: u32> {
    value: bits[V],
    incr_valid: bool,
    incr: bits[C],
    decr_valid: bool,
    decr: bits[C],
    withhold: bits[V],
}

/// Compare against unused capacity even for limits below the largest encoding.
/// When the increment fits, the accepted debit also balances without wrapping.
#[quickcheck(exhaustive)]
fn qc_increment_fits(t: Transaction<3, 2>, maximum: u3) -> bool {
    let fits = increment_fits(t.value, t.incr_valid, t.incr, maximum);
    let added = if t.incr_valid { t.incr as u3 } else { 0 };
    let room = t.value <= maximum && added <= maximum - t.value;
    let (ports, next) =
        credit_counter::transfer(t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    let spent = if t.decr_valid && ports.decr_ready { t.decr as u4 } else { 0 };
    fits == room &&
    (!fits || (next <= maximum && (next as u4) + spent == (t.value as u4) + (added as u4)))
}

/// The balance after replenishment partitions into reserved and available
/// credits. The change in balance accounts for the qualified increment and
/// the accepted debit, modulo the counter width.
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
    (ports.available as Wide) + (reserved as Wide) == funded as Wide && next + spent == funded
}

#[quickcheck(exhaustive)]
fn qc_single_credit(t: Transaction<1, 1>) -> bool {
    let result =
        credit_counter::transfer(t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    balances_match<1, 1, true, true, true>(t, result)
}

#[quickcheck]
fn qc_unit_decrement_modes(t: Transaction<4, 2>) -> bool {
    let with_withhold = credit_counter::transfer<4, 2, true, true, true>(
        t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    let without_withhold = credit_counter::transfer<4, 2, true, false>(
        t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    let nonzero_increment = credit_counter::transfer<4, 2, true, false, false>(
        t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    balances_match<4, 2, true, true, true>(t, with_withhold) &&
    balances_match<4, 2, true, false, true>(t, without_withhold) &&
    balances_match<4, 2, true, false, false>(t, nonzero_increment)
}

#[quickcheck]
fn qc_variable_decrement(t: Transaction<4, 2>) -> bool {
    let result = credit_counter::transfer<4, 2>(
        t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    balances_match<4, 2, false, true, true>(t, result)
}

#[quickcheck]
fn qc_wide_balance(t: Transaction<40, 33>) -> bool {
    let result = credit_counter::transfer<40, 33, false, true, true>(
        t.value, t.incr_valid, t.incr, t.decr_valid, t.decr, t.withhold);
    balances_match<40, 33, false, true, true>(t, result)
}
