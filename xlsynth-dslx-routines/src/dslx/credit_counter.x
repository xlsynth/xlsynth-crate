// SPDX-License-Identifier: Apache-2.0

/// The stored pool before the transition, credits available for this cycle,
/// and permission to accept the presented decrement.
pub struct Output<V: u32> { decr_ready: bool, value: bits[V], available: bits[V] }

/// Credits the receiver can release from the replenished pool this cycle.
pub fn available_after_withhold<V: u32>(replenished: bits[V], withhold: bits[V]) -> bits[V] {
    if replenished > withhold { replenished - withhold } else { 0 }
}

/// Computes live credit outputs and the next balance before any reset reload.
pub fn transfer<V: u32, C: u32, UNIT_DECREMENT: bool = {C == 1}, WITHHOLD: bool = {true},
                ZERO_INCREMENT: bool = {true}>
    (value: bits[V], incr_valid: bool, incr: bits[C], decr_valid: bool, decr: bits[C],
     withhold: bits[V]) -> (Output<V>, bits[V]) {
    const_assert!(C >= 1 && V >= C && (UNIT_DECREMENT || C > 1));
    let incoming = if incr_valid { incr as bits[V] } else { 0 };
    let requested = if decr_valid { decr as bits[V] } else { 0 };
    let replenished = value + incoming;
    let available = available_after_withhold(replenished, withhold);
    let decr_ready = if !UNIT_DECREMENT {
        requested <= available
    } else if WITHHOLD {
        available != 0
    } else if ZERO_INCREMENT {
        value != 0 || incoming != 0
    } else {
        value != 0 || incr_valid
    };
    let accept = decr_valid && decr_ready;
    let next = if incr_valid || accept {
        replenished - (if decr_ready { requested } else { 0 })
    } else {
        value
    };
    (Output<V> { decr_ready, value, available }, next)
}

/// Bedrock br_credit_counter transition. V and C are the bit widths required
/// to represent MaxValue and MaxChange respectively. UNIT_DECREMENT selects
/// MaxDecrement == 1. WITHHOLD and ZERO_INCREMENT correspond to Bedrock's
/// EnableCoverWithhold and EnableCoverZeroIncrement. Disabling them promises
/// zero withhold and nonzero valid increments, respectively. They specialize
/// decr_ready in unit mode. The available output always honors withhold.
///
/// Returns outputs for the before-state and the resulting stored value.
/// Credits arrive before decrement admission. The replenished value is
/// computed at V bits, then withholding floors the available amount at zero.
/// The caller is responsible for the configured credit bounds. Synchronous
/// reset overrides any transfers and samples the current initial_value.
pub fn credit_counter_step
    <V: u32, C: u32, UNIT_DECREMENT: bool = {C == 1}, WITHHOLD: bool = {true},
     ZERO_INCREMENT: bool = {true}>
    (value: bits[V], rst: bool, incr_valid: bool, incr: bits[C], decr_valid: bool, decr: bits[C],
     initial_value: bits[V], withhold: bits[V]) -> (Output<V>, bits[V]) {
    let (output, next) = transfer<V, C, UNIT_DECREMENT, WITHHOLD, ZERO_INCREMENT>(
        value, incr_valid, incr, decr_valid, decr, withhold);
    (output, if rst { initial_value } else { next })
}
