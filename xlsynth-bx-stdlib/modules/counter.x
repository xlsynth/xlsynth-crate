// SPDX-License-Identifier: Apache-2.0

/// The current count and the combinational count projected from this cycle's inputs.
pub struct Output<V: u32> { value: bits[V], value_next: bits[V] }

/// Transition for Bedrock's br_counter. Supply the configured bounds as
/// max_value and max_change, with 1 <= max_change <= max_value. V and C
/// are the minimum bit widths of the respective bounds.
/// The caller supplies an in-range initial_value and bounds each valid change
/// by max_change (or the smaller Bedrock MaxIncrement or MaxDecrement).
///
/// WRAP counts modulo max_value + 1. SATURATE clamps to [0, max_value].
/// With both disabled, the caller must keep the result in range. Simultaneous
/// changes apply their net difference. Reinit selects initial_value as the
/// base and REINIT_AND_CHANGE controls whether the changes apply to that base.
///
/// Returns the output ports and the proposed after-state.
pub fn transfer
    <V: u32, C: u32, WRAP: bool = {true}, REINIT_AND_CHANGE: bool = {true}, SATURATE: bool = {false}>
    (max_value: bits[V], max_change: bits[C], value: bits[V], reinit: bool, initial_value: bits[V],
     incr_valid: bool, incr: bits[C], decr_valid: bool, decr: bits[C]) -> (Output<V>, bits[V]) {
    const_assert!(C >= 1 && V >= C && !(WRAP && SATURATE));

    type Temp = bits[V + 1];
    let addend = if incr_valid { incr } else { 0 };
    let subtrahend = if decr_valid { decr } else { 0 };
    let base = (if reinit { initial_value } else { value }) as Temp;
    let extended = if reinit && !REINIT_AND_CHANGE {
        base
    } else {
        base + (addend as Temp) - (subtrahend as Temp)
    };

    // Bedrock retains the extra bit only when max_value + max_change exceeds
    // the V-bit range. This also matches value_next from unused encodings.
    let total = if (max_change as bits[V]) <= !max_value {
        (extended as bits[V]) as Temp
    } else {
        extended
    };
    let max = max_value as Temp;
    let value_next = if (!WRAP && !SATURATE) || total <= max {
        total as bits[V]
    } else if SATURATE {
        if subtrahend > addend { 0 } else { max_value }
    } else {
        let period = max + 1;
        (if subtrahend > addend { total + period } else { total - period }) as bits[V]
    };
    let next = if reinit || incr_valid || decr_valid { value_next } else { value };
    (Output<V> { value, value_next }, next)
}

/// Compatibility entry point. Reset loads initial_value without changing
/// the combinational projection at value_next.
pub fn counter_step
    <V: u32, C: u32, WRAP: bool = {true}, REINIT_AND_CHANGE: bool = {true}, SATURATE: bool = {false}>
    (max_value: bits[V], max_change: bits[C], value: bits[V], rst: bool, reinit: bool,
     initial_value: bits[V], incr_valid: bool, incr: bits[C], decr_valid: bool, decr: bits[C])
    -> (Output<V>, bits[V]) {
    let (ports, next) = transfer<V, C, WRAP, REINIT_AND_CHANGE, SATURATE>(
        max_value, max_change, value, reinit, initial_value, incr_valid, incr, decr_valid, decr);
    (ports, if rst { initial_value } else { next })
}
