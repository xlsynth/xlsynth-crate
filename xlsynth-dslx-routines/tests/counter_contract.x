// SPDX-License-Identifier: Apache-2.0

import counter;

struct Update<V: u32, C: u32> {
    value: bits[V],
    rst: bool,
    reinit: bool,
    initial_value: bits[V],
    incr_valid: bool,
    incr: bits[C],
    decr_valid: bool,
    decr: bits[C],
}

/// Mathematical count from this cycle's inputs. Adding a full period before
/// taking the remainder handles negative changes in unsigned arithmetic.
pub fn projected_value<V: u32, C: u32, WRAP: bool, REINIT_AND_CHANGE: bool, SATURATE: bool>
    (value: bits[V], max_value: bits[V], reinit: bool, initial_value: bits[V], incr_valid: bool,
     incr: bits[C], decr_valid: bool, decr: bits[C]) -> bits[V] {
    type Wide = bits[V + 2];
    let base = if reinit { initial_value } else { value };
    let apply_change = !reinit || REINIT_AND_CHANGE;
    let funded = (base as Wide) + (if apply_change && incr_valid { incr as Wide } else { 0 });
    let debit = if apply_change && decr_valid { decr as Wide } else { 0 };
    let period = (max_value as Wide) + 1;
    if WRAP {
        ((period + funded - debit) % period) as bits[V]
    } else if SATURATE && funded < debit {
        0
    } else if SATURATE && funded >= debit + period {
        max_value
    } else {
        (funded - debit) as bits[V]
    }
}

/// The live projection includes reinit and qualified changes. Synchronous
/// reset overrides them only for the stored after-state.
fn matches_model<V: u32, C: u32, WRAP: bool, REINIT_AND_CHANGE: bool, SATURATE: bool>
    (u: Update<V, C>, max_value: bits[V], max_change: bits[C]) -> bool {
    let (ports, after) = counter::counter_step<V, C, WRAP, REINIT_AND_CHANGE, SATURATE>(
        max_value, max_change, u.value, u.rst, u.reinit, u.initial_value, u.incr_valid, u.incr,
        u.decr_valid, u.decr);
    let legal = u.value <= max_value && u.initial_value <= max_value &&
                (!u.incr_valid || u.incr <= max_change) && (!u.decr_valid || u.decr <= max_change);
    let expected = projected_value<V, C, WRAP, REINIT_AND_CHANGE, SATURATE>(
        u.value, max_value, u.reinit, u.initial_value, u.incr_valid, u.incr, u.decr_valid, u.decr);
    ports.value == u.value &&
    (!legal ||
    (ports.value_next == expected && after == (if u.rst { u.initial_value } else { expected })))
}

fn all_modes<V: u32, C: u32>(u: Update<V, C>, max_value: bits[V], max_change: bits[C]) -> bool {
    matches_model<V, C, true, true, false>(u, max_value, max_change) &&
    matches_model<V, C, true, false, false>(u, max_value, max_change) &&
    matches_model<V, C, false, true, true>(u, max_value, max_change) &&
    matches_model<V, C, false, false, true>(u, max_value, max_change) &&
    matches_model<V, C, false, true, false>(u, max_value, max_change) &&
    matches_model<V, C, false, false, false>(u, max_value, max_change)
}

#[quickcheck(exhaustive)]
fn qc_one_bit(u: Update<1, 1>) -> bool {
    let (ports, after) = counter::counter_step(
        u1:1, u1:1, u.value, u.rst, u.reinit, u.initial_value, u.incr_valid, u.incr, u.decr_valid,
        u.decr);
    let base = if u.reinit { u.initial_value } else { u.value };
    let projection = base ^ (u.incr_valid && u.incr) ^ (u.decr_valid && u.decr);
    all_modes<1, 1>(u, 1, 1) && ports.value == u.value && ports.value_next == projection &&
    after == (if u.rst { u.initial_value } else { projection })
}

/// Match the raw RTL projection from an arbitrary register encoding outside
/// the caller's range. For bounds 8 and 4 the temporary is four bits, so
/// adding one to 15 yields zero. An idle cycle projects 15 - 9 but holds 15.
#[quickcheck(exhaustive)]
fn qc_four_bit_projection_from_unused_count(rst: bool, incr_valid: bool) -> bool {
    let (ports, after) =
        counter::counter_step<4, 3>(8, 4, 15, rst, false, 3, incr_valid, 1, false, 0);
    ports.value == 15 && ports.value_next == (if incr_valid { 0 } else { 6 }) &&
    after ==
    (if rst {
        3
    } else if incr_valid {
        0
    } else {
        15
    })
}

#[quickcheck]
fn qc_six_values(u: Update<3, 2>) -> bool { all_modes<3, 2>(u, 5, 3) }

#[quickcheck]
fn qc_nine_values(u: Update<4, 3>) -> bool { all_modes<4, 3>(u, 8, 4) }

#[quickcheck]
fn qc_full_u64(u: Update<64, 64>) -> bool {
    all_modes<64, 64>(u, 0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff)
}
