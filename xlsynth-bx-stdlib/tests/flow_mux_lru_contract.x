// SPDX-License-Identifier: Apache-2.0

import arb_lru_model as model;
import flow_arb_lru as arb;
import flow_mux_lru as mux;
import std;

#[quickcheck(exhaustive)]
fn qc_singleton(valid: bool, data: u8, ready: bool) -> bool {
    let (control, _) = arb::transfer<1>(0, valid, ready);
    let (output, _) = mux::transfer<1, 8>(0, valid, [data], ready);
    control.push_ready == ready && control.pop_valid_unstable == valid && output.push_ready == ready &&
    output.pop_valid_unstable == valid && output.pop_data_unstable == data
}

/// Toggling a lane's own valid cannot affect its ready bit, even for an
/// arbitrary pairwise state before reset.
#[quickcheck(exhaustive)]
fn qc_ready_independent_of_own_valid(priority: u3, valid: u3, ready: bool) -> bool {
    let tags: u3[3] = [1, 2, 4];
    let (control, after) = arb::transfer<3>(priority, valid, ready);
    let (base, next) = mux::transfer<3, 3>(priority, valid, tags, ready);
    let agree = control.push_ready == base.push_ready && after == next &&
                control.pop_valid_unstable == (valid != 0) &&
                base.pop_valid_unstable == control.pop_valid_unstable;
    // In either three-way cycle, all lanes requesting means valid but no grant.
    let cyclic = priority == 0b010 || priority == 0b101;
    let cycle_ok = !cyclic || valid != 0b111 ||
                   (base.push_ready == 0 && base.pop_data_unstable == 0 && next == priority);
    for (i, ok): (u32, bool) in 0..3 {
        let toggled = valid ^ (u3:1 << i);
        let (other, _) = arb::transfer<3>(priority, toggled, ready);
        ok && control.push_ready[i+:u1] == other.push_ready[i+:u1]
    }(agree && cycle_ok)
}

/// Check every ready bit against a permutation of LRU ranks, including
/// those of idle lanes. Only the accepted subset must be one-hot or zero.
fn matches<N: u32, W: u32>
    (rank: bits[model::width(N)][N], valid: bits[N], data: bits[W][N], ready: bool) -> bool {
    let before = if model::valid(rank) { rank } else { model::initial<N>() };
    let priority = model::pairs(before);
    let (control, arb_next) = arb::transfer<N>(priority, valid, ready);
    let (output, next) = mux::transfer<N, W>(priority, valid, data, ready);
    let pop = ready && valid != 0;
    let (winner, after) = model::step(before, pop, valid);
    let accepted = control.push_ready & valid;
    let expected_ready = if ready { model::eligible<N>(before, valid) } else { 0 };
    let handshake = control.push_ready == expected_ready &&
                    control.pop_valid_unstable == (valid != 0) &&
                    output.push_ready == control.push_ready &&
                    output.pop_valid_unstable == control.pop_valid_unstable &&
                    accepted == (if pop { winner } else { 0 }) &&
                    std::popcount(accepted) == pop as bits[N];
    let order = model::valid(after) && arb_next == model::pairs(after) && next == arb_next &&
                (pop || next == priority);
    for (i, ok): (u32, bool) in 0..N {
        // Each competing pop while valid increases rank. Stalls and gaps
        // cannot lower it before service, so at most N - 1 such pops fit.
        let progress = if accepted[i+:u1] {
            after[i] == 0
        } else if pop && valid[i+:u1] {
            after[i] > before[i]
        } else {
            after[i] >= before[i]
        };
        ok && progress && (!winner[i+:u1] || output.pop_data_unstable == data[i])
    }(handshake && order && (valid != 0 || output.pop_data_unstable == 0))
}

#[quickcheck(exhaustive)]
fn qc_two(rank: u2[2], valid: u2, data: u2[2], ready: bool) -> bool {
    matches<2, 2>(rank, valid, data, ready)
}

#[quickcheck]
fn qc_five(rank: u3[5], valid: u5, data: u8[5], ready: bool) -> bool {
    matches<5, 8>(rank, valid, data, ready)
}

/// Hold pending words across a stall. The highest-ranked newcomer
/// preempts the previous winner exactly when it has higher priority.
#[quickcheck(exhaustive)]
fn qc_stalled_preemption(rank: u2[3], valid: u3, arrivals: u3, ready: bool) -> bool {
    let rank = if model::valid(rank) { rank } else { model::initial<3>() };
    let tags: u3[3] = [1, 2, 4];
    let priority = model::pairs(rank);
    let (stalled, held) = mux::transfer<3, 3>(priority, valid, tags, false);
    let (current, _) = mux::transfer<3, 3>(held, valid | arrivals, tags, ready);
    let (old, _) = model::step(rank, false, valid);
    let (new, _) = model::step(rank, false, arrivals & !valid);
    let preempts = old == 0 || one_hot_sel(new, rank) > one_hot_sel(old, rank);
    let offered = if preempts { new } else { old };
    held == priority && stalled.push_ready == 0 && stalled.pop_data_unstable == old &&
    current.pop_data_unstable == offered &&
    ((valid | arrivals) & current.push_ready) == (if ready { offered } else { 0 })
}
