// SPDX-License-Identifier: Apache-2.0

/// Each pop lane can transfer before the upstream handshake completes.
pub struct Output<N: u32> { push_ready: bool, pop_valid: bits[N] }

/// Returns (outputs, next_accepted). Bit i of accepted records a previous
/// handshake on lane i for the current push. Only the last outstanding
/// handshake retires the push; an empty selection retires immediately.
/// As in flow_fork_select_multihot, the mask affects ready even when idle.
pub fn transfer<N: u32>
    (accepted: bits[N], push_valid: bool, push_select_multihot: bits[N], pop_ready: bits[N])
    -> (Output<N>, bits[N]) {
    const_assert!(N >= 1);
    let pending = push_select_multihot & !accepted;
    let pop_valid = if push_valid { pending } else { 0 };
    let push_ready = (pending & !pop_ready) == 0;
    let next_accepted = if push_ready { 0 } else { accepted | (pop_valid & pop_ready) };
    (Output<N> { push_ready, pop_valid }, next_accepted)
}

/// Check each offer against its own history. The push completes exactly
/// when the prior and current handshakes together cover the selection.
fn matches_handshakes<N: u32>
    (accepted: bits[N], valid: bool, selected: bits[N], ready: bits[N]) -> bool {
    let (ports, next_accepted) = transfer(accepted, valid, selected, ready);
    let offers_ok = for (i, ok): (u32, bool) in 0..N {
        let owed = valid && selected[i+:u1] && !accepted[i+:u1];
        ok && ports.pop_valid[i+:u1] == owed
    }(true);
    let delivered = if valid { accepted | (selected & ready) } else { accepted };
    let complete = ((accepted | ready) & selected) == selected;
    offers_ok && ports.push_ready == complete &&
    next_accepted == (if complete { 0 } else { delivered })
}

#[quickcheck(exhaustive)]
fn qc_three_lanes(accepted: u3, valid: bool, selected: u3, ready: u3) -> bool {
    matches_handshakes(accepted, valid, selected, ready)
}

#[quickcheck]
fn qc_wide(accepted: u32, valid: bool, selected: u32, ready: u32) -> bool {
    matches_handshakes(accepted, valid, selected, ready)
}
