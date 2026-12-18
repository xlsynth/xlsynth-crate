// SPDX-License-Identifier: Apache-2.0

/// Each pop lane can transfer before the upstream handshake completes.
pub struct Output<N: u32> { push_ready: bool, pop_valid: bits[N] }

/// Returns (outputs, accepted_after). Bit i of accepted records a previous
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
    let next = if push_valid && !push_ready { accepted | (pending & pop_ready) } else { 0 };
    (Output<N> { push_ready, pop_valid }, next)
}

/// Check each offer against its own history. The push completes exactly
/// when the prior and current handshakes together cover the selection.
fn matches_handshakes<N: u32>
    (accepted: bits[N], valid: bool, selected: bits[N], ready: bits[N]) -> bool {
    let (ports, next) = transfer(accepted, valid, selected, ready);
    let offers_ok = for (i, ok): (u32, bool) in 0..N {
        let owed = valid && selected[i+:u1] && !accepted[i+:u1];
        ok && ports.pop_valid[i+:u1] == owed
    }(true);
    let delivered = accepted | (ports.pop_valid & ready);
    let complete = ((accepted | ready) & selected) == selected;
    offers_ok && ports.push_ready == complete &&
    next == (if valid && !complete { delivered } else { 0 })
}

#[quickcheck(exhaustive)]
fn qc_three_lanes(accepted: u3, valid: bool, selected: u3, ready: u3) -> bool {
    matches_handshakes(accepted, valid, selected, ready)
}

#[quickcheck]
fn qc_wide(accepted: u32, valid: bool, selected: u32, ready: u32) -> bool {
    matches_handshakes(accepted, valid, selected, ready)
}
