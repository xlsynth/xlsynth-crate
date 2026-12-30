// SPDX-License-Identifier: Apache-2.0

pub struct Output<N: u32> { enable_priority_update_to_arb: bool, grant: bits[N] }

/// A held grant overrides the arbiter and suppresses its priority update.
/// The mask controls which bits of the current grant to keep on an enabled edge.
pub fn transfer<N: u32>
    (hold: bits[N], grant_hold: bits[N], enable_grant_hold_update: bool, grant_from_arb: bits[N])
    -> (Output<N>, bits[N]) {
    const_assert!(N >= 1);
    let held = hold != 0;
    let grant = if held { hold } else { grant_from_arb };
    let next = if enable_grant_hold_update { grant & grant_hold } else { hold };
    (Output<N> { enable_priority_update_to_arb: !held && enable_grant_hold_update, grant }, next)
}

/// For callers that model synchronous reset explicitly. Reset clears the hold
/// even when updates are disabled, without changing this cycle's grant.
pub fn arb_grant_hold_step<N: u32>
    (hold: bits[N], rst: bool, grant_hold: bits[N], enable_grant_hold_update: bool,
     grant_from_arb: bits[N]) -> (Output<N>, bits[N]) {
    let (output, next) = transfer(hold, grant_hold, enable_grant_hold_update, grant_from_arb);
    (output, if rst { bits[N]:0 } else { next })
}

#[quickcheck(exhaustive)]
fn qc_held_grant_and_priority(hold: u3, rst: bool, mask: u3, enable: bool, arb: u3) -> bool {
    let (output, _) = arb_grant_hold_step(hold, rst, mask, enable, arb);
    if hold != 0 {
        output.grant == hold && !output.enable_priority_update_to_arb
    } else {
        output.grant == arb && output.enable_priority_update_to_arb == enable
    }
}

#[quickcheck(exhaustive)]
fn qc_hold_transition(hold: u3, rst: bool, mask: u3, enable: bool, arb: u3) -> bool {
    let (_, next) = arb_grant_hold_step(hold, rst, mask, enable, arb);
    let expected = for (i, lanes): (u32, u3) in u32:0..u32:3 {
        let selected = if hold == 0 { arb[i+:u1] } else { hold[i+:u1] };
        let bit = !rst && ((enable && selected && mask[i+:u1]) || (!enable && hold[i+:u1]));
        bit_slice_update(lanes, i, bit)
    }(u3:0);
    next == expected
}
