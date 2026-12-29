// SPDX-License-Identifier: Apache-2.0

/// Width of a transfer count in 0..=n.
pub fn count_width(n: u32) -> u32 { 32 - clz(n) }

/// The first count lanes are queued, oldest first. All other lanes are zero.
pub struct State<N: u32, W: u32> { count: bits[count_width(N)], data: bits[W][N] }

/// Returns (push_receivable, state_after). The pop outputs are the before-state.
/// Each side transfers the smaller of its sendable and receivable counts.
/// Pops free space immediately. Accepted pushes follow the retained symbols.
pub fn transfer<N: u32, W: u32>
    (state: State<N, W>, push_sendable: bits[count_width(N)], push_data: bits[W][N],
     pop_receivable: bits[count_width(N)]) -> (bits[count_width(N)], State<N, W>) {
    const_assert!(N >= 2 && W >= 1);
    type Count = bits[count_width(N)];
    type Packed = bits[N * W];
    let popped = if state.count < pop_receivable { state.count } else { pop_receivable };
    let retained = state.count - popped;
    let space = (N as Count) - retained;
    let pushed = if push_sendable < space { push_sendable } else { space };

    let offered = for (i, data): (u32, bits[W][N]) in 0..N {
        update(data, i, if (i as Count) < push_sendable { push_data[i] } else { 0 })
    }(zero!<bits[W][N]>());

    // Array casts put lane zero at the MSB. Shift in whole symbols, moving
    // the old tail to the front and the offered prefix just behind it.
    let (old, new) = for (i, pair): (u32, (Packed, Packed)) in 0..count_width(N - 1) {
        let (old, new) = pair;
        let stride = W << i;
        (
            if popped[i+:u1] { old << stride } else { old },
            if retained[i+:u1] { new >> stride } else { new },
        )
    }((state.data as Packed, offered as Packed));
    // A full-width shift can need one more count bit than the shifter uses.
    let old = if popped == N as Count { 0 } else { old };
    let new = if retained == N as Count { 0 } else { new };
    // Zero padding makes the two live ranges disjoint. Excess offers shift out.
    let data = (old | new) as bits[W][N];
    let next = if popped != 0 || pushed != 0 {
        State<N, W> { count: retained + pushed, data }
    } else {
        state
    };
    (space, next)
}
