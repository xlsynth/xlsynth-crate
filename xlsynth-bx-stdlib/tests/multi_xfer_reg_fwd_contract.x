// SPDX-License-Identifier: Apache-2.0

import multi_xfer_reg_fwd as stage;

/// Lane zero is the oldest symbol. All lanes past the queue are zero.
pub fn well_formed<N: u32, W: u32>(queue: stage::State<N, W>) -> bool {
    for (i, ok): (u32, bool) in 0..N {
        ok && (i < (queue.count as u32) || queue.data[i] == 0)
    }((queue.count as u32) <= N)
}

fn append<N: u32, W: u32>(queue: stage::State<N, W>, symbol: bits[W]) -> stage::State<N, W> {
    stage::State<N, W> { count: queue.count + 1, data: update(queue.data, queue.count, symbol) }
}

/// Build a fresh queue one symbol at a time. First copy all unconsumed
/// symbols in order, then accept the offered prefix that fits.
pub fn model<N: u32, W: u32>
    (before: stage::State<N, W>, push_sendable: bits[stage::count_width(N)], push_data: bits[W][N],
     pop_receivable: bits[stage::count_width(N)])
    -> (bits[stage::count_width(N)], stage::State<N, W>) {
    let retained = for (i, queue): (u32, stage::State<N, W>) in 0..N {
        if i >= (pop_receivable as u32) && i < (before.count as u32) {
            append<N, W>(queue, before.data[i])
        } else {
            queue
        }
    }(zero!<stage::State<N, W>>());
    let after = for (i, queue): (u32, stage::State<N, W>) in 0..N {
        if i < (push_sendable as u32) && (queue.count as u32) < N {
            append<N, W>(queue, push_data[i])
        } else {
            queue
        }
    }(retained);
    ((N as bits[stage::count_width(N)]) - retained.count, after)
}

/// The only precondition is on stored state. Both port counts and every
/// input symbol, including rejected and unoffered lanes, are arbitrary.
fn matches_model<N: u32, W: u32>
    (before: stage::State<N, W>, push_sendable: bits[stage::count_width(N)], push_data: bits[W][N],
     pop_receivable: bits[stage::count_width(N)]) -> bool {
    let expected = model<N, W>(before, push_sendable, push_data, pop_receivable);
    let actual = stage::transfer<N, W>(before, push_sendable, push_data, pop_receivable);
    let (_, after) = actual;
    !well_formed<N, W>(before) || (actual == expected && well_formed<N, W>(after))
}

#[quickcheck(exhaustive)]
fn qc_two_symbols(before: stage::State<2, 1>, offered: u2, data: u1[2], budget: u2) -> bool {
    matches_model<2, 1>(before, offered, data, budget)
}

#[quickcheck]
fn qc_three_symbols(before: stage::State<3, 8>, offered: u2, data: u8[3], budget: u2) -> bool {
    matches_model<3, 8>(before, offered, data, budget)
}

#[quickcheck]
fn qc_four_symbols(before: stage::State<4, 3>, offered: u3, data: u3[4], budget: u3) -> bool {
    matches_model<4, 3>(before, offered, data, budget)
}
