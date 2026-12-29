// SPDX-License-Identifier: Apache-2.0

import delay;

/// At time t, each tap i <= t must contain sample t - i regardless of
/// power-up history. The deeper taps still contain their shifted history.
fn taps_match_samples<W: u32, N: u32>
    (history: bits[W * N], samples: bits[W][N + 1], init: bits[W]) -> bool {
    let filled = delay::initial<W, N>(init);
    let fill_ok = for (i, ok): (u32, bool) in 0..N {
        ok && (filled >> (i * W)) as bits[W] == init
    }(true);
    let (_, ok) = for (t, state): (u32, (bits[W * N], bool)) in 0..N + 1 {
        let (before, ok) = state;
        let (ports, next) = delay::transfer<W, N>(before, samples[t]);
        let ok = for (i, ok): (u32, bool) in 0..N + 1 {
            let expected =
                if i <= t { samples[t - i] } else { (history >> ((i - t - 1) * W)) as bits[W] };
            ok && ports.out_stages[(i * W)+:bits[W]] == expected &&
            (i != N || ports.out_data == expected)
        }(ok);
        (next, ok)
    }((history, fill_ok));
    ok
}

#[quickcheck(exhaustive)]
fn qc_bypass(input: u2, init: u2) -> bool { taps_match_samples<2, 0>(0, [input], init) }

#[quickcheck(exhaustive)]
fn qc_single(history: u1, samples: u1[2], init: u1) -> bool {
    taps_match_samples<1, 1>(history, samples, init)
}

#[quickcheck]
fn qc_three(history: u24, samples: u8[4], init: u8) -> bool {
    taps_match_samples<8, 3>(history, samples, init)
}

#[quickcheck]
fn qc_wide(history: bits[325], samples: bits[65][6], init: bits[65]) -> bool {
    taps_match_samples<65, 5>(history, samples, init)
}
