// SPDX-License-Identifier: Apache-2.0

/// For four calls, put the low halves in one vector and the high halves in
/// another. Pairs are already packed. A 64-way transpose is its own inverse.
pub(super) fn pack(words: &mut [u64]) {
    if words.len() == 4 {
        split_halves(words);
        words.swap(1, 2);
    } else if let Ok(square) = words.try_into() {
        transpose(square);
    }
}

pub(super) fn unpack(words: &mut [u64]) {
    if words.len() == 4 {
        words.swap(1, 2);
        split_halves(words);
    } else if let Ok(square) = words.try_into() {
        transpose(square);
    }
}

/// Exchange the middle two 32-bit lanes in each pair of 64-bit words.
fn split_halves(words: &mut [u64]) {
    for [a, b] in words.as_chunks_mut::<2>().0 {
        let middle = (*a >> 32 ^ *b) & u64::from(u32::MAX);
        *a ^= middle << 32;
        *b ^= middle;
    }
}

/// Exchange the row and column index one bit at a time. Self-inverse.
#[inline(never)]
fn transpose(words: &mut [u64; 64]) {
    fn stage<const S: usize>(words: &mut [u64; 64]) {
        const fn lo(s: usize) -> u64 {
            u64::MAX / ((1u64 << s) + 1)
        }
        for base in (0..64).step_by(S * 2) {
            for i in base..base + S {
                let delta = ((words[i] >> S) ^ words[i + S]) & lo(S);
                words[i] ^= delta << S;
                words[i + S] ^= delta;
            }
        }
    }
    stage::<1>(words);
    stage::<2>(words);
    stage::<4>(words);
    stage::<8>(words);
    stage::<16>(words);
    stage::<32>(words);
}
