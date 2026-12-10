// SPDX-License-Identifier: Apache-2.0
/// Exchange the row and column index one bit at a time. Self-inverse.
#[inline(never)]
pub(super) fn transpose(words: &mut [u64; 64]) {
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
