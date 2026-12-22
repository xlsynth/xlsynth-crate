// SPDX-License-Identifier: Apache-2.0

import ecc_secded_parity;

/// Smallest Hsiao parity width R such that W + R fits in 2^(R - 1).
/// Bedrock supports data widths 4 through 1024. Other widths return zero.
pub fn parity_width(w: u32) -> u32 {
    if w < 4 || w > 1024 {
        0
    } else {
        // Start at one plus ceil(log2(w)), then account for the check bits.
        let r = 1 + (32 - clz(w - 1));
        if w + r <= (u32:1 << (r - 1)) { r } else { r + 1 }
    }
}

/// Bedrock pads to the smaller of the next power of two and the maximum
/// message length for R parity bits. Unsupported widths return zero.
pub fn message_width(w: u32) -> u32 {
    let r = parity_width(w);
    if r == 0 {
        0
    } else {
        let rounded = u32:1 << (32 - clz(w - 1));
        let maximum = (u32:1 << (r - 1)) - r;
        if rounded < maximum { rounded } else { maximum }
    }
}

pub fn codeword_width(w: u32) -> u32 { message_width(w) + parity_width(w) }

pub struct Encoded<W: u32> {
    data: bits[W],
    parity: bits[parity_width(W)],
    codeword: bits[codeword_width(W)],
}

/// Returns the data, Hsiao check bits, and full codeword. From high to low,
/// the codeword contains parity, any zero padding, and the original data.
pub fn ecc_secded_encode<W: u32>(data: bits[W]) -> Encoded<W> {
    const_assert!(W >= 4 && W <= 1024);
    const M = message_width(W);
    const R = parity_width(W);
    let message = data as bits[M];
    let parity = ecc_secded_parity::hsiao_parity<M, R>(message);
    Encoded<W> { data, parity, codeword: parity ++ message }
}
