// SPDX-License-Identifier: Apache-2.0

/// The data bits as received and the single-bit even-parity syndrome.
pub struct Decoded<W: u32> { data: bits[W], syndrome: bool }

/// An odd number of flipped bits in an even-parity codeword sets the syndrome.
/// Decoding preserves the low W data bits even when an error is detected.
pub fn ecc_sed_decode<W: u32>(codeword: bits[W + 1]) -> Decoded<W> {
    const_assert!(W >= 1);
    Decoded<W> { data: codeword as bits[W], syndrome: xor_reduce(codeword) }
}
