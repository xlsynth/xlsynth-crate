// SPDX-License-Identifier: Apache-2.0

/// Encodes a data word with even parity. The low W bits carry the original
/// word. Flipping any single bit of the codeword makes its parity odd.
pub fn ecc_sed_encode<W: u32>(data: bits[W]) -> bits[W + 1] {
    const_assert!(W >= 1);
    xor_reduce(data) ++ data
}
