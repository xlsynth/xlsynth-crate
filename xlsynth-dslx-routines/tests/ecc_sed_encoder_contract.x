// SPDX-License-Identifier: Apache-2.0

import ecc_sed_encoder;

/// Preserving the message in the low bits and requiring even parity on the
/// whole codeword uniquely determine the extra bit.
fn systematic_even_parity<W: u32>(data: bits[W]) -> bool {
    let codeword = ecc_sed_encoder::ecc_sed_encode(data);
    codeword as bits[W] == data && !xor_reduce(codeword)
}

#[quickcheck(exhaustive)]
fn qc_width_one(data: u1) -> bool { systematic_even_parity(data) }

#[quickcheck(exhaustive)]
fn qc_width_eight(data: u8) -> bool { systematic_even_parity(data) }

#[quickcheck]
fn qc_width_sixty_five(data: bits[65]) -> bool { systematic_even_parity(data) }
