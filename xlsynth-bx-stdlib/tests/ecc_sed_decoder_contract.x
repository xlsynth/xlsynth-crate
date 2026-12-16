// SPDX-License-Identifier: Apache-2.0

import ecc_sed_decoder;
import ecc_sed_encoder;
import std;

/// Compare the received high bit with the low bit of the message's population count.
fn matches_received_word<W: u32>(data: bits[W], parity_bit: bool) -> bool {
    let decoded = ecc_sed_decoder::ecc_sed_decode<W>(parity_bit ++ data);
    decoded.data == data && decoded.syndrome == (parity_bit != (std::popcount(data) as bool))
}

#[quickcheck(exhaustive)]
fn qc_width_one(data: u1, parity_bit: bool) -> bool { matches_received_word(data, parity_bit) }

#[quickcheck]
fn qc_width_sixty_five(data: bits[65], parity_bit: bool) -> bool {
    matches_received_word(data, parity_bit)
}

// The zero mask checks a clean round-trip. Other masks flip any combination
// of data and parity bits. Only odd-weight masks flag an error, and all data
// flips remain visible in the decoded message.
#[quickcheck(exhaustive)]
fn qc_error_masks(data: u3, flips: u4) -> bool {
    let encoded = ecc_sed_encoder::ecc_sed_encode(data);
    let decoded = ecc_sed_decoder::ecc_sed_decode<3>(encoded ^ flips);
    decoded.data == (data ^ (flips as u3)) && decoded.syndrome == (std::popcount(flips) as bool)
}
