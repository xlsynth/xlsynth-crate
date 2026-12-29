// SPDX-License-Identifier: Apache-2.0

import ecc_secded_encoder as enc;
import ecc_secded_parity;

/// The full parity-check matrix operates on a zero-padded message.
pub struct Received<W: u32> {
    codeword: bits[enc::codeword_width(W)],
    syndrome: bits[enc::parity_width(W)],
}

/// The public corrected codeword contains only the transmitted parity and
/// data. CE means corrected error and DUE means detected uncorrectable error.
pub struct Decoded<W: u32> {
    codeword: bits[W + enc::parity_width(W)],
    ce: bool,
    due: bool,
    syndrome: bits[enc::parity_width(W)],
    data: bits[W],
}

/// Inserts the implicit zero padding and computes the received syndrome.
/// Bedrock numbers the syndrome bits in reverse encoder parity-bit order.
pub fn receive<W: u32>(data: bits[W], parity: bits[enc::parity_width(W)]) -> Received<W> {
    const_assert!(W >= 4 && W <= 1024);
    const M = enc::message_width(W);
    const R = enc::parity_width(W);
    let message = data as bits[M];
    let syndrome = rev(parity ^ ecc_secded_parity::hsiao_parity<M, R>(message));
    Received<W> { codeword: parity ++ message, syndrome }
}

/// Matches a syndrome against all Hsiao columns, including the padding
/// columns. Exactly one matching column identifies the bit to flip. An
/// unmatched nonzero syndrome leaves the received bits intact and sets DUE.
pub fn correct<W: u32>
    (codeword: bits[enc::codeword_width(W)], syndrome: bits[enc::parity_width(W)]) -> Decoded<W> {
    const_assert!(W >= 4 && W <= 1024);
    const M = enc::message_width(W);
    const R = enc::parity_width(W);
    let pattern = rev(syndrome);
    let message_match = ecc_secded_parity::matching_message_bits<M, R>(pattern);
    // Parity columns form an identity matrix in encoder bit order.
    let parity_match = pattern != 0 && (pattern & (pattern - 1)) == 0;
    let ce = parity_match || message_match != 0;
    let corrected_data = (codeword as bits[W]) ^ (message_match as bits[W]);
    let corrected_parity = codeword[M+:bits[R]] ^ if parity_match { pattern } else { 0 };
    Decoded<W> {
        codeword: corrected_parity ++ corrected_data,
        ce,
        due: syndrome != 0 && !ce,
        syndrome,
        data: corrected_data,
    }
}

/// Decodes the transmitted data and parity. A single changed bit is
/// corrected. Two distinct changed bits raise DUE and preserve the received word.
pub fn ecc_secded_decode<W: u32>(data: bits[W], parity: bits[enc::parity_width(W)]) -> Decoded<W> {
    let received = receive<W>(data, parity);
    correct<W>(received.codeword, received.syndrome)
}
