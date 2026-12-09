// SPDX-License-Identifier: Apache-2.0

import ecc_secded_decoder as dec;
import ecc_secded_encoder as enc;

// The fault positions index the transmitted word, which omits message padding.
// Out-of-range positions flip nothing and two flips at the same position cancel.
fn channel_faults<W: u32, I: u32>(data: bits[W], a: bits[I], b: bits[I]) -> bool {
    const R = enc::parity_width(W);
    const N = W + R;
    let sent = enc::ecc_secded_encode(data);
    let word = sent.parity ++ sent.data;
    let received = word ^ (bits[N]:1 << a) ^ (bits[N]:1 << b);
    let decoded = dec::ecc_secded_decode(received as bits[W], received[W+:bits[R]]);
    let valid_a = (a as u32) < N;
    let valid_b = (b as u32) < N;
    let single = valid_a ^ valid_b;
    let double = valid_a && valid_b && a != b;
    let expected_word = if double { received } else { word };
    decoded.codeword == expected_word && decoded.data == expected_word as bits[W] &&
    decoded.ce == single && decoded.due == double && (decoded.syndrome != 0) == (single || double)
}

#[quickcheck(exhaustive)]
fn qc_channel_width_4(data: u4, a: u4, b: u4) -> bool { channel_faults(data, a, b) }

#[quickcheck(exhaustive)]
fn qc_channel_width_5(data: u5, a: u4, b: u4) -> bool { channel_faults(data, a, b) }

#[quickcheck]
fn qc_channel_width_64(data: u64, a: u7, b: u7) -> bool { channel_faults(data, a, b) }

// Reconstruct the encoder's matrix from the images of the unit data vectors.
// Comparing its masked XORs on arbitrary data to the actual encoder proves
// linearity, including on messages with multiple bits set.
fn encoder_basis_rows<W: u32>() -> bits[W][enc::parity_width(W)] {
    const R = enc::parity_width(W);
    for (i, rows): (u32, bits[W][R]) in 0..W {
        let column = enc::ecc_secded_encode(bits[W]:1 << i).parity;
        for (r, updated): (u32, bits[W][R]) in 0..R {
            update(updated, r, bit_slice_update(updated[r], i, column[r+:u1]))
        }(rows)
    }([0, ...])
}

// A received unit vector is a single-bit fault in an all-zero transmission.
// Check restoration of every transmitted bit and record each observed syndrome.
fn single_bit_columns<W: u32>() -> bool {
    const R = enc::parity_width(W);
    const N = W + R;
    type Seen = bits[u32:1 << R];
    let (_, valid) = for (i, (seen, valid)): (u32, (Seen, bool)) in 0..N {
        let fault = bits[N]:1 << i;
        let decoded = dec::ecc_secded_decode(fault as bits[W], fault[W+:bits[R]]);
        let fresh = !seen[decoded.syndrome+:u1];
        let restored = decoded.codeword == 0 && decoded.data == 0 && decoded.ce && !decoded.due;
        (
            bit_slice_update(seen, decoded.syndrome, true),
            valid && fresh && xor_reduce(decoded.syndrome) && restored,
        )
    }((Seen:0, true));
    valid
}

// A linear encoder makes the received syndrome depend only on the flipped
// bits. Translating the received word by an arbitrary encoding must translate
// the corrected word by that same encoding and preserve syndrome and flags.
// This lifts each checked unit-vector correction to every transmitted payload.
// Two different columns have a nonzero, even XOR because each is distinct
// and odd. Check that every such syndrome passes the received bits through.
//
// Make the width-only checks derived parameters so DSLX evaluates them
// before lowering. Otherwise XLS unrolls thousands of constant iterations
// for each proof. Pack the rows because value parameters must be bits.
fn channel_matrix
    <W: u32, R: u32 = {enc::parity_width(W)},
     PACKED_ROWS: bits[W * R] = {encoder_basis_rows<W>() as bits[W * R]},
     VALID_COLUMNS: bool = {single_bit_columns<W>()}>
    (data: bits[W], parity_error: bits[R]) -> bool {
    let rows = PACKED_ROWS as bits[W][R];
    let expected_parity = for (r, parity): (u32, bits[R]) in 0..R {
        bit_slice_update(parity, r, xor_reduce(data & rows[r]))
    }(0);
    let encoded = enc::ecc_secded_encode(data);
    let received_parity = encoded.parity ^ parity_error;
    let received = received_parity ++ data;
    let decoded = dec::ecc_secded_decode(data, received_parity);
    let base = dec::ecc_secded_decode(bits[W]:0, parity_error);
    let syndrome = rev(parity_error);
    let translated = decoded.codeword == base.codeword ^ (encoded.parity ++ data) &&
                     decoded.data == (decoded.codeword as bits[W]) && decoded.ce == base.ce &&
                     decoded.due == base.due;
    let even = xor_reduce(syndrome) ||
               (!decoded.ce && decoded.due == (syndrome != 0) && decoded.codeword == received);
    VALID_COLUMNS && encoded.data == data && encoded.parity == expected_parity &&
    decoded.syndrome == syndrome && translated && even
}

#[quickcheck]
fn qc_matrix_width_4(data: u4, parity_error: u4) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_8(data: u8, parity_error: u5) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_11(data: u11, parity_error: u5) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_16(data: u16, parity_error: u6) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_26(data: u26, parity_error: u6) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_32(data: u32, parity_error: u7) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_57(data: u57, parity_error: u7) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_64(data: u64, parity_error: u8) -> bool { channel_matrix(data, parity_error) }

#[quickcheck]
fn qc_matrix_width_120(data: bits[120], parity_error: u8) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_128(data: bits[128], parity_error: u9) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_247(data: bits[247], parity_error: u9) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_256(data: bits[256], parity_error: u10) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_502(data: bits[502], parity_error: u10) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_512(data: bits[512], parity_error: u11) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_1013(data: bits[1013], parity_error: u11) -> bool {
    channel_matrix(data, parity_error)
}

#[quickcheck]
fn qc_matrix_width_1024(data: bits[1024], parity_error: u12) -> bool {
    channel_matrix(data, parity_error)
}

// Bedrock RTL at 859cf54, br_ecc_secded_decoder.sv, construction gen_13_8.
// At data width 5, columns 5 through 7 correct implicit padding. The public
// word stays intact and CE is asserted. Odd syndromes absent from all thirteen
// columns raise DUE. The five parity-column values specify syndrome bit order.
#[quickcheck(exhaustive)]
fn qc_width_5_all_received_words(data: u5, parity: u5) -> bool {
    let h: u5[13] = [0x1c, 0x1a, 0x19, 0x15, 0x16, 0x07, 0x0b, 0x0e, 0x10, 0x08, 0x04, 0x02, 0x01];
    let full = parity ++ (data as u8);
    let syndrome = for (i, syndrome): (u32, u5) in 0..u32:13 {
        syndrome ^ if full[i+:u1] { h[i] } else { 0 }
    }(0);
    let matches = for (i, matches): (u32, u13) in 0..u32:13 {
        bit_slice_update(matches, i, syndrome == h[i])
    }(0);
    let corrected = full ^ matches;
    let expected_data = corrected as u5;
    let expected_word = corrected[8+:u5] ++ expected_data;
    let decoded = dec::ecc_secded_decode(data, parity);
    decoded.syndrome == syndrome && decoded.ce == (matches != 0) &&
    decoded.due == (syndrome != 0 && matches == 0) && decoded.data == expected_data &&
    decoded.codeword == expected_word
}
