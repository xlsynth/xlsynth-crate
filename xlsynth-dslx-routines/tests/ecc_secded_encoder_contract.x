// SPDX-License-Identifier: Apache-2.0
// Copyright 2025 The XLSynth, ECCGen, and Bedrock-DSLX Authors

import ecc_secded_encoder;

// The construction ranges are from the Bedrock RTL encoder's parameter table.
// This checks every transition, including padding within a parity-width band.
#[quickcheck(exhaustive)]
fn qc_geometry(width: u11) -> bool {
    let w = width as u32;
    let (message, parity): (u32, u32) = match w {
        4 => (4, 4),
        5..=8 => (8, 5),
        9..=11 => (11, 5),
        12..=16 => (16, 6),
        17..=26 => (26, 6),
        27..=32 => (32, 7),
        33..=57 => (57, 7),
        58..=64 => (64, 8),
        65..=120 => (120, 8),
        121..=128 => (128, 9),
        129..=247 => (247, 9),
        248..=256 => (256, 10),
        257..=502 => (502, 10),
        503..=512 => (512, 11),
        513..=1013 => (1013, 11),
        1014..=1024 => (1024, 12),
        _ => (0, 0),
    };
    ecc_secded_encoder::message_width(w) == message && ecc_secded_encoder::parity_width(w) == parity &&
    ecc_secded_encoder::codeword_width(w) == message + parity
}

// Each row is a parity-check mask from Bedrock-DSLX's secded_decoder.x at
// 57bdd39. Zero syndrome means every masked XOR is zero. Because the parity
// columns form a permuted identity matrix, the message and its zero padding
// uniquely determine the parity bits.
fn valid_encoding<W: u32, N: u32, P: u32>(data: bits[W], checks: bits[N][P]) -> bool {
    let encoded = ecc_secded_encoder::ecc_secded_encode(data);
    let zero_syndrome = for (i, zero): (u32, bool) in 0..P {
        zero && !xor_reduce(encoded.codeword & checks[i])
    }(true);
    let message = data as bits[N - P];
    encoded.data == data && encoded.codeword == (encoded.parity ++ message) && zero_syndrome
}

#[quickcheck(exhaustive)]
fn qc_width_4(data: u4) -> bool {
    let checks: u8[4] = [0x87, 0x4b, 0x2d, 0x1e];
    valid_encoding(data, checks)
}

#[quickcheck(exhaustive)]
fn qc_width_5(data: u5) -> bool {
    let checks: u13[5] = [0x106c, 0x08f2, 0x04b9, 0x02c7, 0x011f];
    valid_encoding(data, checks)
}

#[quickcheck]
fn qc_width_11(data: u11) -> bool {
    let checks: u16[5] = [0x85dc, 0x46ea, 0x2771, 0x1787, 0x0c3f];
    valid_encoding(data, checks)
}

#[quickcheck]
fn qc_width_64(data: u64) -> bool {
    let checks: bits[72][8] = [
        0x80_f477_1c87_220e_4420, 0x40_daba_aa4a_9115_2210, 0x20_dadc_712c_4898_9108,
        0x10_b5e1_c711_c443_8884, 0x08_ad0f_c0f0_3c20_7842, 0x04_6b00_3ff0_03e0_07c1,
        0x02_6700_000f_ffe0_003f, 0x01_1f00_0000_001f_ffff,
    ];
    valid_encoding(data, checks)
}

fn fill_matches<W: u32>
    (ones: bool, expected_ones: bits[ecc_secded_encoder::parity_width(W)]) -> bool {
    let data = if ones { !bits[W]:0 } else { bits[W]:0 };
    let encoded = ecc_secded_encoder::ecc_secded_encode(data);
    encoded.parity == if ones { expected_ones } else { 0 }
}

// An all-ones message exercises every tap. Expected parity is the low bit
// of each row's tap count in Bedrock RTL, packed in parity-bit order.
#[quickcheck(exhaustive)]
fn qc_every_matrix(ones: bool) -> bool {
    fill_matches<4>(ones, 0xf) && fill_matches<8>(ones, 0xf) && fill_matches<11>(ones, 0x1f) &&
    fill_matches<16>(ones, 0) && fill_matches<26>(ones, 0x3f) && fill_matches<32>(ones, 0x60) &&
    fill_matches<57>(ones, 0x7f) && fill_matches<64>(ones, 0) && fill_matches<120>(ones, 0xff) &&
    fill_matches<128>(ones, 0xf) && fill_matches<247>(ones, 0x1ff) && fill_matches<256>(ones, 0) &&
    fill_matches<502>(ones, 0x3ff) && fill_matches<512>(ones, 0x483) &&
    fill_matches<1013>(ones, 0x7ff) && fill_matches<1024>(ones, 0xe7f)
}
