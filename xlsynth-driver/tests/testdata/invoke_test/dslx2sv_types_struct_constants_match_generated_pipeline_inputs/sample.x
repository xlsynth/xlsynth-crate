// SPDX-License-Identifier: Apache-2.0

struct Sample {
    channel: u8,
    value: u16,
}

const EXPECTED_SAMPLE = Sample { channel: 0x12, value: 0x3456 };
const SAMPLES = [
    Sample { channel: 0x12, value: 0x3456 },
    Sample { channel: 0xab, value: 0xcdef },
];

pub fn consume(sample: Sample) -> u24 { sample.channel ++ sample.value }
