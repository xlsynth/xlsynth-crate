// SPDX-License-Identifier: Apache-2.0

struct Sample {
    channel: u8,
    value: u8,
}

const FORMAT_VERSION = u8:3;
const DEFAULT_SAMPLE = Sample { channel: 16, value: 7 };
const SAMPLES = [
    Sample { channel: 16, value: 7 },
    Sample { channel: 4, value: 8 },
];
