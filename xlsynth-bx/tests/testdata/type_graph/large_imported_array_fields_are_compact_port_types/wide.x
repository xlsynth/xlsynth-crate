// SPDX-License-Identifier: Apache-2.0
pub struct Word { value: u64 }
pub struct Frame { bytes: u8[1048576], words: Word[16384] }
