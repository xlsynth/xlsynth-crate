// SPDX-License-Identifier: Apache-2.0
#![feature(type_inference_v1)]
#![feature(use_syntax)]
use wire::Item;
pub struct Envelope { header: Item }
pub fn make() -> Envelope { zero!<Envelope>() }
pub fn read(value: Item) -> u8 { value.channel }
