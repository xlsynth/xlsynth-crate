// SPDX-License-Identifier: Apache-2.0

// Each function is an independent gate-count and depth measurement.
import clz_variants;

fn clz_linear_8(x: u8) -> u8 { clz_variants::clz_linear(x) }

fn clz_linear_16(x: u16) -> u16 { clz_variants::clz_linear(x) }

fn clz_linear_32(x: u32) -> u32 { clz_variants::clz_linear(x) }

fn clz_prefix_mask_8(x: u8) -> u8 { clz_variants::clz_prefix_mask(x) }

fn clz_prefix_mask_16(x: u16) -> u16 { clz_variants::clz_prefix_mask(x) }

fn clz_prefix_mask_32(x: u32) -> u32 { clz_variants::clz_prefix_mask(x) }

fn clz_grouped_8(x: u8) -> u8 { clz_variants::clz_grouped(x) }

fn clz_grouped_16(x: u16) -> u16 { clz_variants::clz_grouped(x) }

fn clz_grouped_32(x: u32) -> u32 { clz_variants::clz_grouped(x) }

fn clz_grouped_8_g2(x: u8) -> u8 { clz_variants::clz_grouped<u32:8, u32:2>(x) }

fn clz_grouped_16_g4(x: u16) -> u16 { clz_variants::clz_grouped<u32:16, u32:4>(x) }

fn clz_grouped_32_g8(x: u32) -> u32 { clz_variants::clz_grouped<u32:32, u32:8>(x) }
