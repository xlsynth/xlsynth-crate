// SPDX-License-Identifier: Apache-2.0

/// Bedrock address ports use at least one bit, including for a single entry.
pub fn addr_width(depth: u32) -> u32 { if depth <= 1 { 1 } else { 32 - clz(depth - 1) } }

/// Bit i of each valid mask qualifies element i of the corresponding payload array.
pub struct Output<T: u32, A: u32, W: u32> {
    out_valid: bits[T],
    out_addr: bits[A][T],
    out_data_valid: bits[T],
    out_data: bits[W][T],
}

/// Combinational decode for Bedrock's br_ram_addr_decoder. T must divide D
/// evenly. Tile i covers D / T consecutive addresses starting at i * (D / T).
/// Callers must supply an in-range address when in_valid is high and may
/// assert in_data_valid only when ENABLE_DATAPATH and in_valid are both true.
///
/// Each tile drives the low address bits of its offset even when idle. A
/// single tile passes the raw address through, and multiple single-entry tiles
/// drive address zero. The enabled datapath broadcasts the input word to every
/// tile. With the datapath disabled, both data outputs are zero.
pub fn ram_addr_decode<D: u32, T: u32, W: u32, ENABLE_DATAPATH: bool = {false}>
    (in_valid: bool, in_addr: bits[addr_width(D)], in_data_valid: bool, in_data: bits[W])
    -> Output<T, {addr_width(D / T)}, W> {
    const_assert!(D >= 1 && T >= 1 && W >= 1 && D % T == 0);
    const TILE_DEPTH = D / T;
    const A = addr_width(TILE_DEPTH);
    const RANGE_COMPARE = T > 1 && TILE_DEPTH > 1 && (D & (D - 1)) != 0;
    let addr = in_addr as u32;
    let (selected, out_addr) =
        unroll_for! (tile, (mask, offsets)): (u32, (bits[T], bits[A][T])) in 0..T {
            let (hit, offset) = if T == 1 {
                (true, in_addr as bits[A])
            } else if TILE_DEPTH == 1 {
                (addr == tile, 0)
            } else if RANGE_COMPARE {
                let base = tile * TILE_DEPTH;
                (base <= addr && addr < base + TILE_DEPTH, (addr - base) as bits[A])
            } else {
                ((addr >> A) == tile, in_addr as bits[A])
            };
            (bit_slice_update(mask, tile, hit), update(offsets, tile, offset))
        }((0, zero!<bits[A][T]>()));

    // Bedrock's range-comparison path also gates data-valid with address-valid.
    // Its other paths demultiplex the two valid signals independently.
    let data_valid = ENABLE_DATAPATH && in_data_valid && (!RANGE_COMPARE || in_valid);
    let word = if ENABLE_DATAPATH { in_data } else { 0 };
    Output<T, A, W> {
        out_valid: if in_valid { selected } else { 0 },
        out_addr,
        out_data_valid: if data_valid { selected } else { 0 },
        out_data: [word, ...],
    }
}
