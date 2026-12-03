// SPDX-License-Identifier: Apache-2.0

import mux_onehot;

/// A read response from one depth tile or from the complete tiled RAM.
pub struct Output<W: u32> { valid: bool, data: bits[W] }

/// Joins the C slices of one W-bit word. Width tile zero supplies the low
/// bits. All slice valids must agree. Bedrock uses the middle slice's valid.
pub fn join_width_tiles<W: u32, C: u32>
    (tile_valid: bits[C], tile_data: bits[W / C][C]) -> Output<W> {
    const_assert!(W >= 1 && C >= 1 && W % C == 0);
    Output<W> { valid: tile_valid[(C / 2)+:u1], data: array_rev(tile_data) as bits[W] }
}

/// Selects the returning depth tile. A single row drives its word even when
/// idle. With multiple rows and no valid response, the raw data is zero.
pub fn select_depth_tile<W: u32, D: u32>(row_valid: bits[D], row_data: bits[W][D]) -> Output<W> {
    Output<W> { valid: or_reduce(row_valid), data: mux_onehot::mux_onehot(row_valid, row_data) }
}

/// Combinational read-response path for Bedrock's br_ram_data_rd_pipe.
/// C must divide the word width W evenly. At most one of the D depth tiles
/// may return a word, and its C width tiles must be valid together. The BX
/// block can register slices before the width join and complete words before
/// the depth selection.
pub fn ram_data_rd_join<W: u32, D: u32, C: u32>
    (tile_valid: bits[C][D], tile_data: bits[W / C][C][D]) -> Output<W> {
    let (row_valid, row_data) =
        unroll_for! (d, (valids, words)): (u32, (bits[D], bits[W][D])) in 0..D {
            let row = join_width_tiles<W, C>(tile_valid[d], tile_data[d]);
            (bit_slice_update(valids, d, row.valid), update(words, d, row.data))
        }((0, zero!<bits[W][D]>()));
    select_depth_tile<W, D>(row_valid, row_data)
}
