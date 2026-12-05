// SPDX-License-Identifier: Apache-2.0

import ram_data_rd_pipe;

/// Trace each output bit back to its width tile and each enabled depth row.
/// The middle width tile supplies the row's valid bit. Vary the other valids
/// independently to check the raw join as well as lockstep transactions.
fn joined_bits_match_tiles<W: u32, D: u32, C: u32>
    (tile_valid: bits[C][D], tile_data: bits[W / C][C][D]) -> bool {
    let output = ram_data_rd_pipe::ram_data_rd_join<W, D, C>(tile_valid, tile_data);
    let any_row = for (row, valid): (u32, bool) in 0..D {
        valid || tile_valid[row][(C / 2)+:u1]
    }(false);
    const TILE_WIDTH = W / C;
    for (bit, ok): (u32, bool) in 0..W {
        let expected = for (row, set): (u32, bool) in 0..D {
            let selected = D == 1 || tile_valid[row][(C / 2)+:u1];
            let source = tile_data[row][bit / TILE_WIDTH][(bit % TILE_WIDTH)+:u1];
            set || (selected && source)
        }(false);
        ok && output.data[bit+:u1] == expected
    }(output.valid == any_row)
}

#[quickcheck(exhaustive)]
fn qc_single_row(tile_valid: u3[1], tile_data: u1[3][1]) -> bool {
    joined_bits_match_tiles<3, 1, 3>(tile_valid, tile_data)
}

#[quickcheck(exhaustive)]
fn qc_single_column(tile_valid: u1[2], tile_data: u3[1][2]) -> bool {
    joined_bits_match_tiles<3, 2, 1>(tile_valid, tile_data)
}

#[quickcheck(exhaustive)]
fn qc_two_rows_two_columns(tile_valid: u2[2], tile_data: u1[2][2]) -> bool {
    joined_bits_match_tiles<2, 2, 2>(tile_valid, tile_data)
}

#[quickcheck]
fn qc_nine_bit_words(tile_valid: u3[3], tile_data: u3[3][3]) -> bool {
    joined_bits_match_tiles<9, 3, 3>(tile_valid, tile_data)
}
