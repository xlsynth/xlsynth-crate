// SPDX-License-Identifier: Apache-2.0

import ram_addr_decoder;
import ram_flops;
import ram_flops_tile;

struct Access<D: u32, W: u32, WP: u32, RP: u32, WORD_WIDTH: u32> {
    mem: bits[W][D],
    rst: bool,
    wr_valid: bits[WP],
    wr_addr: bits[ram_addr_decoder::addr_width(D)][WP],
    wr_data: bits[W][WP],
    wr_word_en: bits[W / WORD_WIDTH][WP],
    rd_addr_valid: bits[RP],
    rd_addr: bits[ram_addr_decoder::addr_width(D)][RP],
}

/// Bedrock permits at most one active writer per row, even with disjoint masks.
fn legal_writes<D: u32, WP: u32>
    (valid: bits[WP], addr: bits[ram_addr_decoder::addr_width(D)][WP]) -> bool {
    for (p, legal): (u32, bool) in 0..WP {
        let distinct = for (q, ok): (u32, bool) in 0..WP {
            ok && (q >= p || !valid[q+:u1] || addr[p] != addr[q])
        }(true);
        legal && (!valid[p+:u1] || ((addr[p] as u32) < D && distinct))
    }(true)
}

/// Trace each bit of each row to its old value or its writer. Check that bit
/// on each read port addressing the row, even on idle reads. A multi-row RAM
/// has unspecified read data for an unused address encoding.
fn bits_match_writes
    <D: u32, W: u32, WP: u32, RP: u32, PARTIAL: bool, WORD_WIDTH: u32, BYPASS: bool, RESET_MEM: bool>
    (a: Access<D, W, WP, RP, WORD_WIDTH>) -> bool {
    let (ports, next) = ram_flops_tile::ram_flops_tile_step<
        D, W, WP, RP, PARTIAL, WORD_WIDTH, BYPASS, RESET_MEM>(
        a.mem, a.rst, a.wr_valid, a.wr_addr, a.wr_data, a.wr_word_en, a.rd_addr_valid, a.rd_addr);
    let matches = for (row, ok): (u32, bool) in 0..D {
        for (bit, ok): (u32, bool) in 0..W {
            let old = a.mem[row][bit+:u1];
            let written = for (p, value): (u32, bool) in 0..WP {
                let writes_bit = a.wr_valid[p+:u1] && (a.wr_addr[p] as u32) == row &&
                                 (!PARTIAL || a.wr_word_en[p][(bit / WORD_WIDTH)+:u1]);
                if writes_bit { a.wr_data[p][bit+:u1] } else { value }
            }(old);
            let read_bit = if BYPASS { written } else { old };
            for (p, ok): (u32, bool) in 0..RP {
                let reads_row = D == 1 || (a.rd_addr[p] as u32) == row;
                ok && (!reads_row || ports.rd_data[p][bit+:u1] == read_bit)
            }(ok && next[row][bit+:u1] == (written && !(a.rst && RESET_MEM)))
        }(ok)
    }(true);
    ports.rd_data_valid == a.rd_addr_valid &&
    (!legal_writes<D, WP>(a.wr_valid, a.wr_addr) || matches)
}

fn all_modes<D: u32, W: u32, WP: u32, RP: u32, PARTIAL: bool, WORD_WIDTH: u32>
    (a: Access<D, W, WP, RP, WORD_WIDTH>) -> bool {
    bits_match_writes<D, W, WP, RP, PARTIAL, WORD_WIDTH, false, false>(a) &&
    bits_match_writes<D, W, WP, RP, PARTIAL, WORD_WIDTH, false, true>(a) &&
    bits_match_writes<D, W, WP, RP, PARTIAL, WORD_WIDTH, true, false>(a) &&
    bits_match_writes<D, W, WP, RP, PARTIAL, WORD_WIDTH, true, true>(a)
}

#[quickcheck(exhaustive)]
fn qc_default_tile(a: Access<1, 1, 1, 1, 1>) -> bool { all_modes<1, 1, 1, 1, false, 1>(a) }

#[quickcheck]
fn qc_single_row_masked(a: Access<1, 4, 2, 2, 2>) -> bool { all_modes<1, 4, 2, 2, true, 2>(a) }

#[quickcheck]
fn qc_multiport_full_writes(a: Access<3, 5, 2, 2, 5>) -> bool { all_modes<3, 5, 2, 2, false, 5>(a) }

#[quickcheck]
fn qc_multiport_masked_writes(a: Access<3, 6, 2, 3, 2>) -> bool {
    all_modes<3, 6, 2, 3, true, 2>(a)
}

/// Both public routines implement the same full-word 1R1W RAM.
fn matches_1r1w<BYPASS: bool, RESET_MEM: bool>(a: Access<4, 5, 1, 1, 5>) -> bool {
    let (tile, tile_next) = ram_flops_tile::ram_flops_tile_step<
        4, 5, 1, 1, false, 5, BYPASS, RESET_MEM>(
        a.mem, a.rst, a.wr_valid, a.wr_addr, a.wr_data, a.wr_word_en, a.rd_addr_valid, a.rd_addr);
    let (ram, ram_next) = ram_flops::ram_flops_step<4, 5, BYPASS, RESET_MEM>(
        a.mem, a.rst, a.wr_valid, a.wr_addr[0], a.wr_data[0], a.rd_addr_valid, a.rd_addr[0]);
    tile.rd_data_valid == ram.rd_data_valid && tile.rd_data[0] == ram.rd_data &&
    tile_next == ram_next
}

#[quickcheck]
fn qc_full_word_1r1w_equivalence(a: Access<4, 5, 1, 1, 5>) -> bool {
    matches_1r1w<false, false>(a) && matches_1r1w<false, true>(a) && matches_1r1w<true, false>(a) &&
    matches_1r1w<true, true>(a)
}
