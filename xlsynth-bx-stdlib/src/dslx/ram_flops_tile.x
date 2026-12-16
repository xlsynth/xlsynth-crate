// SPDX-License-Identifier: Apache-2.0

import mux_onehot;
import ram_addr_decoder;

/// Bit p of rd_data_valid qualifies the word on read port p.
pub struct Output<RP: u32, W: u32> { rd_data_valid: bits[RP], rd_data: bits[W][RP] }

/// Single-clock transition for Bedrock's behavioral br_ram_flops_tile.
/// Returns the combinational read ports and the memory after the transition.
/// Active addresses must be in range and simultaneous writes must target
/// distinct rows, even when their word enables are disjoint. Bit 0 of a
/// port's wr_word_en controls the least significant WORD_WIDTH bits.
/// Full writes ignore the mask.
///
/// BYPASS exposes enabled subwords of a matching write immediately, including
/// during reset. RESET_MEM clears the after-state on reset. Otherwise each
/// unwritten subword has arbitrary initial contents. Reads drive data even
/// when idle. Depth one ignores both addresses. At greater depths an idle
/// out-of-range read produces zero here and is unspecified in Bedrock.
pub fn ram_flops_tile_step
    <D: u32, W: u32, WP: u32 = {1}, RP: u32 = {1}, PARTIAL: bool = {false}, WORD_WIDTH: u32 = {W},
     BYPASS: bool = {false}, RESET_MEM: bool = {false}>
    (mem: bits[W][D], rst: bool, wr_valid: bits[WP],
     wr_addr: bits[ram_addr_decoder::addr_width(D)][WP], wr_data: bits[W][WP],
     wr_word_en: bits[W / WORD_WIDTH][WP], rd_addr_valid: bits[RP],
     rd_addr: bits[ram_addr_decoder::addr_width(D)][RP]) -> (Output<RP, W>, bits[W][D]) {
    const_assert!(D >= 1 && W >= 1 && WP >= 1 && RP >= 1);
    const_assert!(WORD_WIDTH >= 1 && W % WORD_WIDTH == 0 && (PARTIAL || WORD_WIDTH == W));
    const WORDS = W / WORD_WIDTH;
    let merged = for (row, rows): (u32, bits[W][D]) in 0..D {
        let writers = for (port, select): (u32, bits[WP]) in 0..WP {
            let hit = wr_valid[port+:u1] && (D == 1 || (wr_addr[port] as u32) == row);
            bit_slice_update(select, port, hit)
        }(0);
        let data = mux_onehot::mux_onehot(writers, wr_data);
        let written = if PARTIAL {
            let enables = mux_onehot::mux_onehot(writers, wr_word_en);
            for (word, value): (u32, bits[W]) in 0..WORDS {
                let start = word * WORD_WIDTH;
                if enables[word+:u1] {
                    bit_slice_update(value, start, data[start+:bits[WORD_WIDTH]])
                } else {
                    value
                }
            }(mem[row])
        } else {
            data
        };
        update(rows, row, if writers != 0 { written } else { mem[row] })
    }(mem);

    let visible = if BYPASS { merged } else { mem };
    let rd_data = for (port, words): (u32, bits[W][RP]) in 0..RP {
        let addr = rd_addr[port];
        let data = if D == 1 {
            visible[0]
        } else if (addr as u32) < D {
            visible[addr]
        } else {
            0
        };
        update(words, port, data)
    }(zero!<bits[W][RP]>());
    let next = if RESET_MEM && rst { zero!<bits[W][D]>() } else { merged };
    (Output<RP, W> { rd_data_valid: rd_addr_valid, rd_data }, next)
}
