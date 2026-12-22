// SPDX-License-Identifier: Apache-2.0

import ram_addr_decoder;

/// Division and remainder identify the selected tile and address within it.
/// Also check the live wires on every lane, including idle cycles and addresses
/// outside the RAM when no request is made.
fn routes_to_tile<D: u32, T: u32, W: u32>
    (request: bool, addr: bits[ram_addr_decoder::addr_width(D)], write: bool, data: bits[W])
    -> bool {
    let index = addr as u32;
    let valid = request && index < D;
    let data_valid = valid && write;
    let read = ram_addr_decoder::ram_addr_decode<D, T, W>(valid, addr, false, data);
    let access = ram_addr_decoder::ram_addr_decode<D, T, W, true>(valid, addr, data_valid, data);
    const TILE_DEPTH = D / T;
    const ADDR_WIDTH = ram_addr_decoder::addr_width(TILE_DEPTH);
    for (tile, ok): (u32, bool) in 0..T {
        let selected = valid && index / TILE_DEPTH == tile;
        let offset = access.out_addr[tile];

        // Even inactive lanes drive the offset relative to their own base,
        // truncated to the port width. Multi-tile, single-entry lanes tie it low.
        let raw_offset_ok = if T > 1 && TILE_DEPTH == 1 {
            offset == 0
        } else {
            ((offset as u32) + tile * TILE_DEPTH) as bits[ADDR_WIDTH] == addr as bits[ADDR_WIDTH]
        };
        ok && access.out_valid[tile+:u1] == selected &&
        access.out_data_valid[tile+:u1] == (selected && write) &&
        (!selected || (offset as u32) == index % TILE_DEPTH) && raw_offset_ok &&
        access.out_data[tile] == data
    }(read.out_valid == access.out_valid && read.out_addr == access.out_addr &&
    read.out_data_valid == 0 && read.out_data == zero!<bits[W][T]>())
}

#[quickcheck(exhaustive)]
fn qc_single_entry(request: bool, addr: u1, write: bool, data: u2) -> bool {
    routes_to_tile<1, 1, 2>(request, addr, write, data)
}

#[quickcheck(exhaustive)]
fn qc_single_tile_and_single_entry_tiles(request: bool, addr: u3, write: bool, data: u2) -> bool {
    routes_to_tile<5, 1, 2>(request, addr, write, data) &&
    routes_to_tile<5, 5, 2>(request, addr, write, data)
}

#[quickcheck(exhaustive)]
fn qc_power_of_two(request: bool, addr: u3, write: bool, data: u2) -> bool {
    routes_to_tile<8, 2, 2>(request, addr, write, data)
}

#[quickcheck(exhaustive)]
fn qc_five_tiles(request: bool, addr: u4, write: bool, data: u2) -> bool {
    routes_to_tile<10, 5, 2>(request, addr, write, data) &&
    routes_to_tile<15, 5, 2>(request, addr, write, data)
}
