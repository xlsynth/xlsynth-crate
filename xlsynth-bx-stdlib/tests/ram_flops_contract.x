// SPDX-License-Identifier: Apache-2.0

import ram_flops;

struct Access<D: u32, W: u32> {
    mem: bits[W][D],
    rst: bool,
    wr_valid: bool,
    wr_addr: bits[ceillog2(D)],
    wr_data: bits[W],
    rd_addr_valid: bool,
    rd_addr: bits[ceillog2(D)],
}

/// Check each row independently from arbitrary before-state, including a write
/// on the reset edge. In-range read data is observable even on an idle cycle.
fn matches_rows<D: u32, W: u32, BYPASS: bool, RESET_MEM: bool>(a: Access<D, W>) -> bool {
    let (ports, next) = ram_flops::ram_flops_step<D, W, BYPASS, RESET_MEM>(
        a.mem, a.rst, a.wr_valid, a.wr_addr, a.wr_data, a.rd_addr_valid, a.rd_addr);
    let legal_write = !a.wr_valid || (a.wr_addr as u32) < D;
    for (row, ok): (u32, bool) in 0..D {
        let write_here = a.wr_valid && (a.wr_addr as u32) == row;
        let stored = if write_here { a.wr_data } else { a.mem[row] };
        let expected_next = if RESET_MEM && a.rst { 0 } else { stored };
        let expected_read = if BYPASS { stored } else { a.mem[row] };
        ok && (!legal_write || next[row] == expected_next) &&
        ((a.rd_addr as u32) != row || ports.rd_data == expected_read)
    }(ports.rd_data_valid == a.rd_addr_valid)
}

fn all_modes_match<D: u32, W: u32>(a: Access<D, W>) -> bool {
    matches_rows<D, W, false, false>(a) && matches_rows<D, W, true, false>(a) &&
    matches_rows<D, W, false, true>(a) && matches_rows<D, W, true, true>(a)
}

#[quickcheck(exhaustive)]
fn qc_two_single_bit_rows(a: Access<2, 1>) -> bool { all_modes_match<2, 1>(a) }

#[quickcheck]
fn qc_three_five_bit_rows(a: Access<3, 5>) -> bool { all_modes_match<3, 5>(a) }
