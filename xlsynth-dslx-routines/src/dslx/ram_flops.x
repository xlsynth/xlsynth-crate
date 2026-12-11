// SPDX-License-Identifier: Apache-2.0

/// Combinational read port. Valid indicates that a read was requested.
pub struct Output<W: u32> { rd_data_valid: bool, rd_data: bits[W] }

/// Transition for Bedrock's single-clock, full-word 1R1W br_ram_flops with
/// one tile, zero pipeline stages, and UseStructuredGates disabled. Returns
/// the read outputs for the before-state and the memory after the transition.
/// An asserted read or write requires an in-range address. At an in-range
/// address, rd_data is driven even on idle reads.
///
/// BYPASS forwards a matching valid write to the read port in the same step.
pub fn transfer<D: u32, W: u32, BYPASS: bool = {false}>
    (mem: bits[W][D], wr_valid: bool, wr_addr: bits[ceillog2(D)], wr_data: bits[W],
     rd_addr_valid: bool, rd_addr: bits[ceillog2(D)]) -> (Output<W>, bits[W][D]) {
    const_assert!(D >= 2 && W >= 1);
    let rd_data = if BYPASS && wr_valid && wr_addr == rd_addr {
        wr_data
    } else if (rd_addr as u32) < D {
        mem[rd_addr]
    } else {
        // An idle read can carry an unused address encoding.
        0
    };
    let next = if wr_valid && (wr_addr as u32) < D { update(mem, wr_addr, wr_data) } else { mem };
    (Output<W> { rd_data_valid: rd_addr_valid, rd_data }, next)
}

/// Compatibility entry point for callers modeling synchronous array reset.
/// Reset takes priority over writes only with RESET_MEM. Read and bypass
/// outputs remain live. New BX blocks can use transfer and own reset locally.
pub fn ram_flops_step<D: u32, W: u32, BYPASS: bool = {false}, RESET_MEM: bool = {false}>
    (mem: bits[W][D], rst: bool, wr_valid: bool, wr_addr: bits[ceillog2(D)], wr_data: bits[W],
     rd_addr_valid: bool, rd_addr: bits[ceillog2(D)]) -> (Output<W>, bits[W][D]) {
    let (ports, next) =
        transfer<D, W, BYPASS>(mem, wr_valid, wr_addr, wr_data, rd_addr_valid, rd_addr);
    (ports, if RESET_MEM && rst { zero!<bits[W][D]>() } else { next })
}
