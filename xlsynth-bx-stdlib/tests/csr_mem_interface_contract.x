// SPDX-License-Identifier: Apache-2.0

import csr_mem_interface as csr;
import ram_addr_decoder;

/// A legal nonempty write must fit entirely within one aligned word of
/// the bus. Enumerate the candidate masks from the least significant byte,
/// independently of the decoder's one-hot mux and array ordering.
fn write_lane<C: u32, W: u32, PARTIAL: bool>
    (data: bits[C], strb: bits[C / 8]) -> (bool, bits[W], bits[W / 8]) {
    const B = W / 8;
    for (i, result): (u32, (bool, bits[W], bits[B])) in 0..(C / W) {
        let mask = (all_ones!<bits[B]>() as bits[C / 8]) << (i * B);
        let fits = if PARTIAL { strb != 0 && (strb & mask) == strb } else { strb == mask };
        if fits { (true, data[(i * W)+:bits[W]], strb[(i * B)+:bits[B]]) } else { result }
    }((false, 0, 0))
}

/// Stall on issue, then independently choose abort and memory acceptance.
/// Return an accepted read one cycle later, even if the requester aborted.
/// Check the exact response cycle and that a dropped request stays gone.
fn transaction<A: u32, C: u32, D: u32, W: u32, M: bool, R: bool, P: bool>
    (write: bool, addr: bits[A], data: bits[C], strb: bits[C / 8], abort: bool, ready: bool,
     read_data: bits[W], read_err: bool) -> bool {
    let (fits, word, mask) = write_lane<C, W, P>(data, strb);
    let aligned = (addr as u32) % (W / 8) == 0;
    let issue = aligned && (!write || fits);
    let error = !aligned || (write && !fits && strb != 0);
    let accepted = issue && ready;
    let read = accepted && !write;
    let (first, state1) = csr::transfer<A, C, D, W, M, R, P>(
        zero!<csr::State<C, D, W, M, R>>(), true, write, addr, data, strb, false, false, false, 0,
        false);
    let (second, state2) = csr::transfer<A, C, D, W, M, R, P>(
        state1, false, false, 0, 0, 0, abort, ready, false, 0, false);
    let (third, state3) = csr::transfer<A, C, D, W, M, R, P>(
        state2, false, false, 0, 0, 0, false, false, read, read_data, read_err);
    let (fourth, _) = csr::transfer<A, C, D, W, M, R, P>(
        state3, false, false, 0, 0, 0, false, false, false, 0, false);

    let address = ((addr as u32) / (W / 8)) as bits[ram_addr_decoder::addr_width(D)];
    let access = second.mem_access_addr == address && second.mem_access_wr_en == write &&
                 (!write ||
                 (second.mem_access_wr_data == word && second.mem_access_wr_strb == mask));
    let pending = issue && !ready && !abort;
    let early = !issue || (accepted && write && M);
    let late = read || (accepted && write && !M);
    let early_response = if R { third } else { second };
    let late_response = if R { fourth } else { third };
    let replicated = for (i, ok): (u32, bool) in 0..(C / W) {
        ok && late_response.resp_rdata[(i * W)+:bits[W]] == read_data
    }(true);
    first.mem_access_valid == (issue && !M) && second.mem_access_valid == issue &&
    (!issue || access) && third.mem_access_valid == pending && fourth.mem_access_valid == pending &&
    !first.resp_valid && (if R { !second.resp_valid } else { !fourth.resp_valid }) &&
    early_response.resp_valid == early && (!early || early_response.resp_slverr == error) &&
    late_response.resp_valid == late && (!late || late_response.resp_slverr == (read && read_err)) &&
    (!read || replicated)
}

fn both_policies<A: u32, C: u32, D: u32, W: u32, M: bool, R: bool>
    (write: bool, addr: bits[A], data: bits[C], strb: bits[C / 8], abort: bool, ready: bool,
     read_data: bits[W], read_err: bool) -> bool {
    transaction<A, C, D, W, M, R, false>(write, addr, data, strb, abort, ready, read_data, read_err) &&
    transaction<A, C, D, W, M, R, true>(write, addr, data, strb, abort, ready, read_data, read_err)
}

#[quickcheck]
fn qc_all_modes
    (write: bool, addr: u8, data: u32, strb: u4, abort: bool, ready: bool, read_data: u16, err: bool)
    -> bool {
    both_policies<8, 32, 5, 16, false, false>(write, addr, data, strb, abort, ready, read_data, err) &&
    both_policies<8, 32, 5, 16, true, false>(write, addr, data, strb, abort, ready, read_data, err) &&
    both_policies<8, 32, 5, 16, false, true>(write, addr, data, strb, abort, ready, read_data, err) &&
    both_policies<8, 32, 5, 16, true, true>(write, addr, data, strb, abort, ready, read_data, err)
}

#[quickcheck]
fn qc_memory_widths
    (write: bool, addr: u8, data: u64, strb: u8, abort: bool, ready: bool, read_data: u64, err: bool)
    -> bool {
    both_policies<8, 64, 1, 8, true, true>(
        write, addr, data, strb, abort, ready, read_data as u8, err) &&
    both_policies<8, 64, 64, 32, false, true>(
        write, addr, data, strb, abort, ready, read_data as u32, err) &&
    both_policies<3, 64, 1, 64, true, false>(
        write, addr as u3, data, strb, abort, ready, read_data, err)
}
