// SPDX-License-Identifier: Apache-2.0

import ram_flops;
import ram_initializer;

/// Start from an arbitrary array. Check the write trace and every intermediate
/// array, so ending the sweep early leaves the unwritten suffix untouched.
fn fills_array<D: u32, W: u32>(mem: bits[W][D], value: bits[W], starts: bits[D]) -> bool {
    let idle = ram_initializer::State<D> { busy: false, addr: 0 };
    let (waiting, held) = ram_initializer::transfer(idle, value, false);
    let (accepted, first) = ram_initializer::transfer(idle, value, true);
    let idle_ok = held == idle && waiting == accepted && !accepted.busy && !accepted.wr_valid &&
                  accepted.wr_addr == 0 && accepted.wr_data == value;
    let (last, filled, ok) =
        for (i, step): (u32, (ram_initializer::State<D>, bits[W][D], bool)) in 0..D {
            let (state, array, ok) = step;
            let (p, next) = ram_initializer::transfer(state, value, starts[i+:u1]);
            let (_, written) =
                ram_flops::transfer<D, W>(array, p.wr_valid, p.wr_addr, p.wr_data, false, 0);
            let row_ok = p.busy && p.wr_valid && (p.wr_addr as u32) == i && p.wr_data == value &&
                         written == update(array, i, value);
            (next, written, ok && row_ok)
        }((first, mem, idle_ok));
    ok && last == idle && filled == [value, ...]
}

#[quickcheck(exhaustive)]
fn qc_default(mem: u1[2], value: u1, starts: u2) -> bool { fills_array(mem, value, starts) }

#[quickcheck]
fn qc_odd_depth(mem: u8[5], value: u8, starts: u5) -> bool { fills_array(mem, value, starts) }

#[quickcheck]
fn qc_wide_word(mem: bits[65][4], value: bits[65], starts: u4) -> bool {
    fills_array(mem, value, starts)
}
