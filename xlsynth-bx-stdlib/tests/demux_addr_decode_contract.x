// SPDX-License-Identifier: Apache-2.0

import demux_addr_decode as decode;

/// Use widened half-open intervals to check each hit independently, even
/// with overlaps. An interval crossing the end of the address space cannot
/// match the RTL's wrapped inclusive comparison.
fn check<A: u32, N: u32, HAS_DEFAULT: bool>
    (addr: bits[A], bases: bits[A][N - (HAS_DEFAULT as u32)],
     sizes: bits[A][N - (HAS_DEFAULT as u32)], forwarded: bits[A][N],
     normalize: bits[N - (HAS_DEFAULT as u32)], mask: bits[A], masks: bits[A][N]) -> bool {
    const R = N - (HAS_DEFAULT as u32);
    type Wide = bits[A + 1];
    let key = (addr & mask) as Wide;
    let result = decode::demux_addr_decode<A, N, HAS_DEFAULT>(
        addr, bases, sizes, forwarded, normalize, mask, masks);
    let select = result.select_onehot;
    let raw =
        decode::translate<A, N, HAS_DEFAULT>(forwarded, bases, normalize, all_ones!<bits[A][N]>());
    let (valid, disjoint, matched) =
        for (i, (ok, disjoint, matched)): (u32, (bool, bool, bool)) in 0..R {
            let start = bases[i] as Wide;
            let end = start + (sizes[i] as Wide);
            let hit = end <= (u1:1 ++ bits[A]:0) && start <= key && key < end;
            let disjoint = for (j, clear): (u32, bool) in 0..R {
                let other = bases[j] as Wide;
                clear &&
                (j >= i || sizes[i] == 0 || sizes[j] == 0 || end <= other ||
                other + (sizes[j] as Wide) <= start)
            }(disjoint);
            let add_back = if normalize[i+:u1] { bases[i] } else { 0 };
            (
                ok && select[i+:u1] == hit && raw[i] + add_back == forwarded[i], disjoint,
                matched || hit,
            )
        }((true, true, false));
    let masks_ok = for (i, ok): (u32, bool) in 0..N {
        ok && result.downstream_addr_out[i] == (raw[i] & masks[i])
    }(true);
    let fallback_ok =
        !HAS_DEFAULT || (select[(N - 1)+:u1] == !matched && raw[N - 1] == forwarded[N - 1]);
    valid && masks_ok && fallback_ok && (select != 0) == (matched || HAS_DEFAULT) &&
    (!disjoint || (select & (select - 1)) == 0)
}

#[quickcheck(exhaustive)]
fn qc_singleton
    (addr: u1, base: u1, size: u1, forwarded: u1, normalize: u1, mask: u1, out_mask: u1) -> bool {
    check<1, 1, false>(addr, [base], [size], [forwarded], normalize, mask, [out_mask])
}

#[quickcheck]
fn qc_default
    (addr: u5, bases: u5[2], sizes: u5[2], forwarded: u5[3], normalize: u2, mask: u5, masks: u5[3])
    -> bool {
    check<5, 3, true>(addr, bases, sizes, forwarded, normalize, mask, masks)
}

#[quickcheck]
fn qc_explicit
    (addr: u16, bases: u16[3], sizes: u16[3], forwarded: u16[3], normalize: u3, mask: u16,
     masks: u16[3]) -> bool {
    check<16, 3, false>(addr, bases, sizes, forwarded, normalize, mask, masks)
}
