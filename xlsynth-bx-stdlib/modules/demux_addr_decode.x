// SPDX-License-Identifier: Apache-2.0

/// Bit i selects downstream i. Addresses are driven even on unselected lanes.
pub struct Output<A: u32, N: u32> { select_onehot: bits[N], downstream_addr_out: bits[A][N] }

/// Decode the masked issue address. Enabled ranges must not wrap or overlap.
/// A zero size disables a range. Like Bedrock, an illegal overlap sets every
/// matching bit rather than prioritizing a route.
pub fn select_routes<A: u32, N: u32, HAS_DEFAULT: bool>
    (addr: bits[A], bases: bits[A][N - (HAS_DEFAULT as u32)],
     sizes: bits[A][N - (HAS_DEFAULT as u32)], upstream_mask: bits[A]) -> bits[N] {
    const_assert!(A >= 1 && N > (HAS_DEFAULT as u32));
    const R = N - (HAS_DEFAULT as u32);
    let key = addr & upstream_mask;
    let hits = for (i, hits): (u32, bits[N]) in 0..R {
        let limit = bases[i] + sizes[i] - 1;
        let hit = sizes[i] != 0 && bases[i] <= key && key <= limit;
        bit_slice_update(hits, i, hit)
    }(0);
    if HAS_DEFAULT { bit_slice_update(hits, R, hits == 0) } else { hits }
}

/// Translate each forwarded address, not the masked issue address. When
/// retiming a normalized request, hold its base stable until delivery.
/// The optional last (default) lane has a mask but no base.
pub fn translate<A: u32, N: u32, HAS_DEFAULT: bool>
    (addresses: bits[A][N], bases: bits[A][N - (HAS_DEFAULT as u32)],
     normalize: bits[N - (HAS_DEFAULT as u32)], downstream_masks: bits[A][N]) -> bits[A][N] {
    const_assert!(A >= 1 && N > (HAS_DEFAULT as u32));
    const R = N - (HAS_DEFAULT as u32);
    let translated = for (i, result): (u32, bits[A][N]) in 0..R {
        let addr = if normalize[i+:u1] { addresses[i] - bases[i] } else { addresses[i] };
        update(result, i, addr & downstream_masks[i])
    }(addresses);
    if HAS_DEFAULT {
        update(translated, N - 1, addresses[N - 1] & downstream_masks[N - 1])
    } else {
        translated
    }
}

/// Combinational br_demux_addr_decode. Alignment restrictions and addr_valid
/// affect Bedrock's integration checks only. Masks and normalization flags
/// are explicit here so a caller can supply its compile-time configuration.
pub fn demux_addr_decode<A: u32, N: u32, HAS_DEFAULT: bool = {false}>
    (addr: bits[A], bases: bits[A][N - (HAS_DEFAULT as u32)],
     sizes: bits[A][N - (HAS_DEFAULT as u32)], addresses: bits[A][N],
     normalize: bits[N - (HAS_DEFAULT as u32)], upstream_mask: bits[A], downstream_masks: bits[A][N])
    -> Output<A, N> {
    Output<A, N> {
        select_onehot: select_routes<A, N, HAS_DEFAULT>(addr, bases, sizes, upstream_mask),
        downstream_addr_out: translate<A, N, HAS_DEFAULT>(
            addresses, bases, normalize, downstream_masks),
    }
}
