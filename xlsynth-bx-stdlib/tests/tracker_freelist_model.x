// SPDX-License-Identifier: Apache-2.0

import tracker_freelist as tracker;

/// Membership by ID equality, independent of the hardware's one-hot decoders.
pub fn returns<N: u32, D: u32>(valid: bits[D], ids: bits[tracker::id_width(N)][D]) -> bits[N] {
    for (id, entries): (u32, bits[N]) in 0..N {
        let present = for (i, found): (u32, bool) in 0..D {
            found || (valid[i+:u1] && (ids[i] as u32) == id)
        }(false);
        bit_slice_update(entries, id, present)
    }(bits[N]:0)
}

/// The first count lanes have transferred. Invalid payloads do not contribute.
pub fn taken<N: u32, A: u32>
    (count: bits[tracker::count_width(A)], ids: bits[tracker::id_width(N)][A]) -> bits[N] {
    let valid = for (i, mask): (u32, bits[A]) in 0..A {
        bit_slice_update(mask, i, i < (count as u32))
    }(bits[A]:0);
    returns<N, A>(valid, ids)
}

/// Append available IDs in ascending order until all lanes are filled.
pub fn pick<N: u32, A: u32>
    (available: bits[N]) -> (bits[tracker::count_width(A)], bits[tracker::id_width(N)][A]) {
    type Count = bits[tracker::count_width(A)];
    type Id = bits[tracker::id_width(N)];
    for (id, result): (u32, (Count, Id[A])) in 0..N {
        let (count, ids) = result;
        if available[id+:u1] && (count as u32) < A {
            (count + 1, update(ids, count, id as Id))
        } else {
            result
        }
    }((Count:0, zero!<Id[A]>()))
}

/// Count members of a bitmap by summing its bits.
pub fn size<N: u32>(entries: bits[N]) -> u32 {
    for (i, count): (u32, u32) in 0..N {
        count + (entries[i+:u1] as u32)
    }(u32:0)
}
