// SPDX-License-Identifier: Apache-2.0

import flow_deserializer as rx;
import flow_serializer as tx;
import mux_bin;

/// Check the live offer from every legal position. Count the remaining
/// slices in full-width arithmetic, independently of the RTL counter width.
fn serialize<W: u32, S: u32, MSB_FIRST: bool>
    (pos: u32, valid: bool, word: bits[W], last: bool, omit: bits[mux_bin::select_width(W / S)],
     tag: u3, ready: bool) -> bool {
    const R = W / S;
    let (ports, next) = tx::transfer<W, S, 3, MSB_FIRST>(
        pos as bits[ceillog2(R)], valid, word, last, omit, tag, ready);
    let remaining = R - pos;
    let skipped = if last && R > 1 { omit as u32 } else { 0 };
    let done = remaining == skipped + 1;
    let offset = if MSB_FIRST { W - (pos + 1) * S } else { pos * S };
    let expected = if !valid || !ready {
        pos
    } else if done || remaining == 1 {
        0
    } else {
        pos + 1
    };
    ports.push_ready == (ready && done) && ports.pop_valid == valid &&
    ports.pop_data == word[offset+:bits[S]] && ports.pop_last == (last && done) &&
    ports.pop_metadata == tag && (next as u32) == expected
}

/// Split arbitrary bits into an independent saved prefix and incoming
/// slice. A completing offer uses the live slice, even while stalled.
fn deserialize<W: u32, S: u32, MSB_FIRST: bool>
    (pos: u32, valid: bool, bits_in: bits[W], last: bool, tag: u3, ready: bool) -> bool {
    const R = W / S;
    let saved = (bits_in >> S) as bits[W - S];
    let incoming = bits_in as bits[S];
    let state = rx::State<S, W> { index: pos as bits[ceillog2(R)], slices: saved };
    let (ports, next) = rx::transfer<S, W, 3, MSB_FIRST>(state, valid, incoming, last, tag, ready);
    let full = pos + 1 == R;
    let complete = full || last;
    let accept = ready || (!full && !(valid && last));
    let store = valid && !complete;
    let expected_pos = if store {
        pos + 1
    } else if valid && ready {
        0
    } else {
        pos
    };
    let expected_tail = if last { R - pos - 1 } else { 0 };
    let expected_saved = if store { bit_slice_update(saved, pos * S, incoming) } else { saved };
    // Only the prefix through pos is meaningful on a partial last.
    let live = for (i, ok): (u32, bool) in 0..R {
        let offset = if MSB_FIRST { W - (i + 1) * S } else { i * S };
        let expected = if i == pos { incoming } else { bits_in[((i + 1) * S)+:bits[S]] };
        ok && (i > pos || ports.pop_data[offset+:bits[S]] == expected)
    }(true);
    ports.push_ready == accept && ports.pop_valid == (valid && complete) && ports.pop_last == last &&
    (ports.pop_last_dont_care_count as u32) == expected_tail && ports.pop_metadata == tag &&
    (!ports.pop_valid || live) && (next.index as u32) == expected_pos &&
    next.slices == expected_saved
}

fn both_orders<W: u32, S: u32>
    (index: bits[mux_bin::select_width(W / S)], valid: bool, word: bits[W], last: bool,
     omit: bits[mux_bin::select_width(W / S)], tag: u3, ready: bool) -> bool {
    let pos = (index as u32) % (W / S);
    serialize<W, S, false>(pos, valid, word, last, omit, tag, ready) &&
    serialize<W, S, true>(pos, valid, word, last, omit, tag, ready) &&
    deserialize<W, S, false>(pos, valid, word, last, tag, ready) &&
    deserialize<W, S, true>(pos, valid, word, last, tag, ready)
}

#[quickcheck(exhaustive)]
fn qc_bypass(valid: bool, data: u1, last: bool, count: u1, tag: u3, ready: bool) -> bool {
    both_orders<1, 1>(0, valid, data, last, count, tag, ready)
}

#[quickcheck(exhaustive)]
fn qc_three(index: u2, valid: bool, data: u3, last: bool, count: u2, tag: u3, ready: bool) -> bool {
    both_orders<3, 1>(index, valid, data, last, count, tag, ready)
}

#[quickcheck]
fn qc_four_bytes
    (index: u2, valid: bool, data: u32, last: bool, count: u2, tag: u3, ready: bool) -> bool {
    both_orders<32, 8>(index, valid, data, last, count, tag, ready)
}
