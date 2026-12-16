// SPDX-License-Identifier: Apache-2.0

import fifo_staging_buffer;
import mux_onehot;

/// Enqueue each read at issue. Its position in the reference queue decreases
/// whenever an older word pops. Stage zero holds the newest read.
pub fn advance_positions<T: u32>(positions: u32[T], staged: u32, popped: bool) -> u32[T] {
    for (i, next): (u32, u32[T]) in 0..T {
        let previous = if i == 0 { staged } else { positions[i - 1] };
        update(next, i, previous - (popped as u32))
    }(positions)
}

fn rotate<N: u32>(head: bits[N], distance: u32) -> bits[N] {
    (head << distance) | (head >> (N - distance))
}

/// Relates the staged prefix of an independent queue to the pop register,
/// arrived words, and outstanding RAM responses. Only live payloads matter.
pub fn represents_queue<D: u32, W: u32, L: u32, S: u32, BYPASS: bool, REGISTER_POP: bool>
    (state: fifo_staging_buffer::State<W, L, S, REGISTER_POP>, staged: u32, words: bits[W][D],
     pending: bits[fifo_staging_buffer::delay_stages(L)],
     responses: bits[W][fifo_staging_buffer::delay_stages(L)],
     positions: u32[fifo_staging_buffer::delay_stages(L)]) -> bool {
    const N = S - (REGISTER_POP as u32);
    type Mask = bits[fifo_staging_buffer::lanes(S, REGISTER_POP)];
    let registered = REGISTER_POP && state.output_reg.valid;
    let start = registered as u32;
    let controls = (state.staged_items as u32) == staged && staged <= S &&
                   state.pop_empty == (staged == 0) &&
                   (!registered || (staged > 0 && state.output_reg.data == words[0]));

    // Pending positions are strictly decreasing with age. At most one
    // younger word entered per cycle. Without bypass they form a suffix.
    let (waiting, inflight, _, ok) =
        for (i, (waiting, inflight, prev, ok)): (u32, (bits[D], u32, u32, bool)) in 0..L {
            let pos = positions[i];
            let lane = rotate(state.rd_ptr, pos - start);
            let reserved = (state.delay.data >> (i * N)) as Mask;
            if pending[i+:u1] {
                let matches = pos >= start && pos < prev && staged - pos <= i + 1 &&
                              (BYPASS || pos + 1 == prev) && words[pos] == responses[i] &&
                              (!BYPASS || N < 2 || reserved == lane);
                (waiting | (bits[D]:1 << pos), inflight + 1, pos, ok && matches)
            } else {
                (waiting, inflight, prev, ok)
            }
        }((0, 0, staged, controls));

    // If the output register is empty, the oldest staged word must still be
    // in flight. All arrived words ahead of it would already have advanced.
    let ok = ok && (!REGISTER_POP || registered || staged == 0 || waiting[0+:u1]);
    let buffered = staged - start - inflight;
    if N == 0 {
        ok && buffered == 0
    } else if N == 1 {
        let filled = state.mem_valid != 0;
        let slot = if waiting[0+:u1] { 1 } else { start };
        ok && buffered == (filled as u32) && (!filled || state.mem[0] == words[slot]) &&
        (!filled || inflight == 0 || (state.buffer_bypass && waiting[0+:u1])) &&
        (if BYPASS { (state.inflight as u32) == inflight } else { !state.buffer_bypass })
    } else {
        // A bypass-capable ring reserves lanes at issue. Otherwise it only
        // allocates space for returned words and the pipeline holds the tail.
        let occupied = if BYPASS { staged - start } else { buffered };
        let head = state.rd_ptr;

        // With N+1 reservations, the pending head goes directly to the
        // vacant pop register. Its lane belongs to the youngest word.
        let shared = BYPASS && REGISTER_POP && occupied == N + 1;
        let tail = if shared { 1 } else { occupied };
        let ring = (occupied <= N || shared) && head != 0 && (head & (head - 1)) == 0 &&
                   state.wr_ptr == rotate(head, tail) && (occupied < N || state.maybe_full) &&
                   (occupied != 0 || !state.maybe_full);
        let (filled, ok) = for (i, (filled, ok)): (u32, (Mask, bool)) in 0..N {
            let pos = if shared && i == 0 { N } else { start + i };
            let lane = rotate(head, i);
            let live = i < occupied && !waiting[pos+:u1];
            let matches = mux_onehot::mux_onehot(lane, state.mem) == words[pos];
            (if live { filled | lane } else { filled }, ok && (!live || matches))
        }((0, ok && ring));
        ok && (!BYPASS || (state.mem_valid == filled && state.delay.valid == pending))
    }
}
