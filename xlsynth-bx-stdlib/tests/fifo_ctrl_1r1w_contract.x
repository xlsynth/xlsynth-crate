// SPDX-License-Identifier: Apache-2.0

import fifo_ctrl_1r1w as fifo;

/// Send one word into an empty FIFO. The first read must see the preceding
/// write, and the first valid pop must occur at the promised latency.
fn first_pop<L: u32, B: bool, R: bool>(word: u2, idle: u2, ready: bool) -> bool {
    type State = fifo::State<5, 2, 5, L, R>;
    const DELAY = (if B { 0 } else { 1 + L }) + (R as u32);
    let init = fifo::reset_control(zero!<State>());
    let (_, ok) = for (t, (state, ok)): (u32, (State, bool)) in 0..DELAY + 1 {
        let response = !B && t == 1 + L;
        let (ports, next) = fifo::transfer<5, 2, 5, L, B, R>(
            state, t == 0, if t == 0 { word } else { idle }, ready, response,
            if response { word } else { idle });
        let write = t == 0 && (!B || (L == 0 && !R && !ready));
        let ram = ports.ram_wr_valid == write && (!write || ports.ram_wr_data == word) &&
                  ports.ram_rd_addr_valid == (!B && t == 1);
        (
            next,
            ok && ram && ports.push_ready && ports.pop_valid == (t == DELAY) &&
            (!ports.pop_valid || ports.pop_data == word),
        )
    }((init, true));
    ok
}

fn timing<L: u32>(word: u2, idle: u2, ready: bool) -> bool {
    first_pop<L, false, false>(word, idle, ready) && first_pop<L, true, false>(word, idle, ready) &&
    first_pop<L, false, true>(word, idle, ready) && first_pop<L, true, true>(word, idle, ready)
}

#[quickcheck(exhaustive)]
fn qc_first_pop(word: u2, idle: u2, ready: bool) -> bool {
    timing<0>(word, idle, ready) && timing<1>(word, idle, ready) && timing<2>(word, idle, ready)
}

/// Reset changes after-state control, leaving interface projections and
/// payload enables intact. Compare idle data substitutions even across reset.
fn controls<L: u32, B: bool, R: bool>
    (state: fifo::State<5, 8, 6, L, R>, push: bool, word: u8, ready: bool, response: bool, data: u8,
     idle_push: u8, idle_ram: u8) -> bool {
    let (ports, next) = fifo::transfer<5, 8, 6, L, B, R>(state, push, word, ready, response, data);
    let reset = fifo::reset_control(next);
    let stage_ok = if L == 0 && !R {
        next.stage == state.stage && reset.stage == next.stage
    } else {
        reset.stage.pop_empty && reset.stage.staged_items == 0 && next.stage.mem == reset.stage.mem &&
        next.stage.delay.data == reset.stage.delay.data &&
        next.stage.output_reg.data == reset.stage.output_reg.data
    };
    let flush = reset.rd_addr == 0 && reset.wr_addr == 0 && reset.items == 0 && reset.slots == 5 &&
                reset.empty && !reset.full && stage_ok;
    // A direct asynchronous read uses its address-valid as the data guard.
    let has_data = if L == 0 && !R { ports.ram_rd_addr_valid } else { response };
    let (other, after) = fifo::transfer<5, 8, 6, L, B, R>(
        state, push, if push { word } else { idle_push }, ready, response,
        if has_data { data } else { idle_ram });
    let observed = fifo::Output<5, 8, 6> {
        pop_data: if other.pop_valid { other.pop_data } else { ports.pop_data },
        ram_wr_data: if other.ram_wr_valid { other.ram_wr_data } else { ports.ram_wr_data },
        ..other
    };
    flush && next == after && ports == observed
}

#[quickcheck]
fn qc_direct
    (state: fifo::State<5, 8, 6, 0, false>, push: bool, word: u8, ready: bool, response: bool,
     data: u8, idle_push: u8, idle_ram: u8) -> bool {
    controls<0, false, false>(state, push, word, ready, response, data, idle_push, idle_ram) &&
    controls<0, true, false>(state, push, word, ready, response, data, idle_push, idle_ram)
}

#[quickcheck]
fn qc_single
    (state: fifo::State<5, 8, 6, 1, true>, push: bool, word: u8, ready: bool, response: bool,
     data: u8, idle_push: u8, idle_ram: u8) -> bool {
    controls<1, false, true>(state, push, word, ready, response, data, idle_push, idle_ram) &&
    controls<1, true, true>(state, push, word, ready, response, data, idle_push, idle_ram)
}

#[quickcheck]
fn qc_ring
    (state: fifo::State<5, 8, 6, 2, false>, push: bool, word: u8, ready: bool, response: bool,
     data: u8, idle_push: u8, idle_ram: u8) -> bool {
    controls<2, false, false>(state, push, word, ready, response, data, idle_push, idle_ram) &&
    controls<2, true, false>(state, push, word, ready, response, data, idle_push, idle_ram)
}
