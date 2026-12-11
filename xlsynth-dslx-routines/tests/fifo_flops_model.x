// SPDX-License-Identifier: Apache-2.0

import fifo_flops;

/// The model keeps the oldest word at index zero. Relate every live word to
/// its physical slot so induction includes words hidden behind a stalled head.
pub fn represents_queue<D: u32, W: u32, R: u32, REGISTER_POP: bool>
    (state: fifo_flops::State<D, W, R, REGISTER_POP>, count: u32, words: bits[W][D], staged: bool)
    -> bool {
    let ctrl = state.ctrl;
    let stage = ctrl.stage;
    let prefix = staged as u32;
    let head_matches = !REGISTER_POP ||
                       (stage.output_reg.valid == staged && stage.pop_empty == !staged &&
                       (stage.staged_items as u32) == prefix &&
                       (!staged || stage.output_reg.data == words[0]));

    // Only the suffix after the optional pop register is in the ring.
    let unread = count - prefix;
    let rd = ctrl.rd_addr as u32;
    let wr = ctrl.wr_addr as u32;
    let tail = rd + unread;
    let tail = if tail >= R { tail - R } else { tail };
    let controls = rd < R && wr == tail && unread <= R && count <= D &&
                   (ctrl.items as u32) == count && (ctrl.slots as u32) == D - count &&
                   ctrl.empty == (count == 0) && ctrl.full == (count == D);
    let head = if rd < R { rd } else { 0 };
    for (i, ok): (u32, bool) in 0..R {
        let addr = head + i;
        let addr = if addr >= R { addr - R } else { addr };
        let pos = if staged && i + 1 < D { i + 1 } else { i };
        ok && (i >= unread || words[pos] == state.mem[addr])
    }(controls && head_matches)
}
