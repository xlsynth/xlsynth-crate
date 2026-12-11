// SPDX-License-Identifier: Apache-2.0
import stitch;
type Bank = stitch::Enable<u4>;
type Decoded = (bool, Bank, Bank);
fn pipe_cycle0(mul_op: bool, x: u4, y: u4) -> Decoded {
    (mul_op, Bank { enabled: !mul_op, data: x + y },
             Bank { enabled: mul_op, data: x * y })
}
fn pipe_cycle1(d: Decoded) -> Decoded { d }
fn pipe_cycle2(d: Decoded) -> u4 { if d.0 { d.2.data } else { d.1.data } }
