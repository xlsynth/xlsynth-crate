// SPDX-License-Identifier: Apache-2.0
fn pipe_cycle0(x: u2, y: u2) -> u2 { x + y }
fn pipe_cycle1(sum: u2) -> u2 { sum ^ u2:3 }
