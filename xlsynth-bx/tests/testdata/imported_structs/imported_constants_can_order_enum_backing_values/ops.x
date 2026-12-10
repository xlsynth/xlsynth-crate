// SPDX-License-Identifier: Apache-2.0

pub enum Mode : u2 { A = 0, B = 1 }
pub fn before(a:Mode, b:Mode)->bool { (a as u2) < (b as u2) }
