// SPDX-License-Identifier: Apache-2.0
import dims;
struct Settings { Flag: u32 }
const CFG = Settings { Flag: u32:1 };
pub struct Alias<Flag: u32, S: dims::Flag> { payload: uN[Flag] }
pub struct Projection<Flag: u32, S: uN[CFG.Flag]> { payload: uN[Flag] }
pub struct Dependent<W: u32, S: uN[dims::W * W]> { payload: uN[W] }
