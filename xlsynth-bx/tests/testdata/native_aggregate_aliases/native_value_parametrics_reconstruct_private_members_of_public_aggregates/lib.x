// SPDX-License-Identifier: Apache-2.0

struct Hidden { x:u8 }
struct Inner { x:u8 }
pub struct Wrapper { inner:Inner }
enum Mode:u2 { Off=0, On=1, Full=3 }
pub type BXConstexprType0 = u3;
pub type Pair = (Hidden,u8);
pub type Modes = Mode[2];
pub type Wrapped = (Wrapper,u8);
type Binding = (Hidden,u8);
pub const PAIR = (Hidden { x:u8:19 },u8:7);
pub const MODES = [Mode::On, Mode::Full];
pub const WRAPPED = (Wrapper { inner:Inner { x:u8:19 } }, u8:11);
pub fn first<P:Pair>(x:u8)->u8 { P.0.x + P.1 + x }
pub fn other<P:Binding>(x:u8)->u8 { P.0.x + P.1 + x }
pub fn modes<M:Modes>(x:u8)->u8 { (M[0] as u8) + (M[1] as u8) + x }
pub fn nested<P:Wrapped>(x:u8)->u8 { P.0.inner.x + P.1 + x }
