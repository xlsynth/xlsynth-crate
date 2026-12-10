// SPDX-License-Identifier: Apache-2.0

//! Project only the bits consumed by an invocation or an edge write.
use xlsynth_pir::ir::{Binop, NaryOp, NodePayload, Type, Unop};

use super::{Block, Expr, NodeRef};

/// Output words are least-significant first. Partial last words have zero
/// padding.
pub(super) fn words(block: &Block, n: NodeRef, slots: &[Option<usize>]) -> Option<Vec<Expr>> {
    let mut graph = Graph {
        block,
        slots,
        remaining: 1 << 18,
    };
    let width = graph.width(n)?;
    (0..width)
        .step_by(64)
        .map(|i| graph.slice(n, i, (width - i).min(64), 0))
        .collect()
}

/// Bound expression expansion for callers whose wiring is a shared DAG.
struct Graph<'a> {
    block: &'a Block,
    slots: &'a [Option<usize>],
    remaining: usize,
}

impl Graph<'_> {
    fn width(&self, n: NodeRef) -> Option<usize> {
        match self.block.get_node(n).ty {
            Type::Bits(width) if width > 0 => Some(width),
            _ => None,
        }
    }

    /// Return the requested interval in the low bits of one u64.
    fn slice(&mut self, n: NodeRef, start: usize, width: usize, depth: usize) -> Option<Expr> {
        let end = start.checked_add(width)?;
        let full = self.width(n)?;
        if depth >= 128 || width == 0 || width > 64 || end > full {
            return None;
        }
        self.remaining = self.remaining.checked_sub(1)?;
        let next = depth + 1;
        let node = self.block.get_node(n);
        let value = match &node.payload {
            NodePayload::BitSlice {
                arg, start: base, ..
            } => self.slice(*arg, base + start, width, next)?,
            NodePayload::Unop(Unop::Identity, arg) => self.slice(*arg, start, width, next)?,
            NodePayload::Nary(NaryOp::Concat, args) => {
                let mut from = 0;
                let mut result = Expr::Constant(0);
                for &arg in args.iter().rev() {
                    let to = from + self.width(arg)?;
                    let lo = from.max(start);
                    let hi = to.min(end);
                    if lo < hi {
                        let field = self.slice(arg, lo - from, hi - lo, next)?;
                        result = join(result, field, lo - start);
                    }
                    if to >= end {
                        break;
                    }
                    from = to;
                }
                result
            }
            NodePayload::ZeroExt { arg, .. } | NodePayload::SignExt { arg, .. } => {
                let source = self.width(*arg)?;
                let keep = source.saturating_sub(start).min(width);
                let low = if keep == 0 {
                    Expr::Constant(0)
                } else {
                    self.slice(*arg, start, keep, next)?
                };
                if keep == width || matches!(node.payload, NodePayload::ZeroExt { .. }) {
                    low
                } else {
                    let bit = self.slice(*arg, source - 1, 1, next)?;
                    let fill = project(Expr::Neg(Box::new(bit)), 0, width - keep, 64);
                    join(low, fill, keep)
                }
            }
            NodePayload::Sel {
                selector,
                cases,
                default: None,
            } if cases.len() == 2 && self.width(*selector)? == 1 => {
                let pred = self.slice(*selector, 0, 1, next)?;
                let hi = self.slice(cases[1], start, width, next)?;
                let lo = self.slice(cases[0], start, width, next)?;
                Expr::Select(Box::new(pred), Box::new(hi), Box::new(lo))
            }
            NodePayload::Binop(Binop::Shrl, data, amount) if full <= 64 => {
                let x = self.slice(*data, 0, full, next)?;
                let y = self.slice(*amount, 0, self.width(*amount)?, next)?;
                project(
                    Expr::ShiftRight(Box::new(x), Box::new(y)),
                    start,
                    width,
                    full,
                )
            }
            NodePayload::Literal(_)
            | NodePayload::InputPort { .. }
            | NodePayload::RegisterRead { .. }
            | NodePayload::Invoke { .. }
            | NodePayload::ArrayIndex { .. } => {
                let aligned = start - start % 64;
                let available = (full - aligned).min(64);
                let keep = width.min(available - start % 64);
                let limb = self.limb(n, aligned / 64, next)?;
                let low = project(limb, start % 64, keep, available);
                if keep == width {
                    low
                } else {
                    let high = self.slice(n, start + keep, width - keep, next)?;
                    join(low, high, keep)
                }
            }
            _ => return None,
        };
        Some(value)
    }

    /// Memory addresses are provably in range when their width matches the
    /// depth.
    fn limb(&mut self, n: NodeRef, index: usize, depth: usize) -> Option<Expr> {
        match &self.block.get_node(n).payload {
            NodePayload::Literal(v) => Some(Expr::Constant(*v.as_bits().ok()?.limbs().get(index)?)),
            NodePayload::ArrayIndex { array, indices, .. } => {
                let &[addr] = indices.as_slice() else {
                    return None;
                };
                let memory = self.block.get_node(*array);
                let Type::Array(data) = &memory.ty else {
                    return None;
                };
                let addr_width = self.width(addr)?;
                if !matches!(memory.payload, NodePayload::RegisterRead { .. })
                    || !data.element_count.is_power_of_two()
                    || data.element_count.trailing_zeros() as usize != addr_width
                {
                    return None;
                }
                let stride = self.width(n)?.div_ceil(64);
                let base = self.slots[array.index]?;
                let address = self.slice(addr, 0, addr_width, depth)?;
                Some(Expr::Memory(base + index, stride, Box::new(address)))
            }
            _ => Some(Expr::Word(self.slots[n.index]? + index)),
        }
    }
}

fn project(value: Expr, start: usize, width: usize, available: usize) -> Expr {
    let mask = u64::MAX >> (64 - width);
    if let Expr::Constant(n) = value {
        return Expr::Constant((n >> start) & mask);
    }
    let shifted = if start == 0 {
        value
    } else {
        Expr::Shr(Box::new(value), start)
    };
    if start + width == available {
        shifted
    } else {
        Expr::And(Box::new(shifted), mask)
    }
}

fn join(low: Expr, high: Expr, shift: usize) -> Expr {
    let high = match high {
        Expr::Constant(0) => return low,
        Expr::Constant(n) => Expr::Constant(n << shift),
        arg if shift == 0 => arg,
        arg => Expr::Shl(Box::new(arg), shift),
    };
    match (low, high) {
        (Expr::Constant(0), n) => n,
        (Expr::Constant(a), Expr::Constant(b)) => Expr::Constant(a | b),
        (a, b) => Expr::Or(Box::new(a), Box::new(b)),
    }
}
