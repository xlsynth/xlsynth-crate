// SPDX-License-Identifier: Apache-2.0

//! Interprets Cranelift's ISLE instruction specifications as solver terms
//! for the CLIF executor. Requirements must hold statically so they cannot
//! narrow the set of inputs covered by the proof.

use std::collections::HashMap;
use std::sync::LazyLock;

use cranelift_isle::ast::{Def, Spec, SpecExpr as Expr, SpecOp as Op};
use cranelift_isle::{lexer::Lexer, parser};
use xlsynth_prover::solver::{BitVec, Solver};

static SPECS: LazyLock<HashMap<String, Spec>> = LazyLock::new(|| {
    let lexer = Lexer::new(0, include_str!(env!("CRANELIFT_INST_SPECS")))
        .expect("invalid Cranelift ISLE source");
    let mut specs = HashMap::new();
    for def in parser::parse(lexer).expect("invalid Cranelift ISLE specs") {
        if let Def::Spec(spec) = def {
            assert!(specs.insert(spec.term.0.clone(), spec).is_none());
        }
    }
    specs
});

/// Bindings of one scalar instruction to the parameters of its ISLE spec.
struct Env<'a, T> {
    spec: &'a Spec,
    args: &'a [BitVec<T>],
    cond: Option<String>,
    width: usize,
}

impl<T: Clone> Env<'_, T> {
    fn arg(&self, name: &str) -> Option<&BitVec<T>> {
        // For icmp the first formal parameter is the static IntCC.
        let params = &self.spec.args[usize::from(self.cond.is_some())..];
        self.args
            .get(params.iter().position(|param| param.0 == name)?)
    }

    /// ISLE integers here are static widths, never input values.
    fn integer(&self, expr: &Expr) -> Option<usize> {
        match expr {
            Expr::ConstInt { val, .. } => usize::try_from(*val).ok(),
            Expr::Op {
                op: Op::WidthOf,
                args,
                ..
            } => {
                let [Expr::Var { var, .. }] = args.as_slice() else {
                    return None;
                };
                Some(if var.0 == "result" {
                    self.width
                } else {
                    self.arg(&var.0)?.get_width()
                })
            }
            _ => None,
        }
    }

    fn static_eq(&self, lhs: &Expr, rhs: &Expr) -> Option<bool> {
        match (lhs, rhs) {
            (Expr::Var { var, .. }, Expr::Enum { name }) if var.0 == "c" => {
                Some(self.cond.as_ref()? == &name.0)
            }
            _ => Some(self.integer(lhs)? == self.integer(rhs)?),
        }
    }

    /// Discharge requires statically, never as assumptions on symbolic inputs.
    fn holds(&self, expr: &Expr) -> Option<bool> {
        let Expr::Op { op, args, .. } = expr else {
            return None;
        };
        match (op, args.as_slice()) {
            (Op::Eq, [x, y]) => self.static_eq(x, y),
            (Op::Or, terms) => terms
                .iter()
                .try_fold(false, |acc, t| Some(self.holds(t)? || acc)),
            _ => None,
        }
    }

    /// Interpret a supported result expression. Booleans use one-bit vectors.
    fn bits<S: Solver<Term = T>>(&self, s: &mut S, expr: &Expr) -> Option<BitVec<T>> {
        let (op, args) = match expr {
            Expr::Var { var, .. } => return self.arg(&var.0).cloned(),
            Expr::ConstBitVec { val, width, .. } if (1..=64).contains(width) => {
                return Some(s.numerical(*width as usize, *val as u64));
            }
            Expr::Op { op, args, .. } => (op, args.as_slice()),
            _ => return None,
        };
        Some(match (op, args) {
            (Op::Switch, [selector, cases @ ..]) => {
                for case in cases {
                    let Expr::Pair { l, r } = case else {
                        return None;
                    };
                    if self.static_eq(selector, l)? {
                        return self.bits(s, r);
                    }
                }
                return None;
            }
            (Op::If, [c, x, y]) => {
                let c = self.bits(s, c)?;
                let x = self.bits(s, x)?;
                let y = self.bits(s, y)?;
                s.ite(&c, &x, &y)
            }
            (Op::Int2BV, [n, x]) => s.numerical(self.integer(n)?, self.integer(x)? as u64),
            (Op::ZeroExt | Op::SignExt | Op::ConvTo, [n, x]) => {
                let n = self.integer(n)?;
                let x = self.bits(s, x)?;
                if *op != Op::ConvTo && n < x.get_width() {
                    return None;
                }
                s.fit_width(&x, n, *op == Op::SignExt)
            }
            (_, [x]) => {
                let x = self.bits(s, x)?;
                match op {
                    Op::Not | Op::BVNot => s.not(&x),
                    Op::BVNeg => s.neg(&x),
                    Op::Rev => s.reverse(&x),
                    Op::Clz => {
                        let width = x.get_width();
                        // Zero has width leading zeros. Scan from low to high
                        // so the highest set bit determines the final count.
                        let mut count = s.numerical(width, width as u64);
                        for i in 0..width {
                            let bit = s.slice(&x, i, 1);
                            let leading = s.numerical(width, (width - 1 - i) as u64);
                            count = s.ite(&bit, &leading, &count);
                        }
                        count
                    }
                    Op::Popcnt => {
                        let width = x.get_width();
                        let mut count = s.zero(width);
                        for i in 0..width {
                            let bit = s.slice(&x, i, 1);
                            let bit = s.zero_extend_to(&bit, width);
                            count = s.add(&count, &bit);
                        }
                        count
                    }
                    _ => return None,
                }
            }
            (_, [x, y]) => {
                let x = self.bits(s, x)?;
                let y = self.bits(s, y)?;
                match op {
                    Op::Eq => s.eq(&x, &y),
                    Op::BVSlt => s.slt(&x, &y),
                    Op::BVSle => s.sle(&x, &y),
                    Op::BVSgt => s.sgt(&x, &y),
                    Op::BVSge => s.sge(&x, &y),
                    Op::BVUlt => s.ult(&x, &y),
                    Op::BVUle => s.ule(&x, &y),
                    Op::BVUgt => s.ugt(&x, &y),
                    Op::BVUge => s.uge(&x, &y),
                    Op::BVAdd => s.add(&x, &y),
                    Op::BVSub => s.sub(&x, &y),
                    Op::BVMul => s.mul(&x, &y),
                    Op::BVAnd => s.and(&x, &y),
                    Op::BVOr => s.or(&x, &y),
                    Op::BVXor => s.xor(&x, &y),
                    Op::BVShl => s.shl(&x, &y),
                    Op::BVLshr => s.lshr(&x, &y),
                    Op::BVAshr => s.ashr(&x, &y),
                    _ => return None,
                }
            }
            _ => return None,
        })
    }
}

/// Extracts the single functional result shared by both instruction checks.
fn result_expr(spec: &Spec) -> Option<&Expr> {
    let [
        Expr::Op {
            op: Op::Eq, args, ..
        },
    ] = spec.provides.as_slice()
    else {
        return None;
    };
    let [Expr::Var { var, .. }, value] = args.as_slice() else {
        return None;
    };
    if var.0 != "result" {
        return None;
    }
    Some(value)
}

/// Every result bit of such a spec is the same Boolean function of the
/// operand bits at that position. Translation checks the requirements.
pub(super) fn is_pointwise(term: &str) -> bool {
    fn bitwise(expr: &Expr) -> bool {
        match expr {
            Expr::Var { .. } => true,
            Expr::Op {
                op: Op::BVAnd | Op::BVOr | Op::BVXor | Op::BVNot,
                args,
                ..
            } => args.iter().all(bitwise),
            _ => false,
        }
    }
    SPECS.get(term).and_then(result_expr).is_some_and(bitwise)
}

/// Binds a scalar spec's arguments and evaluates its result, or rejects the
/// spec if its requirements or expression are outside the supported subset.
pub(super) fn translate<S: Solver>(
    s: &mut S,
    term: &str,
    cond: Option<String>,
    width: usize,
    args: &[BitVec<S::Term>],
) -> Option<BitVec<S::Term>> {
    // ISLE binary instantiations (including shifts) have equal input widths.
    if let [x, y] = args
        && x.get_width() != y.get_width()
    {
        return None;
    }
    let spec = SPECS.get(term)?;
    if args.len() + usize::from(cond.is_some()) != spec.args.len() {
        return None;
    }
    let env = Env {
        spec,
        args,
        cond,
        width,
    };
    for pred in &spec.requires {
        if !env.holds(pred)? {
            return None;
        }
    }
    let result = env.bits(s, result_expr(spec)?)?;
    (result.get_width() == width).then_some(result)
}
