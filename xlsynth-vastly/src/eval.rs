// SPDX-License-Identifier: Apache-2.0

//! Evaluates ordinary and source-spanned SystemVerilog expressions on an
//! explicit work stack so operator nesting does not consume Rust call frames.

use std::collections::BTreeMap;

use crate::Env;
use crate::Error;
use crate::EvalResult;
use crate::Result;
use crate::Signedness;
use crate::Value4;
use crate::ast::BinaryOp;
use crate::ast::Expr;
use crate::ast::UnaryOp;
use crate::ast_spanned::{SpannedExpr, SpannedExprKind};
use crate::combo_eval::{EvalScope, FunctionCoverage};
use crate::compiled_module::CompiledFunction;
use crate::packed::PACKED_SELECT;
use crate::parser::parse_expr;
use crate::sv_ast::Span;
use crate::value::LogicBit;
use crate::value::RelOp;

pub fn eval_expr(expr: &str, env: &Env) -> Result<EvalResult> {
    let ast = parse_expr(expr)?;
    let value = eval_ast(&ast, env, None)?;
    Ok(EvalResult { value })
}

pub trait EvalObserver {
    fn on_ternary(&mut self, context_span: Option<Span>, expr: &Expr, cond: &Value4);
}

fn merged_signedness(lhs: Signedness, rhs: Signedness) -> Signedness {
    if lhs == Signedness::Signed && rhs == Signedness::Signed {
        Signedness::Signed
    } else {
        Signedness::Unsigned
    }
}

fn operand_with_own_sign_ctx(
    v: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> Value4 {
    let signedness = expected_signedness.unwrap_or(v.signedness);
    let width = expected_width.unwrap_or(v.width).max(v.width);
    v.into_width_and_signedness(width, signedness)
}

fn replication_count_to_u32(v: &Value4) -> Result<u32> {
    if v.has_unknown() {
        return Err(Error::Parse(
            "replication count must be a non-negative known constant expression".to_string(),
        ));
    }
    if v.signedness == Signedness::Signed && v.msb() == LogicBit::One {
        return Err(Error::Parse(
            "replication count must be non-negative".to_string(),
        ));
    }
    v.to_u32_if_known()
        .ok_or_else(|| Error::Parse("replication count exceeds supported width".to_string()))
}

/// Unlike a single index, saturating either endpoint changes the slice width.
pub(crate) fn slice_bounds(msb: &Value4, lsb: &Value4) -> Result<Option<(u32, u32)>> {
    if msb.has_unknown() || lsb.has_unknown() {
        return Ok(None);
    }
    match (msb.to_u32_if_known(), lsb.to_u32_if_known()) {
        (Some(hi), Some(lo)) if hi != u32::MAX || lo != 0 => Ok(Some((hi, lo))),
        _ => Err(Error::Parse("slice bounds exceed supported width".into())),
    }
}

fn operand_with_merged_sign_ctx(
    lhs: Value4,
    rhs: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> (Value4, Value4) {
    let width = expected_width.unwrap_or(0).max(lhs.width.max(rhs.width));
    let signedness =
        expected_signedness.unwrap_or_else(|| merged_signedness(lhs.signedness, rhs.signedness));
    let lhs = lhs.into_width_and_signedness(width, signedness);
    let rhs = rhs.into_width_and_signedness(width, signedness);
    (lhs, rhs)
}

/// Logical negation and reductions have self-determined operands.
fn unary_takes_context(op: UnaryOp) -> bool {
    match op {
        UnaryOp::BitNot | UnaryOp::UnaryPlus | UnaryOp::UnaryMinus => true,
        UnaryOp::LogicalNot
        | UnaryOp::ReduceAnd
        | UnaryOp::ReduceNand
        | UnaryOp::ReduceOr
        | UnaryOp::ReduceNor
        | UnaryOp::ReduceXor
        | UnaryOp::ReduceXnor => false,
    }
}

/// Comparison and logical operands are independent of the result context.
fn binary_takes_context(op: BinaryOp) -> bool {
    !matches!(
        op,
        BinaryOp::LogicalAnd
            | BinaryOp::LogicalOr
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::Eq
            | BinaryOp::Neq
            | BinaryOp::CaseEq
            | BinaryOp::CaseNeq
    )
}

fn eval_unary_op(
    op: UnaryOp,
    v: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> Value4 {
    match op {
        UnaryOp::LogicalNot => v.logical_not(),
        UnaryOp::BitNot => {
            operand_with_own_sign_ctx(v, expected_width, expected_signedness).bitwise_not()
        }
        UnaryOp::UnaryPlus => operand_with_own_sign_ctx(v, expected_width, expected_signedness),
        UnaryOp::UnaryMinus => {
            operand_with_own_sign_ctx(v, expected_width, expected_signedness).unary_minus()
        }
        UnaryOp::ReduceAnd => v.reduce_and(),
        UnaryOp::ReduceNand => v.reduce_and().logical_not(),
        UnaryOp::ReduceOr => v.reduce_or(),
        UnaryOp::ReduceNor => v.reduce_or().logical_not(),
        UnaryOp::ReduceXor => v.reduce_xor(),
        UnaryOp::ReduceXnor => v.reduce_xor().logical_not(),
    }
}

/// A decisive logical LHS suppresses calls and coverage on its RHS.
fn short_circuit(op: BinaryOp, lhs: &Value4) -> Option<Value4> {
    let bit = match op {
        BinaryOp::LogicalAnd if lhs.to_bool4() == LogicBit::Zero => LogicBit::Zero,
        BinaryOp::LogicalOr if lhs.to_bool4() == LogicBit::One => LogicBit::One,
        _ => return None,
    };
    Some(Value4::new(1, Signedness::Unsigned, vec![bit]))
}

fn eval_binary_op(
    op: BinaryOp,
    lhs: Value4,
    rhs: Value4,
    expected_width: Option<u32>,
    expected_signedness: Option<Signedness>,
) -> Value4 {
    // Comparisons share an operand type even though their result is one
    // bit. Logical operands and shift amounts are self-determined.
    let (lhs, rhs) = match op {
        BinaryOp::LogicalAnd
        | BinaryOp::LogicalOr
        | BinaryOp::Shl
        | BinaryOp::Shr
        | BinaryOp::Sshr => (lhs, rhs),
        _ => operand_with_merged_sign_ctx(lhs, rhs, expected_width, expected_signedness),
    };
    match op {
        BinaryOp::Add => lhs.add(&rhs),
        BinaryOp::Sub => lhs.sub(&rhs),
        BinaryOp::Mul => lhs.mul(&rhs),
        BinaryOp::Div => lhs.div(&rhs),
        BinaryOp::Mod => lhs.modu(&rhs),
        BinaryOp::Shl => {
            operand_with_own_sign_ctx(lhs, expected_width, expected_signedness).shl(&rhs)
        }
        BinaryOp::Shr => {
            operand_with_own_sign_ctx(lhs, expected_width, expected_signedness).shr(&rhs)
        }
        BinaryOp::Sshr => {
            operand_with_own_sign_ctx(lhs, expected_width, expected_signedness).sshr(&rhs)
        }
        BinaryOp::BitAnd => lhs.bitwise_and(&rhs),
        BinaryOp::BitOr => lhs.bitwise_or(&rhs),
        BinaryOp::BitXor => lhs.bitwise_xor(&rhs),
        BinaryOp::LogicalAnd => lhs.logical_and(&rhs),
        BinaryOp::LogicalOr => lhs.logical_or(&rhs),
        BinaryOp::Lt => lhs.cmp_rel(&rhs, RelOp::Lt),
        BinaryOp::Le => lhs.cmp_rel(&rhs, RelOp::Le),
        BinaryOp::Gt => lhs.cmp_rel(&rhs, RelOp::Gt),
        BinaryOp::Ge => lhs.cmp_rel(&rhs, RelOp::Ge),
        BinaryOp::Eq => lhs.eq_logical(&rhs),
        BinaryOp::Neq => lhs.neq_logical(&rhs),
        BinaryOp::CaseEq => lhs.eq_case(&rhs),
        BinaryOp::CaseNeq => lhs.neq_case(&rhs),
    }
}

/// Evaluate a standalone expression with no user-defined functions.
pub(crate) fn eval_ast(expr: &Expr, env: &Env, expected_width: Option<u32>) -> Result<Value4> {
    EvalScope::standalone(env).eval(expr, expected_width, None)
}

/// A borrowed view lets the evaluator use the same instructions for the
/// ordinary AST and the AST that retains source locations for coverage.
enum Node<'a, E> {
    Ident(&'a str),
    Literal(&'a Value4),
    Fill(LogicBit),
    Call(&'a str, &'a [E]),
    Concat(&'a [E]),
    Replicate {
        count: &'a E,
        expr: &'a E,
    },
    Cast {
        width: &'a E,
        expr: &'a E,
    },
    Index {
        expr: &'a E,
        index: &'a E,
    },
    Slice {
        expr: &'a E,
        msb: &'a E,
        lsb: &'a E,
    },
    IndexedSlice {
        expr: &'a E,
        base: &'a E,
        width: &'a E,
        upward: bool,
    },
    Unary(UnaryOp, &'a E),
    Binary(BinaryOp, &'a E, &'a E),
    Ternary {
        cond: &'a E,
        t: &'a E,
        f: &'a E,
    },
}

/// Both ASTs have the same variants and store children of their own type.
trait Expression: Sized {
    fn node(&self) -> Node<'_, Self>;
    fn span(&self) -> Option<Span>;
}

macro_rules! node_view {
    ($kind:ident, $node:expr) => {
        match $node {
            $kind::Ident(name) => Node::Ident(name),
            $kind::Literal(v) | $kind::UnsizedNumber(v) => Node::Literal(v),
            $kind::UnbasedUnsized(bit) => Node::Fill(*bit),
            $kind::Call { name, args } => Node::Call(name, args),
            $kind::Concat(parts) => Node::Concat(parts),
            $kind::Replicate { count, expr } => Node::Replicate { count, expr },
            $kind::Cast { width, expr } => Node::Cast { width, expr },
            $kind::Index { expr, index } => Node::Index { expr, index },
            $kind::Slice { expr, msb, lsb } => Node::Slice { expr, msb, lsb },
            $kind::IndexedSlice {
                expr,
                base,
                width,
                upward,
            } => Node::IndexedSlice {
                expr,
                base,
                width,
                upward: *upward,
            },
            $kind::Unary { op, expr } => Node::Unary(*op, expr),
            $kind::Binary { op, lhs, rhs } => Node::Binary(*op, lhs, rhs),
            $kind::Ternary { cond, t, f } => Node::Ternary { cond, t, f },
        }
    };
}

impl Expression for Expr {
    fn node(&self) -> Node<'_, Self> {
        node_view!(Expr, self)
    }

    fn span(&self) -> Option<Span> {
        None
    }
}

impl Expression for SpannedExpr {
    fn node(&self) -> Node<'_, Self> {
        node_view!(SpannedExprKind, &self.kind)
    }

    fn span(&self) -> Option<Span> {
        Some(self.span)
    }
}

/// Width and signedness suffice for sizing. A type probe never constructs
/// a dummy value or uses one to make a branch decision.
struct ExprType {
    width: u32,
    sign: Signedness,
}

impl ExprType {
    fn of(value: &Value4) -> Self {
        Self {
            width: value.width,
            sign: value.signedness,
        }
    }

    fn unsigned(width: u32) -> Self {
        Self {
            width,
            sign: Signedness::Unsigned,
        }
    }
}

fn sign_cast<'a, E>(name: &str, args: &'a [E]) -> Result<(&'a E, Signedness)> {
    let [arg] = args else {
        return Err(Error::Parse(format!(
            "builtin cast `{name}` expects 1 argument, got {}",
            args.len()
        )));
    };
    let sign = if name == "$signed" {
        Signedness::Signed
    } else {
        Signedness::Unsigned
    };
    Ok((arg, sign))
}

/// Computing a constant dimension during sizing must not record coverage.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Execute,
    Constant,
}

/// An assignment supplies a width. A common operand type supplies both a
/// width and a sign, which propagate through context-dependent operators.
#[derive(Clone, Copy)]
struct Context {
    width: Option<u32>,
    sign: Option<Signedness>,
    mode: Mode,
}

impl Context {
    fn independent(self) -> Self {
        Self {
            width: None,
            sign: None,
            ..self
        }
    }

    const CONSTANT: Self = Self {
        width: None,
        sign: None,
        mode: Mode::Constant,
    };
}

/// Combine operand types after their dimensions have been evaluated.
enum TypeOp {
    Sign(Signedness),
    Common,
    Concat(usize),
    Repeat,
    Cast,
    Slice,
    IndexedSlice,
}

/// Pending operations on a single expression. Each Eval leaves one value
/// on the operand stack. Only a function body opens a new evaluator.
enum Work<'a, E> {
    Eval(&'a E, Context),
    Resolve(&'a E, Context),
    CaseSelector(&'a E, u32),
    Probe(&'a E),
    FinishType(TypeOp),
    Dimension(&'a E, Context),
    SaveDimension(&'a E),
    Unary(UnaryOp, Context),
    Binary(BinaryOp, Context),
    LogicalRhs(BinaryOp, &'a E, Context),
    Select(&'a E, Context),
    Coerce(Context),
    Merge(Context),
    Call(&'a CompiledFunction, Mode),
    Sign(Signedness),
    Concat(usize),
    RepeatCount(&'a E, Context),
    Repeat(u32),
    CastWidth(&'a E, Context),
    Resize(u32),
    Index(u32),
    Slice(Option<u32>),
    IndexedSlice(bool),
}

/// The pending operations and operands belong to one lexical scope. The
/// work stack is LIFO, so schedule children in reverse source order.
struct Evaluator<'a, E> {
    scope: EvalScope<'a>,
    work: Vec<Work<'a, E>>,
    values: Vec<Value4>,
    types: Vec<ExprType>,
    // Dimensions are self-determined and the scope is immutable for this
    // evaluation. Key by AST identity to avoid comparing recursive trees.
    dimensions: BTreeMap<*const E, Value4>,
}

impl<'a, E: Expression> Evaluator<'a, E> {
    fn new(scope: EvalScope<'a>) -> Self {
        Self {
            scope,
            work: Vec::new(),
            values: Vec::new(),
            types: Vec::new(),
            dimensions: BTreeMap::new(),
        }
    }

    /// Evaluate from the root, suspending each operator while visiting its
    /// children. Type probes and actual arguments use the same work stack.
    fn run(
        expr: &'a E,
        scope: EvalScope<'a>,
        width: Option<u32>,
        coverage: Option<&mut FunctionCoverage<'_>>,
    ) -> Result<Value4> {
        // Port connections and simple assignments often consist of one
        // read. They need neither a work stack nor an operand stack.
        match expr.node() {
            Node::Ident(name) => return scope.read(name).cloned(),
            Node::Literal(v) => return Ok(v.clone()),
            _ => {
                // Schedule compound expressions and context-sized fills below.
            }
        }
        let ctx = Context {
            width,
            sign: None,
            mode: Mode::Execute,
        };
        let mut evaluator = Self::new(scope);
        evaluator.visit(expr, ctx)?;
        evaluator.finish(coverage)
    }

    /// Execute the pending work for one expression in its lexical scope.
    fn finish(mut self, mut coverage: Option<&mut FunctionCoverage<'_>>) -> Result<Value4> {
        while let Some(work) = self.work.pop() {
            self.step(work, coverage.as_deref_mut())?;
        }
        debug_assert!(self.types.is_empty());
        debug_assert_eq!(self.values.len(), 1);
        Ok(self.pop())
    }

    fn pop(&mut self) -> Value4 {
        self.values
            .pop()
            .expect("operand scheduled before its operator")
    }

    /// Schedule immediate operands, deferring lazy branches until the
    /// selector or left operand is available.
    fn visit(&mut self, expr: &'a E, ctx: Context) -> Result<()> {
        let independent = ctx.independent();
        match expr.node() {
            Node::Ident(name) => self.values.push(self.scope.read(name)?.clone()),
            Node::Literal(v) => self.values.push(v.clone()),
            Node::Fill(bit) => {
                let width = ctx.width.unwrap_or(1);
                self.values.push(Value4::new(
                    width,
                    Signedness::Unsigned,
                    vec![bit; width as usize],
                ));
            }
            Node::Call(name @ ("$signed" | "$unsigned"), args) => {
                let (arg, sign) = sign_cast(name, args)?;
                self.work.push(Work::Sign(sign));
                self.work.push(Work::Eval(arg, independent));
            }
            Node::Call(PACKED_SELECT, [expr, index, width]) => {
                self.work.push(Work::Index(packed_element_width(width)?));
                self.work.push(Work::Eval(index, independent));
                self.work.push(Work::Eval(expr, independent));
            }
            Node::Call(name, args) => {
                let f = self.scope.resolve(name, args.len())?;
                self.work.push(Work::Call(f, ctx.mode));
                for (arg, formal) in args.iter().zip(&f.args).rev() {
                    self.work.push(Work::Eval(
                        arg,
                        Context {
                            width: Some(formal.width),
                            ..independent
                        },
                    ));
                }
            }
            Node::Concat(parts) => {
                self.work.push(Work::Concat(parts.len()));
                for part in parts.iter().rev() {
                    self.work.push(Work::Eval(part, independent));
                }
            }
            Node::Replicate { count, expr } => {
                self.work.push(Work::RepeatCount(expr, independent));
                self.work.push(Work::Dimension(count, independent));
            }
            Node::Cast { width, expr } => {
                self.work.push(Work::CastWidth(expr, independent));
                self.work.push(Work::Dimension(width, independent));
            }
            Node::Index { expr, index } => {
                self.work.push(Work::Index(1));
                self.work.push(Work::Eval(index, independent));
                self.work.push(Work::Eval(expr, independent));
            }
            Node::Slice { expr, msb, lsb } => {
                self.work.push(Work::Slice(ctx.width));
                self.work.push(Work::Dimension(lsb, independent));
                self.work.push(Work::Dimension(msb, independent));
                self.work.push(Work::Eval(expr, independent));
            }
            Node::IndexedSlice {
                expr,
                base,
                width,
                upward,
            } => {
                self.work.push(Work::IndexedSlice(upward));
                self.work.push(Work::Dimension(width, independent));
                self.work.push(Work::Eval(base, independent));
                self.work.push(Work::Eval(expr, independent));
            }
            Node::Unary(op, arg) => {
                self.work.push(Work::Unary(op, ctx));
                self.work.push(Work::Eval(
                    arg,
                    if unary_takes_context(op) {
                        ctx
                    } else {
                        independent
                    },
                ));
            }
            Node::Binary(op @ (BinaryOp::LogicalAnd | BinaryOp::LogicalOr), a, b) => {
                self.work.push(Work::LogicalRhs(op, b, independent));
                self.work.push(Work::Eval(a, independent));
            }
            Node::Binary(op @ (BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sshr), a, b) => {
                self.work.push(Work::Binary(op, ctx));
                self.work.push(Work::Eval(b, independent));
                self.work.push(Work::Eval(a, ctx));
            }
            Node::Binary(op, a, b) => {
                let operands = if binary_takes_context(op) {
                    ctx
                } else {
                    independent
                };
                if operands.sign.is_none() && (takes_context(a) || takes_context(b)) {
                    self.resolve(expr, a, b, operands);
                } else {
                    self.binary(op, a, b, operands);
                }
            }
            Node::Ternary { cond, t, f } => {
                if ctx.sign.is_none() {
                    self.resolve(expr, t, f, ctx);
                } else {
                    self.work.push(Work::Select(expr, ctx));
                    self.work.push(Work::Eval(cond, independent));
                }
            }
        }
        Ok(())
    }

    /// Determine the common type once for a whole arithmetic or conditional
    /// tree (IEEE 1800-2023 §§11.6.1, 11.8.1–2). The value pass propagates
    /// that type down the tree without re-probing at each nested operator.
    fn resolve(&mut self, expr: &'a E, a: &'a E, b: &'a E, ctx: Context) {
        self.work.push(Work::Resolve(expr, ctx));
        self.work.push(Work::Probe(b));
        self.work.push(Work::Probe(a));
    }

    /// Walk only the operands that determine width and signedness. In
    /// particular, selectors and logical operands cannot affect the result
    /// type, and a call only needs its declared return type.
    fn probe(&mut self, expr: &'a E) -> Result<()> {
        let ty = match expr.node() {
            Node::Ident(name) => ExprType::of(self.scope.read(name)?),
            Node::Literal(v) => ExprType::of(v),
            Node::Fill(_) | Node::Index { .. } => ExprType::unsigned(1),
            Node::Call(PACKED_SELECT, [_, _, width]) => {
                ExprType::unsigned(packed_element_width(width)?)
            }
            Node::Call(name @ ("$signed" | "$unsigned"), args) => {
                let (arg, sign) = sign_cast(name, args)?;
                self.work.push(Work::FinishType(TypeOp::Sign(sign)));
                self.work.push(Work::Probe(arg));
                return Ok(());
            }
            Node::Call(name, args) => {
                let f = self.scope.resolve(name, args.len())?;
                ExprType {
                    width: f.ret_width,
                    sign: f.ret_signedness,
                }
            }
            Node::Unary(op, _) if !unary_takes_context(op) => ExprType::unsigned(1),
            Node::Binary(op, _, _) if !binary_takes_context(op) => ExprType::unsigned(1),
            Node::Unary(_, arg)
            | Node::Binary(BinaryOp::Shl | BinaryOp::Shr | BinaryOp::Sshr, arg, _) => {
                self.work.push(Work::Probe(arg));
                return Ok(());
            }
            Node::Binary(_, a, b) | Node::Ternary { t: a, f: b, .. } => {
                self.work.push(Work::FinishType(TypeOp::Common));
                self.work.push(Work::Probe(b));
                self.work.push(Work::Probe(a));
                return Ok(());
            }
            Node::Concat(parts) => {
                self.work
                    .push(Work::FinishType(TypeOp::Concat(parts.len())));
                for part in parts.iter().rev() {
                    self.work.push(Work::Probe(part));
                }
                return Ok(());
            }
            Node::Replicate { count, expr } => {
                self.work.push(Work::FinishType(TypeOp::Repeat));
                self.work.push(Work::Probe(expr));
                self.work.push(Work::Dimension(count, Context::CONSTANT));
                return Ok(());
            }
            Node::Cast { width, expr } => {
                self.work.push(Work::FinishType(TypeOp::Cast));
                self.work.push(Work::Probe(expr));
                self.work.push(Work::Dimension(width, Context::CONSTANT));
                return Ok(());
            }
            Node::Slice { msb, lsb, .. } => {
                self.work.push(Work::FinishType(TypeOp::Slice));
                self.work.push(Work::Dimension(lsb, Context::CONSTANT));
                self.work.push(Work::Dimension(msb, Context::CONSTANT));
                return Ok(());
            }
            Node::IndexedSlice { width, .. } => {
                self.work.push(Work::FinishType(TypeOp::IndexedSlice));
                self.work.push(Work::Dimension(width, Context::CONSTANT));
                return Ok(());
            }
        };
        self.types.push(ty);
        Ok(())
    }

    /// Only the dimension expressions produce values during a type probe.
    fn finish_type(&mut self, op: TypeOp) -> Result<()> {
        let ty = match op {
            TypeOp::Sign(sign) => ExprType {
                sign,
                ..self.pop_type()
            },
            TypeOp::Common => self.common_type(),
            TypeOp::Concat(count) => {
                let start = self.types.len() - count;
                let width = self
                    .types
                    .drain(start..)
                    .fold(0u32, |w, ty| w.saturating_add(ty.width));
                ExprType::unsigned(width)
            }
            TypeOp::Repeat => {
                let count = replication_count_to_u32(&self.pop())?;
                ExprType::unsigned(self.pop_type().width.saturating_mul(count))
            }
            TypeOp::Cast => ExprType {
                width: self.cast_width()?,
                ..self.pop_type()
            },
            TypeOp::Slice => {
                let lsb = self.pop();
                let msb = self.pop();
                let width = slice_bounds(&msb, &lsb)?
                    .map_or(1, |(hi, lo)| hi.checked_sub(lo).map_or(0, |n| n + 1));
                ExprType::unsigned(width)
            }
            TypeOp::IndexedSlice => ExprType::unsigned(self.indexed_slice_width()?),
        };
        self.types.push(ty);
        Ok(())
    }

    fn pop_type(&mut self) -> ExprType {
        self.types
            .pop()
            .expect("operand type scheduled before its operator")
    }

    fn common_type(&mut self) -> ExprType {
        let b = self.pop_type();
        let a = self.pop_type();
        ExprType {
            width: a.width.max(b.width),
            sign: merged_signedness(a.sign, b.sign),
        }
    }

    fn cast_width(&mut self) -> Result<u32> {
        self.pop()
            .to_u32_if_known()
            .ok_or_else(|| Error::Parse("cast width must be known".into()))
    }

    fn indexed_slice_width(&mut self) -> Result<u32> {
        self.pop()
            .to_u32_saturating_if_known()
            .ok_or_else(|| Error::Parse("indexed slice width is unknown (contains x/z)".into()))
    }

    fn binary(&mut self, op: BinaryOp, a: &'a E, b: &'a E, ctx: Context) {
        self.work.push(Work::Binary(op, ctx));
        self.work.push(Work::Eval(b, ctx));
        self.work.push(Work::Eval(a, ctx));
    }

    /// Known selectors run one branch. X and Z require a bitwise merge.
    fn select(&mut self, expr: &'a E, ctx: Context, coverage: Option<&mut FunctionCoverage<'_>>) {
        let Node::Ternary { t, f, .. } = expr.node() else {
            unreachable!("only conditionals schedule a branch decision");
        };
        let cond = self.pop();
        let bit = cond.to_bool4();
        if ctx.mode == Mode::Execute
            && let Some(hits) = coverage
            && let (Some(span), Some(yes), Some(no)) = (expr.span(), t.span(), f.span())
        {
            hits.cov
                .record_ternary_decision_with_spans(span.into(), yes.into(), no.into(), bit);
        }
        match bit {
            LogicBit::One | LogicBit::Zero => {
                self.work.push(Work::Coerce(ctx));
                self.work
                    .push(Work::Eval(if bit == LogicBit::One { t } else { f }, ctx));
            }
            LogicBit::X | LogicBit::Z => {
                self.values.push(cond);
                self.work.push(Work::Merge(ctx));
                self.work.push(Work::Eval(f, ctx));
                self.work.push(Work::Eval(t, ctx));
            }
        }
    }

    /// Resume an operator after its operands have been evaluated.
    fn step(
        &mut self,
        task: Work<'a, E>,
        coverage: Option<&mut FunctionCoverage<'_>>,
    ) -> Result<()> {
        let result = match task {
            Work::Eval(expr, ctx) => return self.visit(expr, ctx),
            Work::Dimension(expr, ctx) => {
                // Sizing and then executing nested casts or replications
                // would double the work at each level. Reuse a probed
                // value unless this visit needs to record coverage.
                if (ctx.mode == Mode::Constant || coverage.is_none())
                    && let Some(value) = self.dimensions.get(&std::ptr::from_ref(expr))
                {
                    self.values.push(value.clone());
                    return Ok(());
                }
                if ctx.mode == Mode::Constant {
                    self.work.push(Work::SaveDimension(expr));
                }
                return self.visit(expr, ctx);
            }
            Work::SaveDimension(expr) => {
                let value = self.values.last().expect("evaluated dimension");
                self.dimensions
                    .insert(std::ptr::from_ref(expr), value.clone());
                return Ok(());
            }
            Work::Probe(expr) => return self.probe(expr),
            Work::FinishType(op) => return self.finish_type(op),
            Work::CaseSelector(expr, pattern_width) => {
                let ctx = Context {
                    width: Some(self.pop_type().width.max(pattern_width)),
                    sign: Some(Signedness::Unsigned),
                    mode: Mode::Execute,
                };
                self.work.push(Work::Coerce(ctx));
                return self.visit(expr, ctx);
            }
            Work::Resolve(expr, ctx) => {
                let ty = self.common_type();
                let ctx = Context {
                    width: Some(ctx.width.unwrap_or(0).max(ty.width)),
                    sign: Some(ty.sign),
                    ..ctx
                };
                match expr.node() {
                    Node::Binary(op, a, b) => self.binary(op, a, b, ctx),
                    Node::Ternary { cond, .. } => {
                        self.work.push(Work::Select(expr, ctx));
                        self.work.push(Work::Eval(cond, ctx.independent()));
                    }
                    _ => unreachable!("only binary and conditional operands share a type"),
                }
                return Ok(());
            }
            Work::Unary(op, ctx) => eval_unary_op(op, self.pop(), ctx.width, ctx.sign),
            Work::Binary(op, ctx) => {
                let b = self.pop();
                let a = self.pop();
                eval_binary_op(op, a, b, ctx.width, ctx.sign)
            }
            Work::LogicalRhs(op, rhs, ctx) => {
                let lhs = self.values.last().expect("evaluated logical lhs");
                if let Some(v) = short_circuit(op, lhs) {
                    self.pop();
                    v
                } else {
                    self.work.push(Work::Binary(op, ctx));
                    self.work.push(Work::Eval(rhs, ctx));
                    return Ok(());
                }
            }
            Work::Select(expr, ctx) => {
                self.select(expr, ctx, coverage);
                return Ok(());
            }
            Work::Coerce(ctx) => operand_with_own_sign_ctx(self.pop(), ctx.width, ctx.sign),
            Work::Merge(ctx) => {
                let f = self.pop();
                let t = self.pop();
                let (t, f) = operand_with_merged_sign_ctx(t, f, ctx.width, ctx.sign);
                Value4::ternary(&self.pop(), &t, &f)
            }
            Work::Call(f, mode) => {
                let start = self.values.len() - f.args.len();
                self.scope.call(
                    f,
                    self.values.drain(start..),
                    if mode == Mode::Execute {
                        coverage
                    } else {
                        None
                    },
                )?
            }
            Work::Sign(sign) => self.pop().into_signedness(sign),
            Work::Concat(count) => {
                let start = self.values.len() - count;
                let v = Value4::concat(&self.values[start..]);
                self.values.truncate(start);
                v
            }
            Work::RepeatCount(expr, ctx) => {
                let count = replication_count_to_u32(&self.pop())?;
                self.work.push(Work::Repeat(count));
                self.work.push(Work::Eval(expr, ctx));
                return Ok(());
            }
            Work::Repeat(count) => Value4::replicate(count, &self.pop()),
            Work::CastWidth(expr, ctx) => {
                let width = self.cast_width()?;
                self.work.push(Work::Resize(width));
                self.work.push(Work::Eval(
                    expr,
                    Context {
                        width: Some(width),
                        ..ctx
                    },
                ));
                return Ok(());
            }
            Work::Resize(width) => self.pop().into_width(width),
            Work::Index(width) => {
                let index = self.pop();
                let v = self.pop();
                match index
                    .to_zero_based_index()
                    .and_then(|i| i.checked_mul(width))
                {
                    Some(i) => v.indexed_slice(i, width, true),
                    None => unknown(width),
                }
            }
            Work::Slice(width) => {
                let lsb = self.pop();
                let msb = self.pop();
                let v = self.pop();
                match slice_bounds(&msb, &lsb)? {
                    Some((hi, lo)) => v.slice(hi, lo),
                    None => unknown(width.unwrap_or(1)),
                }
            }
            Work::IndexedSlice(upward) => {
                let width = self.indexed_slice_width()?;
                let base = self.pop();
                let v = self.pop();
                match base.to_u32_saturating_if_known() {
                    Some(i) => v.indexed_slice(i, width, upward),
                    None => unknown(width),
                }
            }
        };
        self.values.push(result);
        Ok(())
    }
}

/// Lowering stores the element width as a constant in both expression trees.
fn packed_element_width(width: &impl Expression) -> Result<u32> {
    if let Node::Literal(value) = width.node()
        && let Some(width) = value.to_u32_if_known()
    {
        return Ok(width);
    }
    Err(Error::Parse("invalid packed element width".into()))
}

fn unknown(width: u32) -> Value4 {
    Value4::new(
        width,
        Signedness::Unsigned,
        vec![LogicBit::X; width as usize],
    )
}

/// A pair of self-determined operands can be converted after evaluation.
fn takes_context(expr: &impl Expression) -> bool {
    match expr.node() {
        Node::Fill(_) | Node::Ternary { .. } => true,
        Node::Unary(op, _) => unary_takes_context(op),
        Node::Binary(op, ..) => binary_takes_context(op),
        _ => false,
    }
}

/// All supported casez items are unsigned binary literals. Their common
/// width and sign reach the selector before arithmetic or shifts execute.
pub(crate) fn eval_casez_selector(
    expr: &Expr,
    scope: EvalScope<'_>,
    pattern_width: u32,
    coverage: Option<&mut FunctionCoverage<'_>>,
) -> Result<Value4> {
    if !takes_context(expr) {
        let value = scope.eval(expr, None, coverage)?;
        return Ok(operand_with_own_sign_ctx(
            value,
            Some(pattern_width),
            Some(Signedness::Unsigned),
        ));
    }
    let mut evaluator = Evaluator::new(scope);
    evaluator.work.push(Work::CaseSelector(expr, pattern_width));
    evaluator.probe(expr)?;
    evaluator.finish(coverage)
}

pub(crate) fn eval_ast_inner(
    expr: &Expr,
    scope: EvalScope<'_>,
    width: Option<u32>,
    coverage: Option<&mut FunctionCoverage<'_>>,
) -> Result<Value4> {
    Evaluator::run(expr, scope, width, coverage)
}

pub(crate) fn eval_spanned(
    expr: &SpannedExpr,
    scope: EvalScope<'_>,
    width: Option<u32>,
    coverage: &mut FunctionCoverage<'_>,
) -> Result<Value4> {
    Evaluator::run(expr, scope, width, Some(coverage))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_cast_dimensions_do_not_repeat_type_probes_exponentially() {
        // Each cast width is itself a conditional. Both sizing and
        // execution need its value, but the expression only grows linearly.
        let mut expr = "1'b1".to_string();
        for _ in 0..32 {
            expr = format!("1'b1 ? ({expr})'(1'b1) : 1'b1");
        }
        let value = eval_expr(&expr, &Env::new()).unwrap().value;
        assert_eq!(value.to_bit_string_msb_first(), "1");
    }

    #[test]
    fn nested_signed_arithmetic_matches_verilog() {
        let false_branch = eval_expr(
            r#"(((32'sb00111011100110010001100001100110*32'sb00000000000000000000000000001000)%32'sb00000000000000000000000001100011)*32'sb00000000000011110100001000111111)"#,
            &Env::new(),
        )
        .unwrap();
        assert_eq!(
            false_branch.value.to_bit_string_msb_first(),
            "11111111001110011010001011001101"
        );
    }

    #[test]
    fn ternary_ambiguous_selector_preserves_only_matching_known_bits() {
        // IEEE 1800-2023 §11.4.11, Table 11-20. Only an ambiguous
        // selector turns matching high-impedance bits into X.
        for (sel, expected) in [
            ("x", "01xxx"),
            ("z", "01xxx"),
            ("1", "01zx1"),
            ("0", "01zx0"),
        ] {
            let expr = format!("1'b{sel} ? 5'b01zx1 : 5'b01zx0");
            let result = eval_expr(&expr, &Env::new()).unwrap();
            assert_eq!(result.value.to_bit_string_msb_first(), expected, "{expr}");
        }
    }

    #[test]
    fn unknown_ternary_recontexts_nested_branches_like_verilog() {
        let value = eval_expr(
            r#"((1'bx)?(((32'sb00000000000000000000000000001001)?(32'sb00000000000000000000000000001001):((32'sb00000000000000000000000000001001==32'sb00000000000000000000001111100111)))):((((32'sb00111011100110010001100001100110*32'sb00000000000000000000000000001000)%32'sb00000000000000000000000001100011)*32'sb00000000000011110100001000111111)))"#,
            &Env::new(),
        )
        .unwrap();
        assert_eq!(
            value.value.to_bit_string_msb_first(),
            "00000x0x0x0xxx0x0x00x0x000x0xxxx"
        );
    }
}
