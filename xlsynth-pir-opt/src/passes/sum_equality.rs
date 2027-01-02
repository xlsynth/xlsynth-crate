// SPDX-License-Identifier: Apache-2.0

//! Compare a sum or difference for equality without propagating a carry.
//!
//! Computing `x + y` needs a carry to travel the width of the word, but
//! checking a claimed answer does not. Here `x`, `y` and `sum` are all
//! `bits[N]` and addition is modulo `2^N`. If `x + y == sum`, each bit of `sum`
//! reveals the carry out of its position, so every position can be checked
//! against its neighbor independently:
//!
//! ```text
//! carry_out = (x & y) | ((x | y) & !sum)
//! x + y == sum  <=>  (x ^ y ^ sum) == (carry_out << 1)
//! ```
//!
//! Both sides of the second line are the carries into each position. The
//! lowest carry in is zero, and equality at position `i` makes the
//! `carry_out` derived at position `i` the true one, so by induction
//! the whole word matches exactly when the sum is right.

use crate::ir_cost::IrCost;
use crate::ir_match::{MatchCtx, any, binop, commutative_binop, literal_bits};
use crate::passes::append_operation;
use crate::passes::dce::get_dead_nodes;
use crate::passes::simplify::make_zero;
use xlsynth_pir::ir::{self, Binop, NaryOp, NodePayload, NodeRef, Type, Unop};
use xlsynth_pir::ir_utils;

/// Downstream cut rewriting already finds good logic for narrower words, where
/// small gains in the raw estimate often turn into losses.
const MIN_WIDTH: usize = 5;

/// The operation feeding the original comparison.
#[derive(Clone, Copy, PartialEq)]
enum Arithmetic {
    /// `x + y == sum`
    Add,
    /// `sum - y == x`
    Sub,
}

/// The operand of a comparison that holds the sum or difference.
#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
}

/// Whether `x + y == sum` is the same test as `x ^ y == sum`.
///
/// A sum of all ones cannot have carries: the lowest would leave a zero bit
/// behind. Adding only the sign bit can carry just out of the word, which
/// modular arithmetic discards. For a FIFO with `2^(width-1)` entries,
/// `write_ptr - read_ptr == depth` is an example of the second case.
fn no_carries_possible(f: &ir::Fn, x: NodeRef, y: NodeRef, sum: NodeRef) -> bool {
    let is_sign_bit = |r| {
        literal_bits(f, r).is_some_and(|bits| {
            let top = bits.get_bit_count() - 1;
            (0..=top).all(|i| bits.get_bit(i) == Ok(i == top))
        })
    };
    literal_bits(f, sum).is_some_and(|bits| bits.not().is_zero())
        || is_sign_bit(x)
        || is_sign_bit(y)
}

/// An equality test equivalent to `x + y == sum`, modulo `2^width`.
struct SumEquality {
    /// The `eq` or `ne` node.
    compare: NodeRef,
    op: Binop,
    /// How the input spells the test. Its result has no other live use.
    arithmetic: Arithmetic,
    x: NodeRef,
    y: NodeRef,
    sum: NodeRef,
    width: usize,
}

impl SumEquality {
    /// Recognizes `a + b == c` and `a - b == c` with the arithmetic on the
    /// given side of the comparison. The latter is the same as `c + b == a`.
    fn at(f: &ir::Fn, compare: NodeRef, side: Side, live_uses: &[usize]) -> Option<Self> {
        let ctx = MatchCtx::new(f);
        let op = match f.get_node(compare).payload {
            NodePayload::Binop(op @ (Binop::Eq | Binop::Ne), ..) => op,
            _ => return None,
        };
        // A commutative pattern would return only its first match. The caller
        // needs both, because either side may turn out to be unprofitable.
        let compared = ctx.matches(
            compare,
            match side {
                Side::Left => binop(op, any("result"), any("other")),
                Side::Right => binop(op, any("other"), any("result")),
            },
        )?;
        let (r, other) = (compared.get_node("result")?, compared.get_node("other")?);
        let (arithmetic, x, y, sum) =
            if let Some(add) = ctx.matches(r, commutative_binop(Binop::Add, any("x"), any("y"))) {
                let (x, y) = (add.get_node("x")?, add.get_node("y")?);
                (Arithmetic::Add, x, y, other)
            } else {
                let sub = ctx.matches(r, binop(Binop::Sub, any("sum"), any("y")))?;
                (
                    Arithmetic::Sub,
                    other,
                    sub.get_node("y")?,
                    sub.get_node("sum")?,
                )
            };
        let width = ctx.bits_width(r)?;
        // Another use would keep the adder.
        if width < MIN_WIDTH || live_uses[r.index] != 1 {
            return None;
        }
        let literals = [x, y, sum].map(|r| literal_bits(f, r));
        // With two constants, folding gives a comparison with a literal.
        if literals.iter().flatten().count() > 1 {
            return None;
        }
        // `a + b == 0` is canonicalized to `b == 0 - a` so that XLS can
        // solve it when `a` has few values. Keep that form visible.
        if arithmetic == Arithmetic::Sub && literals[2].as_ref().is_some_and(|bits| bits.is_zero())
        {
            return None;
        }
        Some(Self {
            compare,
            op,
            arithmetic,
            x,
            y,
            sum,
            width,
        })
    }

    /// Appends the carry-free comparison and returns the new nodes' result.
    fn emit(&self, f: &mut ir::Fn, last_id: &mut usize) -> NodeRef {
        let Self {
            x, y, sum, width, ..
        } = *self;
        let pos = f.get_node(self.compare).pos.clone();
        let no_carries = no_carries_possible(f, x, y, sum);
        let mut push = |width, payload| {
            append_operation(&mut f.graph, Type::Bits(width), payload, &pos, last_id)
        };
        if no_carries {
            let bitwise_sum = push(width, NodePayload::Nary(NaryOp::Xor, vec![x, y]));
            return push(1, NodePayload::Binop(self.op, bitwise_sum, sum));
        }
        let carry_in = push(width, NodePayload::Nary(NaryOp::Xor, vec![x, y, sum]));
        let both = push(width, NodePayload::Nary(NaryOp::And, vec![x, y]));
        let either = push(width, NodePayload::Nary(NaryOp::Or, vec![x, y]));
        let not_sum = push(width, NodePayload::Unop(Unop::Not, sum));
        let propagated = push(width, NodePayload::Nary(NaryOp::And, vec![either, not_sum]));
        let carry_out = push(width, NodePayload::Nary(NaryOp::Or, vec![both, propagated]));
        // The carry out of the top bit is discarded by modular arithmetic.
        let kept = push(
            width - 1,
            NodePayload::BitSlice {
                arg: carry_out,
                start: 0,
                width: width - 1,
            },
        );
        let zero = push(1, make_zero(1));
        let expected = push(width, NodePayload::Nary(NaryOp::Concat, vec![kept, zero]));
        push(1, NodePayload::Binop(self.op, carry_in, expected))
    }

    /// Copies the comparison into a function of its own, with the operands as
    /// parameters. Literals are copied too, so both forms can fold them.
    fn isolate(&self, f: &ir::Fn) -> (ir::Fn, Self) {
        let mut isolated = ir::Fn {
            graph: ir::NodeGraph::new("sum_equality"),
            params: Vec::new(),
            ret_ty: Type::Bits(1),
            ret_node_ref: None,
        };
        let mut copies: Vec<(NodeRef, NodeRef)> = Vec::new();
        let mut copy = |r: NodeRef| {
            if let Some(&(_, copied)) = copies.iter().find(|&&(original, _)| original == r) {
                return copied;
            }
            let payload = match &f.get_node(r).payload {
                literal @ NodePayload::Literal(_) => literal.clone(),
                _ => NodePayload::Param,
            };
            let is_param = matches!(payload, NodePayload::Param);
            let copied = ir_utils::push_node(&mut isolated, Type::Bits(self.width), payload);
            if is_param {
                isolated.nodes[copied.index].name = Some(format!("p{}", copied.index));
                isolated.params.push(copied);
            }
            copies.push((r, copied));
            copied
        };
        let (x, y, sum) = (copy(self.x), copy(self.y), copy(self.sum));
        let (binop, lhs, rhs, other) = match self.arithmetic {
            Arithmetic::Add => (Binop::Add, x, y, sum),
            Arithmetic::Sub => (Binop::Sub, sum, y, x),
        };
        let arithmetic = ir_utils::push_node(
            &mut isolated,
            Type::Bits(self.width),
            NodePayload::Binop(binop, lhs, rhs),
        );
        let compare = ir_utils::push_node(
            &mut isolated,
            Type::Bits(1),
            NodePayload::Binop(self.op, arithmetic, other),
        );
        isolated.ret_node_ref = Some(compare);
        let site = Self {
            compare,
            x,
            y,
            sum,
            ..*self
        };
        (isolated, site)
    }

    /// Compares both forms of this site alone, ignoring surrounding logic.
    fn is_profitable(
        &self,
        f: &ir::Fn,
        estimate: &mut impl FnMut(&ir::Fn) -> Result<IrCost, String>,
    ) -> bool {
        let (incumbent, site) = self.isolate(f);
        let mut candidate = incumbent.clone();
        let mut last_id = ir_utils::max_node_text_id(&candidate.nodes);
        candidate.ret_node_ref = Some(site.emit(&mut candidate, &mut last_id));
        let candidate = crate::passes::dce::remove_dead_nodes(&candidate);
        matches!(
            (estimate(&incumbent), estimate(&candidate)),
            (Ok(before), Ok(after)) if after.is_pareto_improvement_on(before)
        )
    }
}

/// Replaces single-use sums in equality tests where the evaluator reports an
/// improvement in area or delay and no loss in either.
///
/// Each site is costed separately as a function of its own, so the total work
/// is linear in the input. Replacing one comparison does not change the users
/// of any other candidate's arithmetic, so one liveness and user analysis
/// serves every site. Node indices and the values of existing nodes are
/// preserved.
///
/// Ties, tradeoffs, invalid costs and evaluation errors preserve the site.
///
/// # Panics
/// Panics if allocating a new node would overflow the node ID.
pub fn rewrite_with_evaluator(
    f: &mut ir::Fn,
    evaluator: &mut impl FnMut(&ir::Fn) -> Result<IrCost, String>,
) -> usize {
    let original_len = f.nodes.len();
    let mut live = vec![true; original_len];
    for node in get_dead_nodes(f) {
        live[node.index] = false;
    }
    let mut live_uses = vec![0usize; original_len];
    for (node, _) in f.nodes.iter().zip(&live).filter(|(_, live)| **live) {
        for operand in ir_utils::operands(&node.payload) {
            live_uses[operand.index] += 1;
        }
    }
    if let Some(returned) = f.ret_node_ref {
        live_uses[returned.index] += 1;
    }
    let mut last_id = ir_utils::max_node_text_id(&f.nodes);
    let mut rewrites = 0;
    for index in (0..original_len).filter(|&i| live[i]) {
        // Both sides can be sums. One may be too cheap to replace while the
        // other is worthwhile, so operand order must not limit the search.
        let Some(site) = [Side::Left, Side::Right].into_iter().find_map(|side| {
            SumEquality::at(f, NodeRef { index }, side, &live_uses)
                .filter(|site| site.is_profitable(f, evaluator))
        }) else {
            continue;
        };
        let replacement = site.emit(f, &mut last_id);
        // Move the new comparison into the original node, which keeps its ID
        // and any user-supplied name.
        assert_eq!(replacement.index + 1, f.nodes.len());
        let root = f.nodes.pop().expect("emit appends the comparison");
        f.nodes[index].payload = root.payload;
        rewrites += 1;
    }
    rewrites
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use xlsynth_pir::IrValue;
    use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn};
    use xlsynth_pir::ir_parser::{ParseError, Parser};
    use xlsynth_pir::ir_verify::verify_function;
    use xlsynth_pir::random_inputs::generate_mixed_irbits_with_rng;

    /// Prefers the second of each pair of estimates, the rewritten form. An
    /// invalid function is an estimation error, which prevents the rewrite.
    fn rewrite_all(f: &mut ir::Fn) -> usize {
        let mut calls = 0;
        rewrite_with_evaluator(f, &mut |estimated| {
            verify_function(estimated).map_err(|e| e.to_string())?;
            calls += 1;
            Ok(IrCost {
                area: calls % 2,
                delay: 1.0,
            })
        })
    }

    /// Returns the value of a function that must not fail an assertion.
    fn eval(f: &ir::Fn, args: &[IrValue]) -> Result<IrValue, String> {
        match eval_fn(f, args) {
            FnEvalResult::Success(result) => Ok(result.value),
            FnEvalResult::Failure(failure) => Err(format!("{failure:?}")),
        }
    }

    /// Parses `compare` applied to `s = arith(x, y)` and `z`, all of `width`
    /// bits. At most one of `x`, `y` and `z` is a literal instead of a
    /// parameter.
    fn comparison(
        width: usize,
        literal: Option<(&str, u64)>,
        arith: &str,
        compare: &str,
    ) -> Result<ir::Fn, ParseError> {
        let mut params = Vec::new();
        let mut literal_node = String::new();
        for (name, id) in [("x", 1), ("y", 2), ("z", 3)] {
            match literal {
                Some((fixed, value)) if fixed == name => {
                    literal_node =
                        format!("{name}: bits[{width}] = literal(value={value}, id={id})");
                }
                _ => params.push(format!("{name}: bits[{width}] id={id}")),
            }
        }
        let params = params.join(", ");
        Parser::new(&format!(
            r#"fn f({params}) -> bits[1] {{
  {literal_node}
  s: bits[{width}] = {arith}(x, y, id=4)
  ret out: bits[1] = {compare}, id=5)
}}"#
        ))
        .parse_fn()
    }

    /// Every input, covering both spellings, predicates and operand orders.
    #[test]
    fn rewritten_comparisons_match_for_all_five_bit_inputs() {
        let all: Vec<_> = (0..32)
            .map(|v| IrValue::make_ubits(MIN_WIDTH, v).unwrap())
            .collect();
        for (arith, cmp) in [("add", "eq(s, z"), ("sub", "ne(z, s")] {
            let original = comparison(MIN_WIDTH, None, arith, cmp).unwrap();
            let mut rewritten = original.clone();
            assert_eq!(rewrite_all(&mut rewritten), 1);
            let rewritten = crate::passes::dce::remove_dead_nodes(&rewritten);
            verify_function(&rewritten).unwrap();
            for x in &all {
                for y in &all {
                    for z in &all {
                        let args = [x.clone(), y.clone(), z.clone()];
                        assert_eq!(
                            eval(&original, &args).unwrap(),
                            eval(&rewritten, &args).unwrap(),
                            "{arith} {cmp} {args:?}"
                        );
                    }
                }
            }
        }
    }

    /// Each position in turn holds a literal, including all ones and the sign
    /// bit, against every value of the other two operands.
    #[test]
    fn rewritten_comparisons_match_with_five_bit_literals() {
        let all: Vec<_> = (0..32)
            .map(|v| IrValue::make_ubits(MIN_WIDTH, v).unwrap())
            .collect();
        for arith in ["add", "sub"] {
            for position in ["x", "y", "z"] {
                for value in [0, 1, 12, 16, 30, 31] {
                    let original =
                        comparison(MIN_WIDTH, Some((position, value)), arith, "eq(s, z").unwrap();
                    let mut rewritten = original.clone();
                    // `0 - y == z` is left for XLS to solve.
                    let kept = (arith, position, value) == ("sub", "x", 0);
                    assert_eq!(rewrite_all(&mut rewritten), usize::from(!kept));
                    for a in &all {
                        for b in &all {
                            let args = [a.clone(), b.clone()];
                            assert_eq!(
                                eval(&original, &args).unwrap(),
                                eval(&rewritten, &args).unwrap(),
                                "{arith} {position}={value} {args:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Random unequal words rarely agree, so also claim the true answer and
    /// answers that differ from it in one bit.
    #[test]
    fn rewritten_comparisons_match_across_machine_words() {
        const WIDTH: usize = 130;
        let original = comparison(WIDTH, None, "add", "eq(s, z").unwrap();
        let mut rewritten = original.clone();
        assert_eq!(rewrite_all(&mut rewritten), 1);
        let mut rng = StdRng::seed_from_u64(0);
        for bit in 0..WIDTH {
            let inputs = generate_mixed_irbits_with_rng(&mut rng, &[WIDTH, WIDTH]);
            let sum = inputs[0].add(&inputs[1]);
            let flip: Vec<_> = (0..WIDTH).map(|i| i == bit).collect();
            let wrong = sum.xor(&xlsynth_pir::IrBits::from_lsb_is_0(&flip));
            for (claim, correct) in [(&sum, 1), (&wrong, 0)] {
                let args = [&inputs[0], &inputs[1], claim].map(IrValue::from_bits);
                let expected = IrValue::make_ubits(1, correct).unwrap();
                assert_eq!(eval(&original, &args).unwrap(), expected);
                assert_eq!(eval(&rewritten, &args).unwrap(), expected);
            }
        }
    }

    #[test]
    fn emits_only_bitwise_logic_and_keeps_the_root_name() {
        let mut f = comparison(8, None, "sub", "eq(s, z").unwrap();
        assert_eq!(rewrite_all(&mut f), 1);
        ir_utils::compact_and_toposort_in_place(&mut f).unwrap();
        assert_eq!(
            crate::passes::dce::remove_dead_nodes(&f).to_string(),
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2, z: bits[8] id=3) -> bits[1] {
  xor.6: bits[8] = xor(z, y, x, id=6)
  and.7: bits[8] = and(z, y, id=7)
  or.8: bits[8] = or(z, y, id=8)
  not.9: bits[8] = not(x, id=9)
  and.10: bits[8] = and(or.8, not.9, id=10)
  or.11: bits[8] = or(and.7, and.10, id=11)
  bit_slice.12: bits[7] = bit_slice(or.11, start=0, width=7, id=12)
  literal.13: bits[1] = literal(value=0, id=13)
  concat.14: bits[8] = concat(bit_slice.12, literal.13, id=14)
  ret out: bits[1] = eq(xor.6, concat.14, id=5)
}"#
        );
    }

    #[test]
    fn retained_arithmetic_and_solvable_comparisons_skip_costing() {
        for source in [
            // The sum is also returned.
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2, z: bits[8] id=3) -> (bits[8], bits[1]) {
  s: bits[8] = add(x, y, id=4)
  e: bits[1] = eq(s, z, id=5)
  ret out: (bits[8], bits[1]) = tuple(s, e, id=6)
}"#,
            // Two comparisons share the sum.
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2, z: bits[8] id=3) -> bits[1] {
  s: bits[8] = add(x, y, id=4)
  e: bits[1] = eq(s, z, id=5)
  n: bits[1] = eq(s, x, id=6)
  ret out: bits[1] = or(e, n, id=7)
}"#,
            // Both sides are the sum.
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2) -> bits[1] {
  s: bits[8] = add(x, y, id=4)
  ret out: bits[1] = eq(s, s, id=5)
}"#,
            // Solved by x == 2.
            r#"fn f(x: bits[8] id=1) -> bits[1] {
  five: bits[8] = literal(value=5, id=2)
  seven: bits[8] = literal(value=7, id=3)
  s: bits[8] = add(x, five, id=4)
  ret out: bits[1] = eq(s, seven, id=5)
}"#,
            // Nothing observes the comparison.
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2, z: bits[8] id=3) -> bits[8] {
  s: bits[8] = add(x, y, id=4)
  e: bits[1] = eq(s, z, id=5)
  ret out: bits[8] = not(x, id=6)
}"#,
        ] {
            let mut f = Parser::new(source).parse_fn().unwrap();
            let before = f.to_string();
            assert_eq!(
                rewrite_with_evaluator(&mut f, &mut |_| panic!("costed {source}")),
                0
            );
            assert_eq!(f.to_string(), before);
        }
    }

    #[test]
    fn dead_user_does_not_retain_the_sum() {
        let mut f = Parser::new(
            r#"fn f(x: bits[8] id=1, y: bits[8] id=2, z: bits[8] id=3) -> bits[1] {
  s: bits[8] = add(x, y, id=4)
  dead: bits[8] = not(s, id=5)
  ret out: bits[1] = eq(s, z, id=6)
}"#,
        )
        .parse_fn()
        .unwrap();
        assert_eq!(rewrite_all(&mut f), 1);
    }

    #[test]
    fn ties_tradeoffs_and_errors_preserve_the_input() {
        let original = comparison(8, None, "add", "eq(s, z").unwrap();
        let cost = |area, delay| Ok(IrCost { area, delay });
        for (before, after) in [
            (cost(5, 5.0), cost(5, 5.0)),
            (cost(5, 5.0), cost(6, 4.0)),
            (cost(5, 5.0), Err("no cost".to_string())),
            (Err("no cost".to_string()), cost(5, 5.0)),
        ] {
            let mut answers = vec![after, before];
            let mut f = original.clone();
            assert_eq!(
                rewrite_with_evaluator(&mut f, &mut |_| answers.pop().unwrap()),
                0
            );
            assert_eq!(f.to_string(), original.to_string());
        }
    }
}
