// SPDX-License-Identifier: Apache-2.0

//! Exercises bit-sliced map operations and the limits of the batch ABI.

use std::fmt::Write;

use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::{compute_users, op_histogram};

use crate::map::OPERATIONS;
use crate::validate::{MapRequirement, prove_map_with_requirement};

/// Concatenation makes each result observable across two output limbs.
#[test]
fn prove_all_map_operations() {
    let package = Parser::new(
        r#"package map_ops

fn body(x: bits[9] id=1) -> bits[87] {
  a: bits[4] = bit_slice(x, start=0, width=4, id=2)
  b: bits[4] = bit_slice(x, start=4, width=4, id=3)
  c: bits[1] = bit_slice(x, start=8, width=1, id=4)
  t: bits[3] = bit_slice(a, start=0, width=3, id=5)
  mask: bits[4] = literal(value=5, id=6)
  copy: bits[4] = identity(a, id=7)
  inv: bits[4] = not(copy, id=8)
  minus: bits[4] = neg(a, id=9)
  rev: bits[4] = reverse(a, id=10)
  sx: bits[4] = sign_ext(t, new_bit_count=4, id=11)
  zx: bits[4] = zero_ext(t, new_bit_count=4, id=12)
  sum: bits[4] = add(a, b, id=13)
  diff: bits[4] = sub(a, b, id=14)
  both: bits[4] = and(a, b, id=15)
  either: bits[4] = or(a, b, id=16)
  mixed: bits[4] = xor(a, b, mask, id=17)
  nboth: bits[4] = nand(a, b, id=18)
  neither: bits[4] = nor(a, b, id=19)
  mux: bits[4] = sel(c, cases=[a, b], id=20)
  ulow: bits[3] = umul(t, b, id=21)
  uwide: bits[8] = umul(t, b, id=22)
  slow: bits[3] = smul(t, b, id=23)
  swide: bits[8] = smul(t, b, id=24)
  all: bits[1] = and_reduce(a, id=25)
  any: bits[1] = or_reduce(a, id=26)
  parity: bits[1] = xor_reduce(a, id=27)
  same: bits[1] = eq(a, b, id=28)
  different: bits[1] = ne(a, b, id=29)
  ul: bits[1] = ult(a, b, id=30)
  uleq: bits[1] = ule(a, b, id=31)
  ug: bits[1] = ugt(a, b, id=32)
  ugeq: bits[1] = uge(a, b, id=33)
  sl: bits[1] = slt(a, b, id=34)
  sleq: bits[1] = sle(a, b, id=35)
  sg: bits[1] = sgt(a, b, id=36)
  sgeq: bits[1] = sge(a, b, id=37)
  ret result: bits[87] = concat(inv, minus, rev, sx, zx, sum, diff, both,
      either, mixed, nboth, neither, mux, ulow, uwide, slow, swide, all, any,
      parity, same, different, ul, uleq, ug, ugeq, sl, sleq, sg, sgeq, id=38)
}

top fn main(xs: bits[9][65] id=39) -> bits[87][65] {
  ret ys: bits[87][65] = map(xs, to_apply=body, id=40)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let body = package.get_fn("body").unwrap();
    // In this acyclic graph every node except Nil and the return must have a
    // user. Then the histogram counts only operations feeding the return.
    for (node, users) in compute_users(body).iter() {
        assert!(node.index == 0 || Some(node) == body.ret_node_ref || !users.is_empty());
    }
    let histogram = op_histogram(body);
    for op in OPERATIONS {
        assert!(histogram.contains_key(op.name()), "{op:?}");
    }
    prove_map_with_requirement(&package, MapRequirement::BatchedIfAvailable).unwrap();
}

/// The last input limb and the sign extension both contribute to the result.
#[test]
fn prove_map_using_all_64_limbs() {
    let mut ir = String::from(
        r#"package full_batch

fn body(x: bits[4032] id=1) -> bits[64] {
  wide: bits[4096] = sign_ext(x, new_bit_count=4096, id=2)
  word: bits[64] = bit_slice(wide, start=4000, width=64, id=3)
  v0: bits[8] = bit_slice(word, start=0, width=8, id=4)
  hi: bits[56] = bit_slice(word, start=8, width=56, id=5)
"#,
    );
    // The 63 input limbs and one output limb require 192 operations.
    // Reverse a narrow field so the 4096-bit extension fits the cost budget.
    for i in 1..=191 {
        writeln!(ir, "  v{i}: bits[8] = reverse(v{}, id={})", i - 1, i + 5).unwrap();
    }
    ir.push_str(
        r#"  ret result: bits[64] = concat(hi, v191, id=197)
}

top fn main(xs: bits[4032][65] id=198) -> bits[64][65] {
  ret ys: bits[64][65] = map(xs, to_apply=body, id=199)
}
"#,
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    prove_map_with_requirement(&package, MapRequirement::BatchedIfAvailable).unwrap();
}
