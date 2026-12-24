// SPDX-License-Identifier: Apache-2.0

use rand::{SeedableRng, rngs::StdRng};
use std::fmt::Write;
use xlsynth_pir::ir::{Binop, Fn, NaryOp, NodePayload as P};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_verify::verify_function;
use xlsynth_pir::random_inputs::generate_uniform_arguments_with_rng;
use xlsynth_pir_opt::passes::simplify::optimize_graph;

/// Check that the rewritten graph still verifies and evaluates identically.
fn check(source: &str) -> Result<Fn, Box<dyn std::error::Error>> {
    let original = Parser::new(source).parse_fn().map_err(|e| e.to_string())?;
    verify_function(&original)?;
    let mut f = original.clone();
    optimize_graph(
        &mut f.graph,
        &mut f.params,
        f.ret_node_ref.as_mut_slice(),
        &mut 0,
    );
    verify_function(&f)?;
    let mut rng = StdRng::seed_from_u64(153);
    for _ in 0..8 {
        let inputs = generate_uniform_arguments_with_rng(&mut rng, &original);
        let expected = eval_fn(&original, &inputs);
        assert!(matches!(expected, FnEvalResult::Success(_)));
        assert_eq!(eval_fn(&f, &inputs), expected, "inputs: {inputs:?}");
    }
    Ok(f)
}

#[test]
fn replace_constant_shifts_including_overshifts() -> Result<(), Box<dyn std::error::Error>> {
    // The last shift amount has low word 1 but must saturate, not wrap.
    for (w, k) in [
        (0, 1),
        (1, 1),
        (129, 0),
        (129, 1),
        (129, 64),
        (129, 128),
        (129, 129),
        (129, (1_u128 << 80) + 1),
    ] {
        let f = check(&format!(
            r#"fn f(x: bits[{w}] id=1) -> (bits[{w}], bits[{w}], bits[{w}]) {{
  amount: bits[96] = literal(value={k}, id=2)
  l: bits[{w}] = shll(x, amount, id=3)
  r: bits[{w}] = shrl(x, amount, id=4)
  a: bits[{w}] = shra(x, amount, id=5)
  ret out: (bits[{w}], bits[{w}], bits[{w}]) = tuple(l, r, a, id=6)
}}"#
        ))?;
        assert!(
            !f.nodes.iter().any(|n| matches!(
                n.payload,
                P::Binop(Binop::Shll | Binop::Shrl | Binop::Shra, ..)
            )),
            "width {w}, shift {k}"
        );
    }
    Ok(())
}

#[test]
fn slice_clips_only_the_ends_of_a_concat() -> Result<(), Box<dyn std::error::Error>> {
    let f = check(
        r#"fn f(a: bits[17] id=1, b: bits[63] id=2, c: bits[65] id=3) -> bits[83] {
  abc: bits[145] = concat(a, b, c, id=4)
  ret part: bits[83] = bit_slice(abc, start=59, width=83, id=5)
}"#,
    )?;
    let P::Nary(NaryOp::Concat, fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected a concat of the surviving fields");
    };
    assert_eq!(fields.len(), 3);
    assert_eq!(fields[1], f.params[1]);
    Ok(())
}

#[test]
fn split_overlapping_fields_at_mismatched_boundaries() -> Result<(), Box<dyn std::error::Error>> {
    for op in ["and", "or", "xor"] {
        let f = check(&format!(
            r#"fn f(a: bits[52] id=1, b: bits[76] id=2, c: bits[96] id=3) -> bits[128] {{
  x: bits[128] = concat(a, b, id=4)
  y: bits[128] = zero_ext(c, new_bit_count=128, id=5)
  ret out: bits[128] = {op}(x, y, id=6)
}}"#
        ))?;
        assert!(
            matches!(
                f.get_node(f.ret_node_ref.unwrap()).payload,
                P::Nary(NaryOp::Concat, _)
            ),
            "{op}"
        );
    }
    Ok(())
}

#[test]
fn pack_hundreds_of_sparse_lanes() -> Result<(), Box<dyn std::error::Error>> {
    // Each shifted field contributes just one bit to one 32-bit lane.
    let mut source = String::from("fn f(x: bits[256] id=1) -> bits[8192] {\n");
    let mut terms = Vec::new();
    for i in 0..256 {
        let id = 2 + 4 * i;
        writeln!(
            source,
            r#"  b{i}: bits[1] = bit_slice(x, start={i}, width=1, id={id})
  w{i}: bits[8192] = zero_ext(b{i}, new_bit_count=8192, id={})
  k{i}: bits[32] = literal(value={}, id={})
  s{i}: bits[8192] = shll(w{i}, k{i}, id={})"#,
            id + 1,
            i * 32,
            id + 2,
            id + 3
        )?;
        terms.push(format!("s{i}"));
    }
    writeln!(
        source,
        "  ret out: bits[8192] = or({}, id=1026)\n}}",
        terms.join(", ")
    )?;
    let f = check(&source)?;
    assert!(matches!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::Nary(NaryOp::Concat, _)
    ));
    // No full-width intermediates should remain.
    assert_eq!(
        f.nodes.iter().filter(|n| n.ty.bit_count() == 8192).count(),
        1
    );
    Ok(())
}

#[test]
fn reuse_a_single_xor_for_repeated_concat_fields() -> Result<(), Box<dyn std::error::Error>> {
    // The four concats have 32 operand edges but only four source nodes.
    let f = check(
        r#"fn f(a: bits[16] id=1, b: bits[16] id=2, c: bits[16] id=3, d: bits[16] id=4) -> bits[128] {
  aa: bits[128] = concat(a, a, a, a, a, a, a, a, id=5)
  bb: bits[128] = concat(b, b, b, b, b, b, b, b, id=6)
  cc: bits[128] = concat(c, c, c, c, c, c, c, c, id=7)
  dd: bits[128] = concat(d, d, d, d, d, d, d, d, id=8)
  ret result: bits[128] = xor(aa, bb, cc, dd, id=9)
}"#,
    )?;
    let P::Nary(NaryOp::Concat, fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected a concat of repeated XORs");
    };
    assert_eq!(fields, &[fields[0]; 8]);
    assert_eq!(
        f.get_node(fields[0]).payload,
        P::Nary(NaryOp::Xor, f.params.clone())
    );
    Ok(())
}
