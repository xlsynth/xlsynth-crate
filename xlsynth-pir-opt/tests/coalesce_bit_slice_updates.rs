// SPDX-License-Identifier: Apache-2.0

use std::error::Error;

use rand::{Rng, SeedableRng, rngs::StdRng};
use xlsynth_pir::ir::{Fn, NaryOp, NodePayload as P, Type};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn};
use xlsynth_pir::ir_verify::verify_function;
use xlsynth_pir::random_inputs::generate_argument_sets_from_seed;
use xlsynth_pir::{FnBuilder, IrValue};
use xlsynth_pir_opt::passes::simplify::optimize_graph;

/// Give each write its own input so that overwrites can be distinguished.
fn build_chain(width: usize, writes: &[(u64, usize)]) -> Result<Fn, Box<dyn Error>> {
    let mut b = FnBuilder::new("write_chain");
    let mut word = b.param("base", Type::Bits(width))?;
    let mut updates = Vec::new();
    for (i, &(offset, size)) in writes.iter().enumerate() {
        updates.push((offset, b.param(&format!("x{i}"), Type::Bits(size))?));
    }
    for (offset, value) in updates {
        let start = b.literal(IrValue::make_ubits(129, offset)?)?;
        word = b.bit_slice_update(word, start, value)?;
    }
    Ok(b.build(word)?)
}

/// Evaluate both graphs on the same reproducible mix of random and edge inputs.
fn check_optimization(original: Fn) -> Result<Fn, Box<dyn Error>> {
    let mut f = original.clone();
    let mut last_id = 0;
    optimize_graph(
        &mut f.graph,
        &mut f.params,
        f.ret_node_ref.as_mut_slice(),
        &mut last_id,
    );
    verify_function(&f)?;
    for args in generate_argument_sets_from_seed(&original, 1234, 24) {
        let expected = eval_fn(&original, &args);
        assert!(matches!(expected, FnEvalResult::Success(_)));
        assert_eq!(
            eval_fn(&f, &args),
            expected,
            "{original:?}, inputs {args:?}"
        );
    }
    Ok(f)
}

#[test]
fn split_a_wide_write_and_fill_multiple_gaps_from_the_base() -> Result<(), Box<dyn Error>> {
    // Writing [95, 162) last leaves both ends of [62, 195) visible.
    let f = check_optimization(build_chain(
        257,
        &[(62, 133), (19, 10), (211, 10), (95, 67)],
    )?)?;
    let P::Nary(NaryOp::Concat, parts) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected one concat")
    };
    let widths: Vec<_> = parts
        .iter()
        .map(|&r| f.get_node_ty(r).bit_count())
        .collect();
    assert_eq!(widths, [36, 10, 16, 33, 67, 33, 33, 10, 19]);
    assert!(
        !f.nodes
            .iter()
            .any(|n| matches!(n.payload, P::BitSliceUpdate { .. }))
    );
    Ok(())
}

#[test]
fn share_a_dynamic_prefix_with_a_coalesced_suffix() -> Result<(), Box<dyn Error>> {
    let mut b = FnBuilder::new("shared_prefix");
    let base = b.param("base", Type::Bits(32))?;
    let position = b.param("position", Type::Bits(5))?;
    let value = b.param("value", Type::Bits(12))?;
    let patch = b.param("patch", Type::Bits(4))?;
    let lo = b.literal(IrValue::make_ubits(5, 3)?)?;
    let hi = b.literal(IrValue::make_ubits(5, 21)?)?;
    let prefix = b.bit_slice_update(base, position, value)?;
    let first = b.bit_slice_update(prefix, hi, patch)?;
    let second = b.bit_slice_update(first, lo, patch)?;
    let output = b.tuple(&[prefix, second])?;
    let f = check_optimization(b.build(output)?)?;
    let P::Tuple(fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected the prefix and updated result")
    };
    assert!(
        matches!(f.get_node(fields[0]).payload, P::BitSliceUpdate { start, .. } if start == f.params[1])
    );
    assert!(matches!(
        f.get_node(fields[1]).payload,
        P::Nary(NaryOp::Concat, _)
    ));
    assert_eq!(
        f.nodes
            .iter()
            .filter(|n| matches!(n.payload, P::BitSliceUpdate { .. }))
            .count(),
        1
    );
    Ok(())
}

#[test]
fn compare_randomized_overlaps_and_clipped_writes() -> Result<(), Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(919);
    for case in 0..64 {
        let width = rng.gen_range(3..=129);
        let mut writes = Vec::new();
        for _ in 0..rng.gen_range(2..=14) {
            let start = rng.gen_range(1..width);
            writes.push((start as u64, rng.gen_range(1..=width - start)));
        }
        if case % 2 == 0 {
            // Overwrite the same start twice, clipping both writes at the top.
            writes.extend([(width as u64 - 2, 5), (width as u64 - 2, 3)]);
        }
        check_optimization(build_chain(width, &writes)?)?;
    }
    Ok(())
}
