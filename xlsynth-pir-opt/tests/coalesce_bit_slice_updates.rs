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
fn overlapping_writes_reconstruct_the_source() -> Result<(), Box<dyn Error>> {
    let mut b = FnBuilder::new("overlap");
    let base = b.param("base", Type::Bits(8))?;
    let x = b.param("x", Type::Bits(8))?;
    let zero = b.literal(IrValue::make_ubits(3, 0)?)?;
    let four = b.literal(IrValue::make_ubits(3, 4)?)?;
    let lo = b.bit_slice(x, 0, 6)?;
    let hi = b.bit_slice(x, 4, 4)?;
    let first = b.bit_slice_update(base, zero, lo)?;
    let result = b.bit_slice_update(first, four, hi)?;
    let f = check_optimization(b.build(result)?)?;
    assert_eq!(f.ret_node_ref, Some(f.params[1]));
    Ok(())
}

#[test]
fn concatenate_adjacent_slices_into_one_partial_slice() -> Result<(), Box<dyn Error>> {
    let mut b = FnBuilder::new("adjacent");
    let x = b.param("x", Type::Bits(72))?;
    let lo = b.bit_slice(x, 5, 2)?;
    let mid = b.bit_slice(x, 7, 55)?;
    let hi = b.bit_slice(x, 62, 7)?;
    let result = b.concat(&[hi, mid, lo])?;
    let f = check_optimization(b.build(result)?)?;
    assert_eq!(
        f.get_node(f.ret_node_ref.unwrap()).payload,
        P::BitSlice {
            arg: f.params[0],
            start: 5,
            width: 64
        }
    );
    Ok(())
}

#[test]
fn merge_bitwise_slices_with_permuted_operands() -> Result<(), Box<dyn Error>> {
    for (op, apply) in [
        (NaryOp::And, FnBuilder::and as fn(&mut FnBuilder, _, _) -> _),
        (NaryOp::Or, FnBuilder::or),
        (NaryOp::Xor, FnBuilder::xor),
    ] {
        let mut b = FnBuilder::new("bitwise_slices");
        let x = b.param("x", Type::Bits(8))?;
        let y = b.param("y", Type::Bits(8))?;
        let xl = b.bit_slice(x, 0, 5)?;
        let yl = b.bit_slice(y, 0, 5)?;
        let yh = b.bit_slice(y, 5, 3)?;
        let xh = b.bit_slice(x, 5, 3)?;
        let lo = apply(&mut b, xl, yl)?;
        let hi = apply(&mut b, yh, xh)?;
        let result = b.concat(&[hi, lo])?;
        let f = check_optimization(b.build(result)?)?;
        let P::Nary(actual, args) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
            panic!("expected one full-width {op:?}")
        };
        assert_eq!(*actual, op);
        assert_eq!(args.len(), 2);
        assert!(f.params.iter().all(|p| args.contains(p)));
    }
    Ok(())
}

#[test]
fn bitwise_slices_of_concats_reach_a_fixed_point() -> Result<(), Box<dyn Error>> {
    // Both eight-bit slices cross an input boundary. The merged XOR can
    // distribute again, but only over the three original fields.
    let mut b = FnBuilder::new("concat_sources");
    let x0 = b.param("x0", Type::Bits(4))?;
    let x1 = b.param("x1", Type::Bits(8))?;
    let x2 = b.param("x2", Type::Bits(4))?;
    let y0 = b.param("y0", Type::Bits(4))?;
    let y1 = b.param("y1", Type::Bits(8))?;
    let y2 = b.param("y2", Type::Bits(4))?;
    let x = b.concat(&[x2, x1, x0])?;
    let y = b.concat(&[y2, y1, y0])?;
    let xl = b.bit_slice(x, 0, 8)?;
    let yl = b.bit_slice(y, 0, 8)?;
    let xh = b.bit_slice(x, 8, 8)?;
    let yh = b.bit_slice(y, 8, 8)?;
    let lo = b.xor(xl, yl)?;
    let hi = b.xor(xh, yh)?;
    let result = b.concat(&[hi, lo])?;
    let f = check_optimization(b.build(result)?)?;
    let P::Nary(NaryOp::Concat, fields) = &f.get_node(f.ret_node_ref.unwrap()).payload else {
        panic!("expected the XOR distributed over the input fields")
    };
    assert_eq!(fields.len(), 3);
    assert!(
        fields
            .iter()
            .all(|&r| matches!(f.get_node(r).payload, P::Nary(NaryOp::Xor, _)))
    );
    let once = f.to_string();
    assert_eq!(check_optimization(f)?.to_string(), once);
    Ok(())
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
