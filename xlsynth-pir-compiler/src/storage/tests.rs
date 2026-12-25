// SPDX-License-Identifier: Apache-2.0

//! Exercise scheduling and scratch ownership on the original graph so PIR
//! optimizations cannot simplify away the memory operations under test.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_parser::Parser;

use crate::call_abi::OutputLocation;
use crate::{Body, NodeSchedule, PirFunctionCompiler, plan_reachable_functions};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// The original order writes twice, then reads old. The deferred load must
/// run through its consuming operation before the first destructive write.
#[test]
fn independent_reader_moves_before_an_update_chain() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> bits[8] {
  old: bits[8][2] = array(x, y, id=4)
  a: bits[8][2] = array_update(old, y, indices=[i], id=5)
  b: bits[8][2] = array_update(a, x, indices=[i], id=6)
  previous: bits[8] = array_index(old, indices=[i], id=7)
  inverted: bits[8] = not(previous, id=8)
  current: bits[8] = array_index(b, indices=[i], id=9)
  ret diff: bits[8] = xor(inverted, current, id=10)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let plan = &planned.plans["f"];
    let ids: Vec<_> = plan
        .order
        .iter()
        .map(|&n| body.get_node(n).text_id)
        .collect();
    let old_read = ids
        .iter()
        .position(|&id| id == 8)
        .ok_or("missing old read")?;
    let update = ids.iter().position(|&id| id == 5).ok_or("missing update")?;
    assert!(old_read < update);
    assert_eq!(plan.scratch_plan.reuse.len(), 2);
    assert_eq!(planned.scratch_byte_count, 2);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(compiler.run_u64(&[42, 7, 0])?, 255);
    assert_eq!(compiler.run_u64(&[42, 7, 1])?, (!7u8 ^ 42) as u64);
    Ok(())
}

/// The old row's index depends on the updated value. A hard dependency
/// defeats the proposed order, so old and new must occupy disjoint slots.
#[test]
fn dependent_reader_keeps_the_old_storage_live() -> Result {
    let ir = r#"package storage
top fn f(x: bits[1] id=1, y: bits[1] id=2, i: bits[1] id=3) -> bits[1] {
  old: bits[1][2] = array(x, y, id=4)
  updated: bits[1][2] = array_update(old, x, indices=[i], id=5)
  j: bits[1] = array_index(updated, indices=[i], id=6)
  v: bits[1] = array_index(old, indices=[j], id=7)
  ret inverted: bits[1] = not(v, id=8)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    assert_eq!(planned.scratch_byte_count, 4);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(compiler.run_u64(&[1, 0, 1])?, 1);
    Ok(())
}

/// The map makes dup a pointer-table call target. All three invokes can share
/// argument staging. A and B have disjoint lifetimes, but the read from B
/// is deferred past C, so those results need different buffers.
#[test]
fn pointer_table_calls_share_arguments_and_only_dead_results() -> Result {
    let ir = r#"package storage
fn dup(x: bits[8] id=1) -> bits[8][2] {
  ret pair: bits[8][2] = array(x, x, id=2)
}
top fn f(x: bits[8] id=3, i: bits[1] id=4) -> bits[8][2][2] {
  a: bits[8][2] = invoke(x, to_apply=dup, id=5)
  first: bits[8] = array_index(a, indices=[i], id=6)
  y: bits[8] = not(first, id=7)
  b: bits[8][2] = invoke(y, to_apply=dup, id=8)
  deferred: bits[8] = array_index(b, indices=[i], id=9)
  c: bits[8][2] = invoke(x, to_apply=dup, id=10)
  d: bits[8][2] = array_update(c, deferred, indices=[i], id=11)
  ret pairs: bits[8][2][2] = map(d, to_apply=dup, id=12)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let plan = &planned.plans["f"];
    let calls: Vec<_> = plan
        .order
        .iter()
        .filter(|&&n| matches!(body.get_node(n).payload, NodePayload::Invoke { .. }))
        .map(|n| &plan.scratch_plan.call_sites[n])
        .collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].pointer_array_offset.is_some());
    for call in &calls[1..] {
        assert_eq!(call.pointer_array_offset, calls[0].pointer_array_offset);
        assert_eq!(call.scalar_operand_offsets, calls[0].scalar_operand_offsets);
    }
    assert_eq!(calls[0].output_offset, calls[1].output_offset);
    assert_ne!(calls[1].output_offset, calls[2].output_offset);
    assert_eq!(plan.scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(
        compiler.run_ir_values(&[IrValue::make_ubits(8, 42)?, IrValue::bool(true)])?,
        IrValue::parse_typed("[[bits[8]:42, bits[8]:42], [bits[8]:213, bits[8]:213]]")?
    );
    Ok(())
}

/// Each old array must be read at an index obtained from the other's new
/// value. Breaking the cycle with the smaller copy saves the larger one.
#[test]
fn competing_updates_preserve_the_larger_reuse() -> Result {
    let ir = r#"package storage
top fn f(x: bits[2] id=1, y: bits[2] id=2, i: bits[1] id=3) -> bits[2] {
  large: bits[2][4] = array(x, y, y, y, id=4)
  small: bits[2][2] = array(x, y, id=5)
  updated_large: bits[2][4] = array_update(large, x, indices=[i], id=6)
  updated_small: bits[2][2] = array_update(small, y, indices=[i], id=7)
  li: bits[2] = array_index(updated_small, indices=[i], id=8)
  si: bits[2] = array_index(updated_large, indices=[i], id=9)
  l: bits[2] = array_index(large, indices=[li], id=10)
  s: bits[2] = array_index(small, indices=[si], id=11)
  left: bits[2] = not(l, id=12)
  right: bits[2] = not(s, id=13)
  ret both: bits[2] = xor(left, right, id=14)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
        let plan = &planned.plans["f"];
        let updates: Vec<_> = plan
            .order
            .iter()
            .filter(|n| plan.scratch_plan.reuse.contains_key(n))
            .map(|&n| body.get_node(n).text_id)
            .collect();
        assert_eq!(updates, [6]);
        let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, schedule)?;
        assert_eq!(compiler.run_u64(&[0, 1, 0])?, 1);
    }
    Ok(())
}

/// The invoke's result feeds another update and a deferred read. All three
/// array versions can use the original two-byte temporary.
#[test]
fn invoke_updates_owned_scratch_without_an_extra_result_buffer() -> Result {
    let ir = r#"package storage
fn set(i: bits[1] id=1, a: bits[8][2] id=2, v: bits[8] id=3) -> bits[8][2] {
  ret result: bits[8][2] = array_update(a, v, indices=[i], id=4)
}
top fn f(x: bits[8] id=5, y: bits[8] id=6, i: bits[1] id=7) -> bits[8] {
  original: bits[8][2] = array(x, y, id=8)
  changed: bits[8][2] = invoke(i, original, y, to_apply=set, id=9)
  j: bits[1] = not(i, id=10)
  final_array: bits[8][2] = array_update(changed, x, indices=[j], id=11)
  zero: bits[1] = literal(value=0, id=12)
  ret first: bits[8] = array_index(final_array, indices=[zero], id=13)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(
        planned.plans["set"].abi.outputs[0].location,
        OutputLocation::InPlace(1)
    );
    let scratch = &planned.plans["f"].scratch_plan;
    assert_eq!(scratch.reuse.len(), 2);
    assert_eq!(planned.scratch_byte_count, 2);
    assert!(
        scratch
            .call_sites
            .values()
            .all(|call| call.output_offset.is_none())
    );
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(compiler.run_u64(&[17, 42, 0])?, 42);
    assert_eq!(compiler.run_u64(&[17, 42, 1])?, 17);
    Ok(())
}

/// Using the same function as a loop body forces a pointer-table call. Its
/// scalar operand borrows a row that the first update will overwrite.
#[test]
fn pointer_table_invoke_captures_scalar_before_overwrite() -> Result {
    let ir = r#"package storage
fn set(i: bits[1] id=1, a: bits[8][2] id=2, v: bits[8] id=3) -> bits[8][2] {
  zero: bits[1] = literal(value=0, id=4)
  value: bits[8] = literal(value=7, id=5)
  overwritten: bits[8][2] = array_update(a, value, indices=[zero], id=6)
  ret result: bits[8][2] = array_update(overwritten, v, indices=[i], id=7)
}
top fn f(x: bits[8] id=8, y: bits[8] id=9) -> bits[8] {
  original: bits[8][2] = array(x, y, id=10)
  first: bits[1] = literal(value=0, id=11)
  second: bits[1] = literal(value=1, id=12)
  old: bits[8] = array_index(original, indices=[first], id=13)
  changed: bits[8][2] = invoke(second, original, old, to_apply=set, id=14)
  carried: bits[8][2] = counted_for(changed, trip_count=0, stride=1, body=set, invariant_args=[y], id=15)
  ret result: bits[8] = array_index(carried, indices=[second], id=16)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let callee = &planned.plans["set"];
    assert!(callee.abi.uses_pointer_table());
    assert_eq!(
        callee.abi.outputs[0].location,
        OutputLocation::OutputBuffer { offset: 0 }
    );
    assert_eq!(callee.writes.reusable_input, Some(1));
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(compiler.run_u64(&[17, 42])?, 17);
    Ok(())
}

/// A second argument is a view of the old array. Even though its last use
/// is the invoke, the callee needs the old row after it writes that row.
#[test]
fn overlapping_row_argument_forces_a_disjoint_result() -> Result {
    let ir = r#"package storage
fn set(a: bits[8][2][2] id=1, v: bits[8][2] id=2) -> bits[8][2][2] {
  first: bits[1] = literal(value=0, id=3)
  second: bits[1] = literal(value=1, id=4)
  zeros: bits[8][2] = literal(value=[0,0], id=5)
  overwritten: bits[8][2][2] = array_update(a, zeros, indices=[first], id=6)
  ret result: bits[8][2][2] = array_update(overwritten, v, indices=[second], id=7)
}
top fn f(x: bits[8] id=8, y: bits[8] id=9) -> bits[8] {
  row: bits[8][2] = array(x, y, id=10)
  original: bits[8][2][2] = array(row, row, id=11)
  first: bits[1] = literal(value=0, id=12)
  second: bits[1] = literal(value=1, id=13)
  view: bits[8][2] = array_index(original, indices=[first], id=14)
  changed: bits[8][2][2] = invoke(original, view, to_apply=set, id=15)
  ret result: bits[8] = array_index(changed, indices=[second, first], id=16)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(
        planned.plans["set"].abi.outputs[0].location,
        OutputLocation::InPlace(0)
    );
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(compiler.run_u64(&[17, 42])?, 17);
    Ok(())
}

/// A repeated operand, then a deferred read of an older version, both
/// require copies. A distinct whole-array argument is safe on the last call.
#[test]
fn invoke_requires_an_exclusive_last_read() -> Result {
    let ir = r#"package storage
fn set(a: bits[8][2] id=1, b: bits[8][2] id=2) -> bits[8][2] {
  first: bits[1] = literal(value=0, id=3)
  second: bits[1] = literal(value=1, id=4)
  value: bits[8] = array_index(b, indices=[second], id=5)
  ret result: bits[8][2] = array_update(a, value, indices=[first], id=6)
}
top fn f(x: bits[8] id=7, y: bits[8] id=8) -> bits[8] {
  original: bits[8][2] = array(x, y, id=9)
  a: bits[8][2] = invoke(original, original, to_apply=set, id=10)
  first: bits[1] = literal(value=0, id=11)
  earlier: bits[8] = array_index(a, indices=[first], id=12)
  other: bits[8][2] = array(y, x, id=13)
  b: bits[8][2] = invoke(a, other, to_apply=set, id=14)
  c: bits[8][2] = invoke(b, other, to_apply=set, id=15)
  later: bits[8] = array_index(c, indices=[first], id=16)
  ret difference: bits[8] = xor(earlier, later, id=17)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let plan = &planned.plans["f"];
    let reuse: Vec<_> = plan
        .order
        .iter()
        .filter(|n| plan.scratch_plan.reuse.contains_key(n))
        .map(|&n| body.get_node(n).text_id)
        .collect();
    assert_eq!(reuse, [15]);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(compiler.run_u64(&[17, 42])?, 17 ^ 42);
    Ok(())
}
