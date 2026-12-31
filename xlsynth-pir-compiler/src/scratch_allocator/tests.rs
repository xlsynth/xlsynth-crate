// SPDX-License-Identifier: Apache-2.0

//! Exercise scheduling and scratch ownership, usually on the original graph
//! so PIR optimizations cannot simplify away the memory operations under test.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;

use crate::call_abi::{
    ArgumentId, CallAbi, InputLocation, InputSource, NativeArgument, OutputDestination,
    OutputLocation,
};
use crate::fused_graph::FusedOp;
use crate::{Body, CompiledFunction, NodeSchedule, plan_reachable_functions};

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
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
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
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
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
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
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
        let compiler = CompiledFunction::compile_prepared(
            &pkg,
            body.as_function().expect("test top"),
            schedule,
        )?;
        assert_eq!(compiler.run_u64(&[0, 1, 0])?, 1);
    }
    Ok(())
}

/// Both projections point inside one scratch allocation. The tuple can be
/// consumed when its last read is an update of a nested row, even though the
/// row starts at a nonzero offset and is smaller than the original tuple.
#[test]
fn update_through_a_dead_projection_extends_the_backing_slot() -> Result {
    let ir = r#"package storage
top fn f(a: bits[8][2] id=1, b: bits[8][2] id=2, i: bits[1] id=3) -> bits[8] {
  pair: (bits[8][2], bits[8][2]) = tuple(a, b, id=4)
  row: bits[8][2] = tuple_index(pair, index=1, id=5)
  v: bits[8] = array_index(a, indices=[i], id=6)
  updated: bits[8][2] = array_update(row, v, indices=[i], id=7)
  other: bits[8][2][2] = array(b, b, id=8)
  x: bits[8] = array_index(other, indices=[i, i], id=9)
  y: bits[8] = array_index(updated, indices=[i], id=10)
  ret sum: bits[8] = add(x, y, id=11)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    assert_eq!(planned.scratch_byte_count, 8);
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    assert_eq!(
        compiler.run_ir_values(&[
            IrValue::parse_typed("[bits[8]:17, bits[8]:29]")?,
            IrValue::parse_typed("[bits[8]:41, bits[8]:53]")?,
            IrValue::bool(true),
        ])?,
        IrValue::make_ubits(8, 82)?
    );
    Ok(())
}

/// The tuple preloads its scalar operand before writing the destination.
/// The preceding update still cannot mutate that operand's backing array.
#[test]
fn last_scalar_preload_blocks_the_preceding_update() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> (bits[8], bits[8][2]) {
  a: bits[8][2] = array(x, y, id=4)
  previous: bits[8] = array_index(a, indices=[i], id=5)
  changed: bits[8][2] = array_update(a, x, indices=[i], id=6)
  ret both: (bits[8], bits[8][2]) = tuple(previous, changed, id=7)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    assert_eq!(
        compiler.run_ir_values(&[
            IrValue::make_ubits(8, 17)?,
            IrValue::make_ubits(8, 29)?,
            IrValue::bool(true),
        ])?,
        IrValue::parse_typed("(bits[8]:29, [bits[8]:17, bits[8]:17])")?
    );
    Ok(())
}

/// A scalar select loads its arm before the update. Reusing the old array
/// is safe even if the selected scalar remains live through the update.
#[test]
fn scalar_select_finishes_reading_its_array() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> bits[8] {
  a: bits[8][2] = array(x, y, id=4)
  previous: bits[8] = array_index(a, indices=[i], id=5)
  selected: bits[8] = sel(i, cases=[x, previous], id=6)
  changed: bits[8][2] = array_update(a, x, indices=[i], id=7)
  current: bits[8] = array_index(changed, indices=[i], id=8)
  ret diff: bits[8] = xor(selected, current, id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    assert_eq!(compiler.scratch_byte_count(), 2);
    assert_eq!(compiler.run_u64(&[42, 17, 1])?, 42 ^ 17);
    Ok(())
}

/// The two independent traces share a token, so data dependencies alone
/// would allow their reversal. The effect edge must defeat the preference
/// for reading the old array before updating it.
#[test]
fn effect_order_wins_over_scratch_reuse() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> bits[8] {
  t: token = after_all(id=4)
  a: bits[8][2] = array(x, y, id=5)
  changed: bits[8][2] = array_update(a, x, indices=[i], id=6)
  current: bits[8] = array_index(changed, indices=[i], id=7)
  first: token = trace(t, i, format="current={:u}", data_operands=[current], verbosity=0, id=8)
  previous: bits[8] = array_index(a, indices=[i], id=9)
  second: token = trace(t, i, format="previous={:u}", data_operands=[previous], verbosity=0, id=10)
  ret result: bits[8] = identity(x, id=11)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    let result = compiler.run_ir_values_with_events(
        &[
            IrValue::make_ubits(8, 42)?,
            IrValue::make_ubits(8, 17)?,
            IrValue::bool(true),
        ],
        crate::ExecutionOptions::collect_all(),
    )?;
    let messages: Vec<_> = result
        .events
        .trace_messages
        .iter()
        .map(|t| t.message.as_str())
        .collect();
    assert_eq!(messages, ["current=42", "previous=17"]);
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
    let mut planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let CallAbi::Function(callee) = &planned.plans["set"].abi else {
        panic!("expected a direct function")
    };
    assert_eq!(
        callee.parameters[1],
        InputLocation::ByPointer(ArgumentId(1))
    );
    assert_eq!(callee.result, OutputLocation::ByPointer(ArgumentId(1)));
    assert_eq!(callee.native.arguments.len(), 3);
    assert!(matches!(
        callee.native.arguments[1],
        NativeArgument::InPlaceBuffer {
            source: InputSource::FunctionArgument(1),
            destination: OutputDestination::FunctionResult,
            ..
        }
    ));
    let scratch = &planned.plans["f"].scratch_plan;
    assert_eq!(scratch.reuse.len(), 2);
    assert_eq!(planned.scratch_byte_count, 2);
    assert!(
        scratch
            .call_sites
            .values()
            .all(|call| call.output_offset.is_none())
    );
    // A shared input must point back to the very same result argument.
    let abi = &mut planned.plans.get_mut("set").unwrap().abi;
    let CallAbi::Function(callee) = abi else {
        panic!("expected a direct function")
    };
    callee.result = OutputLocation::ByPointer(ArgumentId(0));
    assert!(abi.verify().is_err());

    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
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
    assert!(callee.abi.native().uses_pointer_table());
    assert_eq!(callee.abi.in_place_input(), None);
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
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
    assert_eq!(planned.plans["set"].abi.in_place_input(), Some(0));
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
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
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    assert_eq!(compiler.run_u64(&[17, 42])?, 17 ^ 42);
    Ok(())
}

/// Both spellings lower to a guarded second write. Its predicate is a
/// deferred load from the very element the first write clears.
#[test]
fn in_place_callee_captures_the_original_guard_before_writing() -> Result {
    for guarded_write in [
        r#"  changed: bits[1][2] = array_update(cleared, one, indices=[one], id=6)
  ret result: bits[1][2] = sel(enabled, cases=[cleared, changed], id=7)"#,
        r#"  held: bits[1] = array_index(cleared, indices=[one], id=6)
  next: bits[1] = sel(enabled, cases=[held, one], id=7)
  ret result: bits[1][2] = array_update(cleared, next, indices=[one], id=8)"#,
    ] {
        let ir = format!(
            r#"package guarded
fn update(a: bits[1][2] id=1) -> bits[1][2] {{
  zero: bits[1] = literal(value=0, id=2)
  one: bits[1] = literal(value=1, id=3)
  enabled: bits[1] = array_index(a, indices=[zero], id=4)
  cleared: bits[1][2] = array_update(a, zero, indices=[zero], id=5)
{guarded_write}
}}
top fn f(x: bits[1] id=9, y: bits[1] id=10) -> bits[2] {{
  original: bits[1][2] = array(x, y, id=11)
  result: bits[1][2] = invoke(original, to_apply=update, id=12)
  zero: bits[1] = literal(value=0, id=13)
  one: bits[1] = literal(value=1, id=14)
  a: bits[1] = array_index(result, indices=[zero], id=15)
  b: bits[1] = array_index(result, indices=[one], id=16)
  ret bits_out: bits[2] = concat(a, b, id=17)
}}"#
        );
        let pkg = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let top = pkg.get_top_fn().expect("test top");
        for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
            let planned = plan_reachable_functions(Some(&pkg), Body::Function(top), schedule)?;
            let update = &planned.plans["update"];
            assert_eq!(update.abi.in_place_input(), Some(0));
            assert!(update.graph.has_fusions());
            assert_eq!(update.scratch_plan.reuse.len(), 2);
            assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
            let compiler = CompiledFunction::compile_prepared(&pkg, top, schedule)?;
            for x in 0..=1 {
                for y in 0..=1 {
                    assert_eq!(compiler.run_u64(&[x, y])?, x | y);
                }
            }
        }
    }
    Ok(())
}

/// The wrapper forwards an owned buffer through two direct calls. A scalar
/// borrowed from the original row must be captured before the first call.
#[test]
fn guarded_callee_captures_reads_before_nested_updates() -> Result {
    let ir = r#"package nested
fn set(a: bits[8][2] id=1, i: bits[1] id=2, x: bits[8] id=3) -> bits[8][2] {
  ret changed: bits[8][2] = array_update(a, x, indices=[i], id=4)
}
fn replace(a: bits[8][2] id=5, en: bits[1] id=6, x: bits[8] id=7) -> bits[8][2] {
  zero: bits[1] = literal(value=0, id=8)
  one: bits[1] = literal(value=1, id=9)
  old: bits[8] = array_index(a, indices=[zero], id=10)
  first: bits[8][2] = invoke(a, zero, x, to_apply=set, id=11)
  second: bits[8][2] = invoke(first, one, old, to_apply=set, id=12)
  ret held: bits[8][2] = sel(en, cases=[second, a], id=13)
}
top fn f(x: bits[8] id=14, y: bits[8] id=15, en: bits[1] id=16) -> bits[16] {
  original: bits[8][2] = array(x, y, id=17)
  updated: bits[8][2] = invoke(original, en, y, to_apply=replace, id=18)
  first: bits[1] = literal(value=0, id=19)
  second: bits[1] = literal(value=1, id=20)
  a: bits[8] = array_index(updated, indices=[first], id=21)
  b: bits[8] = array_index(updated, indices=[second], id=22)
  ret result: bits[16] = concat(a, b, id=23)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
        assert_eq!(planned.plans["replace"].abi.in_place_input(), Some(0));
        assert_eq!(planned.plans["replace"].scratch_plan.reuse.len(), 2);
        assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
        assert_eq!(planned.scratch_byte_count, 2);
        let compiler = CompiledFunction::compile_prepared(
            &pkg,
            body.as_function().expect("test top"),
            schedule,
        )?;
        assert_eq!(compiler.run_u64(&[17, 42, 0])?, 0x2a11);
        assert_eq!(compiler.run_u64(&[17, 42, 1])?, 0x112a);
    }
    Ok(())
}

/// A nested call overwrites the old array only after the deferred load
/// has been consumed. The two array versions then need one scratch slot.
#[test]
fn independent_reader_moves_before_an_in_place_call() -> Result {
    let ir = r#"package storage
fn set(i: bits[1] id=1, a: bits[8][2] id=2, v: bits[8] id=3) -> bits[8][2] {
  ret result: bits[8][2] = array_update(a, v, indices=[i], id=4)
}
top fn f(x: bits[8] id=5, y: bits[8] id=6, i: bits[1] id=7) -> bits[8] {
  original: bits[8][2] = array(x, y, id=8)
  changed: bits[8][2] = invoke(i, original, y, to_apply=set, id=9)
  previous: bits[8] = array_index(original, indices=[i], id=10)
  inverted: bits[8] = not(previous, id=11)
  current: bits[8] = array_index(changed, indices=[i], id=12)
  ret diff: bits[8] = xor(inverted, current, id=13)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let top = pkg.get_top_fn().expect("test top");
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let planned = plan_reachable_functions(Some(&pkg), Body::Function(top), schedule)?;
        assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
        assert_eq!(planned.scratch_byte_count, 2);
        let compiler = CompiledFunction::compile_prepared(&pkg, top, schedule)?;
        assert_eq!(compiler.run_u64(&[42, 7, 0])?, (!42u8 ^ 7) as u64);
        assert_eq!(compiler.run_u64(&[42, 7, 1])?, 255);
    }
    Ok(())
}

/// Selecting the old array suppresses the store, but a called function's
/// trace must still execute when its updated array is discarded.
#[test]
fn guarded_call_cannot_skip_a_trace() -> Result {
    let ir = r#"package storage
fn traced(a: bits[8][2] id=1, v: bits[8] id=2) -> bits[8][2] {
  t: token = after_all(id=3)
  one: bits[1] = literal(value=1, id=4)
  event: token = trace(t, one, format="write={:u}", data_operands=[v], verbosity=0, id=5)
  ret changed: bits[8][2] = array_update(a, v, indices=[one], id=6)
}
fn guarded(a: bits[8][2] id=7, v: bits[8] id=8, en: bits[1] id=9) -> bits[8][2] {
  updated: bits[8][2] = invoke(a, v, to_apply=traced, id=10)
  ret result: bits[8][2] = sel(en, cases=[a, updated], id=11)
}
top fn f(x: bits[8] id=12, y: bits[8] id=13, en: bits[1] id=14) -> bits[8] {
  old: bits[8][2] = array(x, x, id=15)
  result: bits[8][2] = invoke(old, y, en, to_apply=guarded, id=16)
  one: bits[1] = literal(value=1, id=17)
  ret row: bits[8] = array_index(result, indices=[one], id=18)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let top = pkg.get_top_fn().expect("test top");
    let schedule = NodeSchedule::Interpreter;
    let planned = plan_reachable_functions(Some(&pkg), Body::Function(top), schedule)?;
    for name in ["guarded", "traced"] {
        assert_eq!(planned.plans[name].abi.in_place_input(), None);
    }
    let compiler = CompiledFunction::compile_prepared(&pkg, top, schedule)?;
    let result = compiler.run_ir_values_with_events(
        &[
            IrValue::make_ubits(8, 42)?,
            IrValue::make_ubits(8, 17)?,
            IrValue::bool(false),
        ],
        crate::ExecutionOptions::collect_all(),
    )?;
    assert_eq!(result.events.trace_messages.len(), 1);
    assert_eq!(result.events.trace_messages[0].message, "write=17");
    assert_eq!(compiler.run_u64(&[42, 17, 0])?, 42);
    Ok(())
}

/// The updates each compete with a read of the original array at an index
/// determined by the other update. Only the smaller array can be overwritten.
#[test]
fn parameter_copy_yields_to_scratch_reuse() -> Result {
    let ir = r#"package storage
top fn f(large: bits[2][4] id=1, x: bits[2] id=2, y: bits[2] id=3, i: bits[1] id=4) -> bits[2] {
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
        let reused: Vec<_> = plan
            .order
            .iter()
            .filter(|n| plan.scratch_plan.reuse.contains_key(n))
            .map(|&n| body.get_node(n).text_id)
            .collect();
        assert_eq!(reused, [7]);
        let compiler = CompiledFunction::compile_prepared(
            &pkg,
            body.as_function().expect("test top"),
            schedule,
        )?;
        for (x, y, i, expected) in [(0, 1, false, 2), (1, 1, true, 3)] {
            assert_eq!(
                compiler.run_ir_values(&[
                    IrValue::parse_typed("[bits[2]:3, bits[2]:2, bits[2]:1, bits[2]:0]")?,
                    IrValue::make_ubits(2, x)?,
                    IrValue::make_ubits(2, y)?,
                    IrValue::bool(i),
                ])?,
                IrValue::make_ubits(2, expected)?
            );
        }
    }
    Ok(())
}

/// Both input edges of add consume the same deferred read. Scheduling add
/// must release the update once and preserve the original scalar.
#[test]
fn duplicate_operands_release_the_last_read() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> bits[8] {
  old: bits[8][2] = array(x, y, id=4)
  changed: bits[8][2] = array_update(old, y, indices=[i], id=5)
  current: bits[8] = array_index(changed, indices=[i], id=6)
  previous: bits[8] = array_index(old, indices=[i], id=7)
  doubled: bits[8] = add(previous, previous, id=8)
  ret diff: bits[8] = xor(current, doubled, id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
        assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
        let compiler = CompiledFunction::compile_prepared(
            &pkg,
            body.as_function().expect("test top"),
            schedule,
        )?;
        assert_eq!(compiler.run_u64(&[42, 17, 0])?, 17 ^ 84);
        assert_eq!(compiler.run_u64(&[42, 17, 1])?, 17 ^ 34);
    }
    Ok(())
}

/// The deferred lookup uses an index borrowed from another array. Writing
/// the new index before the first trace must preserve the second trace's key.
#[test]
fn deferred_index_survives_ordered_traces() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> bits[8] {
  t: token = after_all(id=4)
  zero: bits[1] = literal(value=0, id=5)
  keys: bits[1][2] = array(i, zero, id=6)
  data: bits[8][2] = array(x, y, id=7)
  key: bits[1] = array_index(keys, indices=[i], id=8)
  previous: bits[8] = array_index(data, indices=[key], id=9)
  changed: bits[1][2] = array_update(keys, i, indices=[i], id=10)
  new_key: bits[1] = array_index(changed, indices=[i], id=11)
  current: bits[8] = array_index(data, indices=[new_key], id=12)
  first: token = trace(t, i, format="current={:u}", data_operands=[current], verbosity=0, id=13)
  second: token = trace(first, i, format="previous={:u}", data_operands=[previous], verbosity=0, id=14)
  ret result: bits[8] = identity(x, id=15)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let compiler = CompiledFunction::compile_prepared(
            &pkg,
            body.as_function().expect("test top"),
            schedule,
        )?;
        let result = compiler.run_ir_values_with_events(
            &[
                IrValue::make_ubits(8, 42)?,
                IrValue::make_ubits(8, 17)?,
                IrValue::bool(true),
            ],
            crate::ExecutionOptions::collect_all(),
        )?;
        let messages: Vec<_> = result
            .events
            .trace_messages
            .iter()
            .map(|t| t.message.as_str())
            .collect();
        assert_eq!(messages, ["current=17", "previous=42"]);
    }
    Ok(())
}

/// Both events become ready when i is scheduled. The scalar policy favors
/// the outer trace over producing a scalar return. A scratch-release bonus
/// would run the nested trace first because the call consumes the array.
#[test]
fn transitive_invoke_preserves_pressure_aware_event_order() -> Result {
    let ir = r#"package storage
fn leaf(a: bits[8][2] id=1, i: bits[1] id=2) -> bits[8] {
  t: token = after_all(id=3)
  v: bits[8] = array_index(a, indices=[i], id=4)
  event: token = trace(t, i, format="inner={:u}", data_operands=[v], verbosity=0, id=5)
  ret result: bits[8] = identity(v, id=6)
}
fn middle(a: bits[8][2] id=7, i: bits[1] id=8) -> bits[8] {
  ret result: bits[8] = invoke(a, i, to_apply=leaf, id=9)
}
top fn f(x: bits[8] id=10, i: bits[1] id=11) -> bits[8] {
  t: token = after_all(id=12)
  a: bits[8][2] = array(x, x, id=13)
  event: token = trace(t, i, format="outer={:u}", data_operands=[i], verbosity=0, id=14)
  ret result: bits[8] = invoke(a, i, to_apply=middle, id=15)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::PressureAware,
    )?;
    let result = compiler.run_ir_values_with_events(
        &[IrValue::make_ubits(8, 42)?, IrValue::bool(true)],
        crate::ExecutionOptions::collect_all(),
    )?;
    let messages: Vec<_> = result
        .events
        .trace_messages
        .iter()
        .map(|t| t.message.as_str())
        .collect();
    assert_eq!(messages, ["outer=1", "inner=42"]);
    Ok(())
}

/// The first write needs private storage because the input is borrowed.
/// Subsequent writes share that slot even when they cross a limb or clip.
#[test]
fn wide_slice_update_chain_owns_one_slot() -> Result {
    let ir = r#"package storage
top fn f(x: bits[129] id=1, i: bits[8] id=2, v: bits[8] id=3) -> bits[129] {
  low: bits[8] = literal(value=0, id=4)
  high: bits[8] = literal(value=92, id=5)
  a: bits[129] = bit_slice_update(x, low, v, id=6)
  b: bits[129] = bit_slice_update(a, i, v, id=7)
  c: bits[129] = bit_slice_update(b, high, v, id=8)
  ret result: bits[129] = identity(c, id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
        let plan = &planned.plans["f"];
        let reused: Vec<_> = plan
            .order
            .iter()
            .filter(|n| plan.scratch_plan.reuse.contains_key(n))
            .map(|&n| body.get_node(n).text_id)
            .collect();
        assert_eq!(reused, [7, 8]);
        assert_eq!(planned.scratch_byte_count, 24);
        let compiler = CompiledFunction::compile_prepared(
            &pkg,
            body.as_function().expect("test top"),
            schedule,
        )?;
        for start in [0, 62, 64, 127, 129, 255] {
            let args = [
                IrValue::parse_typed("bits[129]:0x1_1234_5678_9abc_def0_fedc_ba98_7654_3210")?,
                IrValue::make_ubits(8, start)?,
                IrValue::make_ubits(8, 0x5a)?,
            ];
            assert_eq!(
                compiler.run_ir_values(&args)?,
                eval_fn_in_package_value(&pkg, f, &args),
                "start={start}"
            );
        }
    }
    Ok(())
}

/// Both versions reach the return tuple, so the original must survive.
#[test]
fn live_wide_operand_prevents_slice_update_reuse() -> Result {
    let ir = r#"package storage
top fn f(x: bits[64] id=1) -> (bits[128], bits[128]) {
  old: bits[128] = zero_ext(x, new_bit_count=128, id=2)
  start: bits[8] = literal(value=64, id=3)
  new: bits[128] = bit_slice_update(old, start, x, id=4)
  ret both: (bits[128], bits[128]) = tuple(old, new, id=5)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    let args = [IrValue::make_ubits(64, 42)?];
    assert_eq!(
        compiler.run_ir_values(&args)?,
        eval_fn_in_package_value(&pkg, f, &args)
    );
    Ok(())
}

/// A select can borrow the destination. Writing limb 1 would destroy the
/// original limb 1 before its use as the replacement for limb 2.
#[test]
fn wide_slice_update_preserves_overlapping_selected_data() -> Result {
    let ir = r#"package storage
top fn f(x: bits[192] id=1, p: bits[1] id=2, start: bits[65] id=5) -> bits[192] {
  old: bits[192] = not(x, id=3)
  data: bits[192] = sel(p, cases=[x, old], id=4)
  updated: bits[192] = bit_slice_update(old, start, data, id=6)
  ret result: bits[192] = identity(updated, id=7)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    for p in [false, true] {
        for start in [
            "0",
            "1",
            "63",
            "64",
            "65",
            "128",
            "191",
            "192",
            "0x1_0000_0000_0000_0001",
        ] {
            let args = [
                IrValue::parse_typed("bits[192]:0x2_0000_0000_0000_0001")?,
                IrValue::bool(p),
                IrValue::parse_typed(&format!("bits[65]:{start}"))?,
            ];
            assert_eq!(
                compiler.run_ir_values(&args)?,
                eval_fn_in_package_value(&pkg, f, &args),
                "p={p}, start={start}"
            );
        }
    }
    Ok(())
}

/// Both whole-value and replacement selects can reuse one slot. The first
/// write uses a dynamic index, the second an inverted guard and fixed index.
#[test]
fn conditional_updates_share_a_single_scratch_slot() -> Result {
    let array = r#"package storage
top fn f(x: bits[8] id=1, i: bits[8] id=2, p: bits[1] id=3, q: bits[1] id=4) -> bits[8][2] {
  old: bits[8][2] = array(x, x, id=5)
  j: bits[1] = literal(value=1, id=6)
  v: bits[8] = not(x, id=7)
  a: bits[8][2] = array_update(old, v, indices=[i], id=8)
  first: bits[8][2] = sel(p, cases=[old, a], id=9)
  b: bits[8][2] = array_update(first, i, indices=[j], id=10)
  second: bits[8][2] = sel(q, cases=[b, first], id=11)
  ret result: bits[8][2] = identity(second, id=12)
}"#;
    let bits = r#"package storage
top fn f(x: bits[8] id=1, i: bits[8] id=2, p: bits[1] id=3, q: bits[1] id=4) -> bits[129] {
  old: bits[129] = zero_ext(x, new_bit_count=129, id=5)
  j: bits[6] = literal(value=63, id=6)
  v: bits[8] = not(x, id=7)
  a: bits[129] = bit_slice_update(old, i, v, id=8)
  first: bits[129] = sel(p, cases=[old, a], id=9)
  b: bits[129] = bit_slice_update(first, j, x, id=10)
  second: bits[129] = sel(q, cases=[b, first], id=11)
  ret result: bits[129] = identity(second, id=12)
}"#;
    let array_replacement = r#"package storage
top fn f(x: bits[8] id=1, i: bits[8] id=2, p: bits[1] id=3, q: bits[1] id=4) -> bits[8][2] {
  old: bits[8][2] = array(x, x, id=5)
  j: bits[1] = literal(value=1, id=6)
  v: bits[8] = not(x, id=7)
  prior: bits[8] = array_index(old, indices=[i], id=13)
  a: bits[8] = sel(p, cases=[prior, v], id=8)
  first: bits[8][2] = array_update(old, a, indices=[i], id=9)
  current: bits[8] = array_index(first, indices=[j], id=14)
  b: bits[8] = sel(q, cases=[i, current], id=10)
  second: bits[8][2] = array_update(first, b, indices=[j], id=11)
  ret result: bits[8][2] = identity(second, id=12)
}"#;
    let bits_replacement = r#"package storage
top fn f(x: bits[8] id=1, i: bits[8] id=2, p: bits[1] id=3, q: bits[1] id=4) -> bits[129] {
  old: bits[129] = zero_ext(x, new_bit_count=129, id=5)
  j: bits[6] = literal(value=63, id=6)
  v: bits[8] = not(x, id=7)
  prior: bits[8] = dynamic_bit_slice(old, i, width=8, id=13)
  a: bits[8] = sel(p, cases=[prior, v], id=8)
  first: bits[129] = bit_slice_update(old, i, a, id=9)
  current: bits[8] = bit_slice(first, start=63, width=8, id=14)
  b: bits[8] = sel(q, cases=[x, current], id=10)
  second: bits[129] = bit_slice_update(first, j, b, id=11)
  ret result: bits[129] = identity(second, id=12)
}"#;
    for (ir, bytes) in [
        (array, 2),
        (bits, 24),
        (array_replacement, 2),
        (bits_replacement, 24),
    ] {
        let pkg = Parser::new(ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let f = pkg.get_top_fn().expect("test top");
        let body = Body::Function(f);
        for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
            let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
            let plan = &planned.plans["f"];
            assert_eq!(planned.scratch_byte_count, bytes);
            let mut reuse = Vec::new();
            let mut scheduled = std::collections::HashSet::new();
            for &n in &plan.order {
                let id = body.get_node(n).text_id;
                assert!(!matches!(id, 8 | 10 | 13 | 14), "unfused node {id}");
                let op = plan.graph.op(n);
                assert_eq!(
                    matches!(op, FusedOp::ConditionalUpdate(_)),
                    matches!(id, 9 | 11)
                );
                // Every effective operand, including the predicate, must
                // precede its user. Neither spelling needs the hold read.
                let args = op.operands();
                for arg in &args {
                    assert!(scheduled.contains(arg), "missing dependency for {id}");
                }
                scheduled.insert(n);
                if id == 9 {
                    let mut ids: Vec<_> = args.iter().map(|&r| body.get_node(r).text_id).collect();
                    ids.sort_unstable();
                    assert_eq!(ids, [2, 3, 5, 7]);
                }
                if let Some(&source) = plan.scratch_plan.reuse.get(&n) {
                    assert_eq!(op.in_place_update_operand(), Some(source));
                    assert!(op.needs_destination_buffer());
                    assert!(op.borrowed_operands().is_empty());
                    reuse.push((id, body.get_node(source).text_id));
                }
            }
            assert_eq!(reuse, [(9, 5), (11, 9)]);
            let compiler = CompiledFunction::compile_prepared(
                &pkg,
                body.as_function().expect("test top"),
                schedule,
            )?;
            for i in [0, 1, 2, 62, 63, 64, 125, 128, 129, 255] {
                for (p, q) in [(false, false), (false, true), (true, false), (true, true)] {
                    let args = [
                        IrValue::make_ubits(8, 0xa5)?,
                        IrValue::make_ubits(8, i)?,
                        IrValue::bool(p),
                        IrValue::bool(q),
                    ];
                    assert_eq!(
                        compiler.run_ir_values(&args)?,
                        eval_fn_in_package_value(&pkg, f, &args),
                        "i={i}, p={p}, q={q}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// The guard controls the store. The replacement's assertion must fire
/// exactly once even when the original array is selected.
#[test]
fn guarded_write_preserves_replacement_effects() -> Result {
    let ir = r#"package storage
fn checked(x: bits[1] id=1) -> bits[1] {
  t: token = after_all(id=2)
  check: token = assert(t, x, message="bad input", label="replacement", id=3)
  ret value: bits[1] = not(x, id=4)
}
top fn f(x: bits[1] id=5, p: bits[1] id=6) -> bits[1][2] {
  old: bits[1][2] = array(x, x, id=7)
  i: bits[1] = literal(value=1, id=8)
  v: bits[1] = invoke(x, to_apply=checked, id=9)
  updated: bits[1][2] = array_update(old, v, indices=[i], id=10)
  ret result: bits[1][2] = sel(p, cases=[old, updated], id=11)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_verify_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let schedule = NodeSchedule::PressureAware;
    let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
    let graph = &planned.plans["f"].graph;
    let FusedOp::ConditionalUpdate(write) = graph.op(f.ret_node_ref.unwrap()) else {
        panic!("expected conditional array update");
    };
    assert_eq!(write.predicate, f.params[1]);
    assert!(write.when_true);
    let compiler = CompiledFunction::compile_prepared(&pkg, f, schedule)?;
    for p in [false, true] {
        let args = [IrValue::bool(false), IrValue::bool(p)];
        let result =
            compiler.run_ir_values_with_events(&args, crate::ExecutionOptions::collect_all())?;
        let expected = IrValue::make_array(&[IrValue::bool(false), IrValue::bool(p)])?;
        assert_eq!(result.value, expected);
        assert_eq!(result.events.assertion_failures.len(), 1);
        assert_eq!(result.events.assertion_failures[0].node_text_id, 3);
    }
    Ok(())
}

/// An independent use needs the unconditionally updated result even when
/// the guard is false. The select must not absorb the write.
#[test]
fn shared_update_survives_a_disabled_guard() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, p: bits[1] id=2) -> (bits[8][2], bits[8][2]) {
  old: bits[8][2] = array(x, x, id=3)
  index: bits[1] = literal(value=1, id=4)
  v: bits[8] = not(x, id=5)
  changed: bits[8][2] = array_update(old, v, indices=[index], id=6)
  chosen: bits[8][2] = sel(p, cases=[old, changed], id=7)
  ret both: (bits[8][2], bits[8][2]) = tuple(chosen, changed, id=8)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let plan = &planned.plans["f"];
    assert!(plan.order.iter().any(|&n| body.get_node(n).text_id == 6));
    assert!(!plan.graph.has_fusions());
    assert!(plan.scratch_plan.reuse.is_empty());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    for p in [false, true] {
        let args = [IrValue::make_ubits(8, 42)?, IrValue::bool(p)];
        assert_eq!(
            compiler.run_ir_values(&args)?,
            eval_fn_in_package_value(&pkg, f, &args)
        );
    }
    Ok(())
}

/// Reading another element, array or slice can change the destination even
/// when the new data is disabled. None of those reads represents a hold.
#[test]
fn replacement_guard_requires_the_same_source_and_location() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[8] id=3, j: bits[8] id=4, p: bits[1] id=5) -> (bits[8][2], bits[129]) {
  a: bits[8][2] = array(x, y, id=6)
  b: bits[8][2] = array(y, x, id=7)
  ai: bits[8] = array_index(a, indices=[i], id=8)
  v1: bits[8] = sel(p, cases=[ai, y], id=9)
  a1: bits[8][2] = array_update(a, v1, indices=[j], id=10)
  bi: bits[8] = array_index(b, indices=[i], id=11)
  v2: bits[8] = sel(p, cases=[bi, x], id=12)
  a2: bits[8][2] = array_update(a1, v2, indices=[i], id=13)
  bits0: bits[129] = zero_ext(x, new_bit_count=129, id=14)
  low: bits[8] = dynamic_bit_slice(bits0, i, width=8, id=15)
  v3: bits[8] = sel(p, cases=[low, y], id=16)
  bits1: bits[129] = bit_slice_update(bits0, j, v3, id=17)
  byte: bits[8] = bit_slice(bits1, start=0, width=8, id=18)
  v4: bits[8] = sel(p, cases=[byte, y], id=19)
  one: bits[8] = literal(value=1, id=20)
  bits2: bits[129] = bit_slice_update(bits1, one, v4, id=21)
  ret both: (bits[8][2], bits[129]) = tuple(a2, bits2, id=22)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let plan = &planned.plans["f"];
    assert!(!plan.graph.has_fusions());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    for p in [false, true] {
        let args = [
            IrValue::make_ubits(8, 0xa5)?,
            IrValue::make_ubits(8, 0x2c)?,
            IrValue::make_ubits(8, 0)?,
            IrValue::make_ubits(8, 1)?,
            IrValue::bool(p),
        ];
        assert_eq!(
            compiler.run_ir_values(&args)?,
            eval_fn_in_package_value(&pkg, f, &args)
        );
    }
    Ok(())
}

/// The guard can skip its hold read, but the return tuple still needs that
/// scalar. Its deferred load keeps the underlying array live past the write.
#[test]
fn guarded_replacement_preserves_a_shared_read() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, p: bits[1] id=2) -> (bits[8], bits[8][2]) {
  old: bits[8][2] = array(x, x, id=3)
  index: bits[1] = literal(value=1, id=4)
  previous: bits[8] = array_index(old, indices=[index], id=5)
  v: bits[8] = not(x, id=6)
  replacement: bits[8] = sel(p, cases=[previous, v], id=7)
  changed: bits[8][2] = array_update(old, replacement, indices=[index], id=8)
  ret both: (bits[8], bits[8][2]) = tuple(previous, changed, id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::Interpreter)?;
    let plan = &planned.plans["f"];
    let result = plan.graph.op(f.ret_node_ref.unwrap());
    let operands = result.operands();
    let &[previous, changed] = operands.as_slice() else {
        panic!("expected a tuple containing the previous value and updated array");
    };
    assert!(plan.order.contains(&previous));
    assert!(matches!(
        plan.graph.op(changed),
        FusedOp::ConditionalUpdate(_)
    ));
    assert!(result.reads_operand_before_writing_destination(previous));
    assert!(!result.reads_operand_before_writing_destination(changed));
    assert!(plan.scratch_plan.reuse.is_empty());
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::Interpreter,
    )?;
    for p in [false, true] {
        let args = [IrValue::make_ubits(8, 42)?, IrValue::bool(p)];
        assert_eq!(
            compiler.run_ir_values(&args)?,
            eval_fn_in_package_value(&pkg, f, &args)
        );
    }
    Ok(())
}

/// Run the JIT optimizer before planning so all three select spellings must
/// reach the same guarded write, including at the last bit of a partial word.
#[test]
fn canonicalized_selects_fuse_one_bit_updates() -> Result {
    for (select, when_true) in [
        ("sel(p, cases=[old, updated], id=6)", true),
        ("sel(p, cases=[old], default=updated, id=6)", true),
        ("priority_sel(p, cases=[updated], default=old, id=6)", true),
        ("sel(p, cases=[updated, old], id=6)", false),
        ("sel(p, cases=[updated], default=old, id=6)", false),
        ("priority_sel(p, cases=[old], default=updated, id=6)", false),
    ] {
        let ir = format!(
            r#"package storage
top fn f(old: bits[129] id=1, i: bits[8] id=2, p: bits[1] id=3, v: bits[1] id=4) -> bits[129] {{
  updated: bits[129] = bit_slice_update(old, i, v, id=5)
  ret result: bits[129] = {select}
}}"#
        );
        let pkg = Parser::new(&ir)
            .parse_and_verify_package()
            .map_err(|e| e.to_string())?;
        let f = pkg.get_top_fn().expect("test top");
        let optimized = crate::optimize_package_for_jit(Some(&pkg), f)?;
        let top = optimized.get_top_fn().expect("optimized top");
        let body = Body::Function(top);
        let schedule = NodeSchedule::PressureAware;
        let planned = plan_reachable_functions(Some(&optimized), body, schedule)?;
        let graph = &planned.plans["f"].graph;
        let FusedOp::ConditionalUpdate(write) = graph.op(top.ret_node_ref.unwrap()) else {
            panic!("expected conditional bit-slice update for {select}");
        };
        assert_eq!(write.predicate, top.params[2], "{select}");
        assert_eq!(write.when_true, when_true, "{select}");
        let compiler = CompiledFunction::compile_prepared(&optimized, top, schedule)?;
        for i in [63, 64, 128, 129] {
            for p in [false, true] {
                let args = [
                    IrValue::parse_typed("bits[129]:0x1_0000_0000_0000_0001_8000_0000_0000_0000")?,
                    IrValue::make_ubits(8, i)?,
                    IrValue::bool(p),
                    IrValue::bool(false),
                ];
                assert_eq!(
                    compiler.run_ir_values(&args)?,
                    eval_fn_in_package_value(&pkg, f, &args),
                    "{select}, i={i}, p={p}"
                );
            }
        }
    }
    Ok(())
}

/// An output has its own destination. Even a disabled or out-of-range write
/// must initialize the entire result, including the untouched high word.
#[test]
fn guarded_return_initializes_the_result_buffer() -> Result {
    let ir = r#"package storage
top fn f(x: bits[137] id=1, i: bits[65] id=2, p: bits[1] id=3, v: bits[71] id=4) -> bits[137] {
  changed: bits[137] = bit_slice_update(x, i, v, id=5)
  ret result: bits[137] = sel(p, cases=[x, changed], id=6)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let planned = plan_reachable_functions(Some(&pkg), body, NodeSchedule::PressureAware)?;
    let plan = &planned.plans["f"];
    assert!(matches!(
        plan.graph.op(f.ret_node_ref.unwrap()),
        FusedOp::ConditionalUpdate(_)
    ));
    assert_eq!(planned.scratch_byte_count, 0);
    let compiler = CompiledFunction::compile_prepared(
        &pkg,
        body.as_function().expect("test top"),
        NodeSchedule::PressureAware,
    )?;
    for p in [true, false] {
        for start in [
            "0",
            "63",
            "64",
            "132",
            "136",
            "137",
            "0x1_0000_0000_0000_0000",
        ] {
            let args = [
                IrValue::parse_typed("bits[137]:0x155_affe_f00d_1234_5678_ffff_ffff_aaaa_aaaa")?,
                IrValue::parse_typed(&format!("bits[65]:{start}"))?,
                IrValue::bool(p),
                IrValue::parse_typed("bits[71]:0x7f_0123_4567_89ab_cdef")?,
            ];
            assert_eq!(
                compiler.run_ir_values(&args)?,
                eval_fn_in_package_value(&pkg, f, &args),
                "p={p}, start={start}"
            );
        }
    }
    Ok(())
}

/// Delay an unguarded update until its sibling field has consumed the
/// deferred load from its temporary row. Both arrays can share a slot.
#[test]
fn output_row_waits_for_a_temporary_row_to_die() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, i: bits[1] id=2, y: bits[8] id=3) -> (bits[8][2], bits[8]) {
  initial: bits[8][2] = literal(value=[0, 0], id=4)
  row: bits[8][2] = array_update(initial, x, indices=[i], id=5)
  temporary: bits[8][2] = array(x, y, id=6)
  item: bits[8] = array_index(temporary, indices=[i], id=7)
  inverted: bits[8] = not(item, id=8)
  ret pair: (bits[8][2], bits[8]) = tuple(row, inverted, id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    for schedule in [NodeSchedule::Interpreter, NodeSchedule::PressureAware] {
        let planned = plan_reachable_functions(Some(&pkg), body, schedule)?;
        assert!(!planned.plans["f"].graph.has_fusions());
        assert_eq!(planned.scratch_byte_count, 2);
        let compiler = CompiledFunction::compile_prepared(&pkg, f, schedule)?;
        for i in [false, true] {
            let args = [
                IrValue::make_ubits(8, 17)?,
                IrValue::bool(i),
                IrValue::make_ubits(8, 29)?,
            ];
            assert_eq!(
                compiler.run_ir_values(&args)?,
                eval_fn_in_package_value(&pkg, f, &args)
            );
        }
    }
    Ok(())
}
