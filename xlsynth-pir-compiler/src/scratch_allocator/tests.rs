// SPDX-License-Identifier: Apache-2.0

//! Exercise scheduling and scratch ownership, usually on the original graph
//! so PIR optimizations cannot simplify away the memory operations under test.

use xlsynth_pir::IrValue;
use xlsynth_pir::ir::{Node, NodeGraph, NodePayload};
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;

use crate::fused_graph::{FusedOp, FusedOpRef};
use crate::{Body, PirFunctionCompiler, PlannedFunction, plan_reachable_functions};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// Recover the original PIR nodes in scheduled order, including the
/// original result node for each conditional update.
fn scheduled_nodes<'a>(
    plan: &PlannedFunction<'_>,
    body: &'a NodeGraph,
) -> impl Iterator<Item = (FusedOpRef, &'a Node)> {
    plan.order.iter().map(move |&op| {
        let node = plan.graph.pir_node_ref(op).expect("function operation");
        (op, body.get_node(node))
    })
}

/// Read the old scalar before the first destructive update. Its subsequent
/// users can run on either side of the write.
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let ids: Vec<_> = scheduled_nodes(plan, &body)
        .map(|(_, node)| node.text_id)
        .collect();
    let old_read = ids
        .iter()
        .position(|&id| id == 7)
        .ok_or("missing old read")?;
    let update = ids.iter().position(|&id| id == 5).ok_or("missing update")?;
    assert!(old_read < update);
    assert_eq!(plan.scratch_plan.reuse.len(), 2);
    assert_eq!(planned.scratch_byte_count, 2);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    assert_eq!(planned.scratch_byte_count, 4);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    assert_eq!(compiler.run_u64(&[1, 0, 1])?, 1);
    Ok(())
}

/// The map makes dup a pointer-table call target. All three invokes can share
/// argument staging and a result slot because indexing immediately reads
/// each preceding result into a scalar.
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
  second: bits[8] = array_index(b, indices=[i], id=9)
  z: bits[8] = not(second, id=10)
  c: bits[8][2] = invoke(z, to_apply=dup, id=11)
  d: bits[8][2] = array_update(c, second, indices=[i], id=12)
  ret pairs: bits[8][2][2] = map(d, to_apply=dup, id=13)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let calls: Vec<_> = scheduled_nodes(plan, &body)
        .filter(|(_, node)| matches!(node.payload, NodePayload::Invoke { .. }))
        .map(|(op, _)| &plan.scratch_plan.call_sites[&op])
        .collect();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].pointer_array_offset.is_some());
    for call in &calls[1..] {
        assert_eq!(call.pointer_array_offset, calls[0].pointer_array_offset);
        assert_eq!(call.scalar_operand_offsets, calls[0].scalar_operand_offsets);
    }
    assert_eq!(calls[0].output_offset, calls[1].output_offset);
    assert_eq!(calls[1].output_offset, calls[2].output_offset);
    assert_eq!(plan.scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let updates: Vec<_> = scheduled_nodes(plan, &body)
        .filter(|(op, _)| plan.scratch_plan.reuse.contains_key(op))
        .map(|(_, node)| node.text_id)
        .collect();
    assert_eq!(updates, [6]);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    assert_eq!(compiler.run_u64(&[0, 1, 0])?, 1);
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    assert_eq!(planned.scratch_byte_count, 8);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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

/// The tuple consumes an independent scalar. Its source array can be
/// updated in place as soon as the scalar has been loaded.
#[test]
fn scalar_read_allows_update_before_tuple_construction() -> Result {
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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

/// A scalar arm of a select can outlive the array it was read from.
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
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    assert_eq!(compiler.scratch_byte_count(), 2);
    assert_eq!(compiler.run_u64(&[42, 17, 1])?, 42 ^ 17);
    Ok(())
}

/// A priority select borrows the chosen arm, but reads the wide selector
/// immediately. The selector can be updated while the chosen arm is live.
#[test]
fn priority_select_releases_the_selector_before_the_selected_value() -> Result {
    let cases = ["a"; 65].join(", ");
    let ir = format!(
        r#"package storage
top fn f(x: bits[58] id=1, a: bits[65] id=2, b: bits[65] id=3, i: bits[6] id=4, v: bits[1] id=5) -> (bits[65], bits[65]) {{
  mask: bits[65] = concat(x, i, v, id=6)
  selected: bits[65] = priority_sel(mask, cases=[{cases}], default=b, id=7)
  updated: bits[65] = bit_slice_update(mask, i, v, id=8)
  inverted: bits[65] = not(selected, id=9)
  ret result: (bits[65], bits[65]) = tuple(updated, inverted, id=10)
}}"#
    );
    let pkg = Parser::new(&ir)
        .parse_and_verify_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let ids: Vec<_> = scheduled_nodes(plan, &body)
        .map(|(_, node)| node.text_id)
        .filter(|id| (7..=9).contains(id))
        .collect();
    assert_eq!(ids, [7, 8, 9]);
    assert_eq!(plan.scratch_plan.reuse.len(), 1);
    Ok(())
}

/// Both traces consume the same token. The scheduler can read the previous
/// value first, allowing the conditional write to reuse the array.
#[test]
fn independent_traces_allow_conditional_in_place_updates() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8] id=1, y: bits[8] id=2, i: bits[1] id=3) -> bits[8] {
  t: token = after_all(id=4)
  a: bits[8][2] = array(x, y, id=5)
  changed: bits[8][2] = array_update(a, x, indices=[i], id=6)
  selected: bits[8][2] = sel(i, cases=[a, changed], id=7)
  current: bits[8] = array_index(selected, indices=[i], id=8)
  first: token = trace(t, i, format="current={:u}", data_operands=[current], verbosity=0, id=9)
  previous: bits[8] = array_index(a, indices=[i], id=10)
  second: token = trace(t, i, format="previous={:u}", data_operands=[previous], verbosity=0, id=11)
  ret result: bits[8] = identity(x, id=12)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    assert!(plan.graph.has_fusions());
    assert_eq!(plan.scratch_plan.reuse.len(), 1);
    assert_eq!(plan.scratch_plan.offsets.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    let result = compiler.run_ir_values_with_events(
        &[
            IrValue::make_ubits(8, 42)?,
            IrValue::make_ubits(8, 17)?,
            IrValue::bool(true),
        ],
        crate::ExecutionOptions::collect_all(),
    )?;
    let mut messages: Vec<_> = result
        .events
        .trace_messages
        .iter()
        .map(|t| t.message.as_str())
        .collect();
    messages.sort_unstable();
    assert_eq!(messages, ["current=42", "previous=17"]);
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let reused: Vec<_> = scheduled_nodes(plan, &body)
        .filter(|(op, _)| plan.scratch_plan.reuse.contains_key(op))
        .map(|(_, node)| node.text_id)
        .collect();
    assert_eq!(reused, [7]);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    Ok(())
}

/// Both input edges of add consume the same scalar after the array read.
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    assert_eq!(compiler.run_u64(&[42, 17, 0])?, 17 ^ 84);
    assert_eq!(compiler.run_u64(&[42, 17, 1])?, 17 ^ 34);
    Ok(())
}

/// Updating the index array must preserve the value used by the second trace.
#[test]
fn scalar_index_survives_ordered_traces() -> Result {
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
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    Ok(())
}

/// The outer trace needs the result of the transitive call, so the inner
/// trace must execute first even though the two events use separate tokens.
#[test]
fn transitive_invoke_preserves_data_dependent_trace_order() -> Result {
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
  v: bits[8] = invoke(a, i, to_apply=middle, id=14)
  event: token = trace(t, i, format="outer={:u}", data_operands=[v], verbosity=0, id=15)
  ret result: bits[8] = identity(v, id=16)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    assert_eq!(messages, ["inner=42", "outer=42"]);
    Ok(())
}

/// The second subscript can release j, so it runs before the first. Both
/// read the old row even when the original last reader ran first.
#[test]
fn borrowed_row_waits_for_both_readers() -> Result {
    let ir = r#"package storage
top fn f(a: bits[8][2] id=1, b: bits[8][2] id=2, j: bits[1] id=3, i: bits[1] id=4) -> bits[8] {
  old: bits[8][2][2] = array(a, b, id=5)
  row: bits[8][2] = array_index(old, indices=[i], id=6)
  first: bits[8] = array_index(row, indices=[i], id=7)
  second: bits[8] = array_index(row, indices=[j], id=8)
  changed: bits[8][2][2] = array_update(old, a, indices=[i], id=9)
  current: bits[8] = array_index(changed, indices=[i, i], id=10)
  ret result: bits[8] = xor(first, second, current, id=11)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let ids = scheduled_nodes(plan, &body)
        .map(|(_, node)| node.text_id)
        .collect::<Vec<_>>();
    assert_eq!(planned.scratch_byte_count, 4, "{ids:?}");
    assert_eq!(plan.scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    assert_eq!(
        compiler.run_ir_values(&[
            IrValue::parse_typed("[bits[8]:17, bits[8]:29]")?,
            IrValue::parse_typed("[bits[8]:41, bits[8]:53]")?,
            IrValue::bool(false),
            IrValue::bool(true),
        ])?,
        IrValue::make_ubits(8, 53 ^ 41 ^ 29)?
    );
    Ok(())
}

/// A nested select can borrow either matrix. Both updates must wait until
/// the selected row's final read, even though a occurs on two paths.
#[test]
fn nested_select_releases_each_source_after_its_last_reader() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8][2] id=1, y: bits[8][2] id=2, j: bits[1] id=3, i: bits[1] id=4, p: bits[1] id=5, q: bits[1] id=6) -> bits[8] {
  a: bits[8][2][2] = array(x, y, id=7)
  b: bits[8][2][2] = array(y, x, id=8)
  pick: bits[8][2][2] = sel(p, cases=[a, b], id=9)
  selected: bits[8][2][2] = sel(q, cases=[pick, a], id=10)
  row: bits[8][2] = array_index(selected, indices=[i], id=11)
  first: bits[8] = array_index(row, indices=[i], id=12)
  second: bits[8] = array_index(row, indices=[j], id=13)
  a_next: bits[8][2][2] = array_update(a, x, indices=[i], id=14)
  b_next: bits[8][2][2] = array_update(b, y, indices=[i], id=15)
  from_a: bits[8] = array_index(a_next, indices=[i, i], id=16)
  from_b: bits[8] = array_index(b_next, indices=[i, i], id=17)
  ret result: bits[8] = xor(first, second, from_a, from_b, id=18)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    assert_eq!(plan.scratch_plan.reuse.len(), 2);
    assert_eq!(planned.scratch_byte_count, 8);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    for (p, q) in [(false, false), (true, false), (true, true)] {
        let before = if p && !q { 17 ^ 29 } else { 41 ^ 53 };
        assert_eq!(
            compiler.run_ir_values(&[
                IrValue::parse_typed("[bits[8]:17, bits[8]:29]")?,
                IrValue::parse_typed("[bits[8]:41, bits[8]:53]")?,
                IrValue::bool(false),
                IrValue::bool(true),
                IrValue::bool(p),
                IrValue::bool(q),
            ])?,
            IrValue::make_ubits(8, before ^ 29 ^ 53)?
        );
    }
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    let reused: Vec<_> = scheduled_nodes(plan, &body)
        .filter(|(op, _)| plan.scratch_plan.reuse.contains_key(op))
        .map(|(_, node)| node.text_id)
        .collect();
    assert_eq!(reused, [7, 8]);
    assert_eq!(planned.scratch_byte_count, 24);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert_eq!(planned.plans["f"].scratch_plan.reuse.len(), 1);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
        let planned = plan_reachable_functions(Some(&pkg), body)?;
        let plan = &planned.plans["f"];
        assert_eq!(planned.scratch_byte_count, bytes);
        let mut reuse = Vec::new();
        let mut scheduled = std::collections::HashSet::new();
        let text_id = |op| {
            let node = plan.graph.pir_node_ref(op).expect("function operation");
            body.get_node(node).text_id
        };
        for &n in &plan.order {
            let id = text_id(n);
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
                let mut ids: Vec<_> = args.into_iter().map(text_id).collect();
                ids.sort_unstable();
                assert_eq!(ids, [2, 3, 5, 7]);
            }
            if let Some(&source) = plan.scratch_plan.reuse.get(&n) {
                assert_eq!(op.in_place_update_operand(), Some(source));
                assert!(op.needs_destination_buffer());
                assert!(op.borrowed_operands().is_empty());
                reuse.push((id, text_id(source)));
            }
        }
        assert_eq!(reuse, [(9, 5), (11, 9)]);
        let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let graph = &planned.plans["f"].graph;
    let FusedOp::ConditionalUpdate(write) = graph.op(f.ret_node_ref.unwrap()) else {
        panic!("expected conditional array update");
    };
    assert_eq!(write.predicate, f.params[1]);
    assert!(write.when_true);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    assert!(scheduled_nodes(plan, &body).any(|(_, node)| node.text_id == 6));
    assert!(!plan.graph.has_fusions());
    assert!(plan.scratch_plan.reuse.is_empty());
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    assert!(!plan.graph.has_fusions());
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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

/// The return tuple still needs the hold read after guard fusion. Reading
/// it before the update lets the write reuse the array in place.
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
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
    assert!(plan.graph.op(previous).borrowed_operands().is_empty());
    assert!(plan.scratch_plan.reuse.contains_key(&changed));
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
        let planned = plan_reachable_functions(Some(&optimized), body)?;
        let graph = &planned.plans["f"].graph;
        let FusedOp::ConditionalUpdate(write) = graph.op(top.ret_node_ref.unwrap()) else {
            panic!("expected conditional bit-slice update for {select}");
        };
        assert_eq!(write.predicate, top.params[2], "{select}");
        assert_eq!(write.when_true, when_true, "{select}");
        let compiler = PirFunctionCompiler::compile_body(Some(&optimized), body)?;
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    let plan = &planned.plans["f"];
    assert!(matches!(
        plan.graph.op(f.ret_node_ref.unwrap()),
        FusedOp::ConditionalUpdate(_)
    ));
    assert_eq!(planned.scratch_byte_count, 0);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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

/// Delay an unguarded update until its sibling field has read the scalar
/// from its temporary row. Both arrays can share a slot.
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
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert!(!planned.plans["f"].graph.has_fusions());
    assert_eq!(planned.scratch_byte_count, 2);
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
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
    Ok(())
}

/// A row view taken before the select still has to see the original bytes
/// after the patch. The predicate and index force the two reads to straddle it.
#[test]
fn borrowed_row_survives_conditional_overwrite() -> Result {
    let ir = r#"package borrowed
top fn f(x: bits[1] id=1, y: bits[1] id=2, i: bits[1] id=3) -> bits[1] {
  row: bits[1][2] = array(x, y, id=4)
  matrix: bits[1][2][2] = array(row, row, id=5)
  old: bits[1][2] = array_index(matrix, indices=[i], id=6)
  p: bits[1] = array_index(old, indices=[i], id=7)
  image: bits[1][2][2] = literal(value=[[0, 0], [0, 0]], id=8)
  selected: bits[1][2][2] = sel(p, cases=[matrix, image], id=9)
  patch: bits[1][2][2] = array_update(selected, y, indices=[i, i], id=10)
  j: bits[1] = array_index(patch, indices=[i, i], id=11)
  ret previous: bits[1] = array_index(old, indices=[j], id=12)
}"#;
    let pkg = Parser::new(ir).parse_and_validate_package()?;
    let body = Body::Function(pkg.get_top_fn().expect("test top"));
    let planned = plan_reachable_functions(Some(&pkg), body)?;
    assert!(planned.plans["f"].scratch_plan.reuse.is_empty());
    let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    assert_eq!(compiler.run_u64(&[1, 0, 0])?, 1);
    Ok(())
}

/// Reuse the wide temporary on the true arm. A select followed only by
/// reads should still forward the selected address without a copy.
#[test]
fn conditional_overwrite_requires_a_writable_consumer() -> Result {
    for (result, links) in [("patched", 2), ("selected", 0)] {
        let ir = format!(
            r#"package wide
top fn f(x: bits[129] id=1, y: bits[129] id=2, p: bits[1] id=3, i: bits[8] id=4) -> bits[129] {{
  tmp: bits[129] = not(x, id=5)
  selected: bits[129] = sel(p, cases=[y, tmp], id=6)
  data: bits[8] = literal(value=42, id=7)
  patched: bits[129] = bit_slice_update(selected, i, data, id=8)
  ret result: bits[129] = identity({result}, id=9)
}}"#
        );
        let pkg = Parser::new(&ir).parse_and_validate_package()?;
        let f = pkg.get_top_fn().expect("test top");
        let body = Body::Function(f);
        let plan = plan_reachable_functions(Some(&pkg), body)?;
        assert_eq!(plan.plans["f"].scratch_plan.reuse.len(), links);
        assert_eq!(plan.scratch_byte_count, 24);
        let compiler = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
        for (p, i) in [(false, 63), (true, 127), (false, 200)] {
            let args = [
                IrValue::make_ubits(129, 123)?,
                IrValue::make_ubits(129, 456)?,
                IrValue::bool(p),
                IrValue::make_ubits(8, i)?,
            ];
            assert_eq!(
                compiler.run_ir_values(&args)?,
                eval_fn_in_package_value(&pkg, f, &args)
            );
        }
    }
    Ok(())
}

/// The literal is read-only. Whichever arm is selected, a subsequent update
/// can reuse the same two bytes allocated for the constructed array.
#[test]
fn scratch_update_reuses_the_writable_arm() -> Result {
    let ir = r#"package scratch
top fn f(x: bits[8] id=1, clear: bits[1] id=2, i: bits[1] id=3, j: bits[1] id=4) -> bits[8] {
  tmp: bits[8][2] = array(x, x, id=5)
  image: bits[8][2] = literal(value=[3, 7], id=6)
  selected: bits[8][2] = sel(clear, cases=[tmp, image], id=7)
  data: bits[8] = literal(value=42, id=8)
  patched: bits[8][2] = array_update(selected, data, indices=[i], id=9)
  ret result: bits[8] = array_index(patched, indices=[j], id=10)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let code = PirFunctionCompiler::compile(package.get_top_fn().expect("top function"))?;
    assert_eq!(code.scratch_byte_count(), 2);
    for (clear, i, j, expected) in [
        (false, false, true, 19),
        (true, false, true, 7),
        (true, true, false, 3),
        (true, true, true, 42),
    ] {
        let actual = code.run_ir_values(&[
            IrValue::make_ubits(8, 19)?,
            IrValue::bool(clear),
            IrValue::bool(i),
            IrValue::bool(j),
        ])?;
        assert_eq!(actual, IrValue::make_ubits(8, expected)?);
    }
    Ok(())
}

/// Even though a select initially borrows two addresses, its update should
/// wait for a reader of the selected row before taking the writable arm.
#[test]
fn schedule_selected_array_reader_before_patch() -> Result {
    let ir = r#"package storage
top fn f(x: bits[8][2] id=1, y: bits[8][2] id=2, i: bits[1] id=3, p: bits[1] id=4) -> (bits[8][2], bits[8][2][2]) {
  tmp: bits[8][2][2] = array(x, y, id=5)
  image: bits[8][2][2] = literal(value=[[0, 0], [0, 0]], id=6)
  selected: bits[8][2][2] = sel(p, cases=[tmp, image], id=7)
  patched: bits[8][2][2] = array_update(selected, y, indices=[i], id=8)
  prior: bits[8][2] = array_index(selected, indices=[i], id=9)
  a: bits[8] = array_index(prior, indices=[i], id=10)
  copy: bits[8][2] = array(a, a, id=11)
  ret both: (bits[8][2], bits[8][2][2]) = tuple(copy, patched, id=12)
}"#;
    let pkg = Parser::new(ir).parse_and_validate_package()?;
    let f = pkg.get_top_fn().expect("test top");
    let body = Body::Function(f);
    let plan = plan_reachable_functions(Some(&pkg), body)?;
    assert_eq!(plan.plans["f"].scratch_plan.reuse.len(), 2);
    let code = PirFunctionCompiler::compile_body(Some(&pkg), body)?;
    for p in [false, true] {
        let args = [
            IrValue::parse_typed("[bits[8]:1, bits[8]:2]")?,
            IrValue::parse_typed("[bits[8]:3, bits[8]:4]")?,
            IrValue::bool(false),
            IrValue::bool(p),
        ];
        assert_eq!(
            code.run_ir_values(&args)?,
            eval_fn_in_package_value(&pkg, f, &args)
        );
    }
    Ok(())
}
