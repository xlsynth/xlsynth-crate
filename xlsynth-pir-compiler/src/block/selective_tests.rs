// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir::NodePayload;
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, CompiledBlockError};
use crate::call_abi::{AbiArgument, InputLocation, InputSource, OutputDestination, OutputLocation};
use crate::{Body, NodeSchedule, plan_reachable_functions};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// The leaf exceeds the small-block threshold. Its output depends only on
/// old state, so feeding it back to d is legal even though a call would cycle.
fn check_pair(left_d: &str, expected_calls: usize) -> Result {
    let ir = format!(
        r#"package pair
block leaf(clk: clock, rst: bits[1], en: bits[1], d: bits[65], out: bits[65]) {{
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg r(bits[65], reset_value=7)
  rst: bits[1] = input_port(name=rst, id=1)
  en: bits[1] = input_port(name=en, id=2)
  d: bits[65] = input_port(name=d, id=3)
  q: bits[65] = register_read(register=r, id=4)
  v1: bits[65] = add(d, q, id=5)
  v2: bits[65] = xor(v1, d, id=6)
  v3: bits[65] = sub(v2, q, id=7)
  v4: bits[65] = not(v3, id=8)
  v5: bits[65] = add(v4, d, id=9)
  v6: bits[65] = xor(v5, q, id=10)
  v7: bits[65] = sub(v6, d, id=11)
  v8: bits[65] = not(v7, id=12)
  v9: bits[65] = add(v8, q, id=13)
  w: () = register_write(v9, register=r, load_enable=en, reset=rst, id=14)
  out: () = output_port(q, name=out, id=15)
  hit: () = cover(en, label="write", id=30)
}}

top block dut(clk: clock, rst: bits[1], en: bits[1], x: bits[65], y: bits[65], z: bits[65]) {{
  instantiation left(block=leaf, kind=block)
  instantiation right(block=leaf, kind=block)
  rst: bits[1] = input_port(name=rst, id=16)
  en: bits[1] = input_port(name=en, id=17)
  x: bits[65] = input_port(name=x, id=18)
  other: bits[1] = not(en, id=19)
  a: bits[65] = instantiation_output(instantiation=left, port_name=out, id=20)
  b: bits[65] = instantiation_output(instantiation=right, port_name=out, id=21)
  lr: () = instantiation_input(rst, instantiation=left, port_name=rst, id=22)
  le: () = instantiation_input(en, instantiation=left, port_name=en, id=23)
  ld: () = instantiation_input({left_d}, instantiation=left, port_name=d, id=24)
  rr: () = instantiation_input(rst, instantiation=right, port_name=rst, id=25)
  re: () = instantiation_input(other, instantiation=right, port_name=en, id=26)
  rd: () = instantiation_input(x, instantiation=right, port_name=d, id=27)
  y: () = output_port(a, name=y, id=28)
  z: () = output_port(b, name=z, id=29)
}}"#
    );
    let package = Parser::new(&ir)
        .parse_package()
        .map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    let top = compilation.plan.graph();
    let calls: Vec<_> = top
        .nodes
        .iter()
        .filter_map(|node| match &node.payload {
            NodePayload::Invoke { to_apply, .. } => Some(to_apply),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), expected_calls);
    assert!(calls.iter().all(|&target| target == calls[0]));

    let code = compilation.compile()?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    assert_eq!(code.registers(), oracle.registers());
    let init = RegisterInit::Random { seed: 42 };
    let mut sim = code.new_continuation(init.clone())?;
    let mut state = oracle.initial_state(init)?;
    for i in 0..12 {
        let inputs = [
            IrValue::bool(i == 5),
            IrValue::bool(i % 2 == 0),
            IrValue::make_ubits(65, i * 17)?,
        ];
        let cycle = oracle.step(&state, &inputs)?;
        let events = sim.tick(&inputs)?;
        // Feedback can inline just one of the two instances. Its cover
        // must stay distinct from the same site in the retained call.
        assert_eq!(events.cover_counts.len(), 2);
        for hit in &cycle.cover_counts {
            assert!(events.cover_counts.contains(hit));
        }
        assert_eq!([sim.output(0)?, sim.output(1)?], cycle.outputs.as_slice());
        state = cycle.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values());

        sim.settle(&inputs)?;
        let settled = oracle.step(&state, &inputs)?;
        assert_eq!([sim.output(0)?, sim.output(1)?], settled.outputs.as_slice());
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    Ok(())
}

#[test]
fn repeated_instances_share_one_function_with_independent_wide_state() -> Result {
    check_pair("x", 2)
}

#[test]
fn inline_only_the_instance_on_the_register_feedback_path() -> Result {
    check_pair("a", 1)
}

/// The first narrow result feeds the second call and stays live across it.
/// The wide input sits between two scalar inputs of different widths.
/// Repacking the first output must preserve the scalar return projection.
#[test]
fn retained_scalar_result_survives_a_second_call_with_mixed_inputs() -> Result {
    let ir = r#"package mixed
block mix(seed: bits[5], data: bits[65], key: bits[64], out: bits[5]) {
  seed: bits[5] = input_port(name=seed, id=1)
  data: bits[65] = input_port(name=data, id=2)
  key: bits[64] = input_port(name=key, id=3)
  lo: bits[5] = bit_slice(data, start=0, width=5, id=4)
  mid: bits[5] = bit_slice(data, start=30, width=5, id=5)
  hi: bits[5] = bit_slice(data, start=60, width=5, id=6)
  salt: bits[5] = bit_slice(key, start=59, width=5, id=7)
  a: bits[5] = add(seed, lo, id=8)
  b: bits[5] = xor(a, mid, id=9)
  c: bits[5] = add(b, hi, id=10)
  d: bits[5] = xor(c, salt, id=11)
  e: bits[5] = add(d, lo, id=12)
  out: () = output_port(e, name=out, id=13)
}
top block dut(seed: bits[5], data: bits[65], key: bits[64], result: bits[10], wrapped: (bits[5])) {
  instantiation first(block=mix, kind=block)
  instantiation second(block=mix, kind=block)
  seed: bits[5] = input_port(name=seed, id=14)
  data: bits[65] = input_port(name=data, id=15)
  key: bits[64] = input_port(name=key, id=16)
  s1: () = instantiation_input(seed, instantiation=first, port_name=seed, id=17)
  d1: () = instantiation_input(data, instantiation=first, port_name=data, id=18)
  k1: () = instantiation_input(key, instantiation=first, port_name=key, id=19)
  x: bits[5] = instantiation_output(instantiation=first, port_name=out, id=20)
  s2: () = instantiation_input(x, instantiation=second, port_name=seed, id=21)
  d2: () = instantiation_input(data, instantiation=second, port_name=data, id=22)
  k2: () = instantiation_input(key, instantiation=second, port_name=key, id=23)
  y: bits[5] = instantiation_output(instantiation=second, port_name=out, id=24)
  pair: bits[10] = concat(x, y, id=25)
  result: () = output_port(pair, name=result, id=26)
  repacked: (bits[5]) = tuple(x, id=27)
  wrapped: () = output_port(repacked, name=wrapped, id=28)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.retained.len(), 1);
    let code = compilation.compile()?;
    assert_eq!(code.tick_code()?.scratch_byte_count(), 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let state = oracle.initial_state(RegisterInit::AllZeros)?;
    for (seed, data, key) in [
        (
            31,
            "bits[65]:0x1_2345_6789_abcd_ef01",
            0x9800_0000_0000_0000,
        ),
        (7, "bits[65]:0xfedc_ba98_7654_3210", 0),
        (0, "bits[65]:0", u64::MAX),
    ] {
        let inputs = [
            IrValue::make_ubits(5, seed)?,
            IrValue::parse_typed(data)?,
            IrValue::make_ubits(64, key)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(
            [sim.output(0)?, sim.output(1)?],
            expected.outputs.as_slice()
        );
    }
    Ok(())
}

/// Neither level has data outputs. The last child's write conflict must
/// invalidate the entire edge, including work done by the first group.
#[test]
fn nested_calls_forward_unobserved_writes_and_preserve_conflict_sites() -> Result {
    let mut ir = String::from(
        r#"package nested
fn leaf(x: bits[1] id=1) -> bits[1] {
  ret flip: bits[1] = not(x, id=2)
}
block leaf(clk: clock, fail: bits[1]) {
  reg r(bits[1])
  fail: bits[1] = input_port(name=fail, id=3)
  q0: bits[1] = register_read(register=r, id=4)
  yes: bits[1] = literal(value=1, id=5)
"#,
    );
    // The ordinary PIR function and the modeled block intentionally have
    // the same name. Nine calls keep each level above the small-block cutoff.
    for i in 1..=9 {
        writeln!(
            ir,
            "  q{i}: bits[1] = invoke(q{}, to_apply=leaf, id={})",
            i - 1,
            i + 5
        )?;
    }
    ir.push_str(
        r#"  wa: () = register_write(q9, register=r, load_enable=yes, id=15)
  wb: () = register_write(q0, register=r, load_enable=fail, id=16)
}
block group(clk: clock, fail: bits[1]) {
"#,
    );
    for i in 0..9 {
        writeln!(
            ir,
            "  instantiation child{i}(block=leaf, kind=behavioral_extern_block)"
        )?;
    }
    ir.push_str(
        r#"  fail: bits[1] = input_port(name=fail, id=17)
  no: bits[1] = literal(value=0, id=18)
"#,
    );
    for i in 0..9 {
        let enable = if i == 8 { "fail" } else { "no" };
        writeln!(
            ir,
            "  i{i}: () = instantiation_input({enable}, instantiation=child{i}, port_name=fail, id={})",
            i + 19
        )?;
    }
    ir.push_str(
        r#"}
top block dut(clk: clock, fail: bits[1]) {
  instantiation a(block=group, kind=block)
  instantiation b(block=group, kind=block)
  fail: bits[1] = input_port(name=fail, id=28)
  no: bits[1] = literal(value=0, id=29)
  a_in: () = instantiation_input(no, instantiation=a, port_name=fail, id=30)
  b_in: () = instantiation_input(fail, instantiation=b, port_name=fail, id=31)
}"#,
    );
    let package = Parser::new(&ir)
        .parse_package()
        .map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.retained.len(), 2);
    assert_eq!(compilation.package.members.len(), 1);
    let code = compilation.compile()?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[IrValue::bool(false)])?;
    let before = sim.snapshot()?;
    assert_eq!(before.values(), vec![IrValue::bool(true); 18]);
    assert!(matches!(
        sim.tick(&[IrValue::bool(true)]),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ConflictingWrites {
            register, first: 15, second: 16,
        })) if register == "b.child8.r"
    ));
    assert_eq!(before.values(), sim.snapshot()?.values());
    sim.tick(&[IrValue::bool(false)])?;
    assert_eq!(sim.snapshot()?.values(), vec![IrValue::bool(false); 18]);
    Ok(())
}

/// Two calls to the same child each update one element of the parent array.
#[test]
fn retained_array_results_feed_parent_register() -> Result {
    let ir = r#"package updates
block update(mem: bits[8][2], idx: bits[1], result: bits[8][2]) {
  mem: bits[8][2] = input_port(name=mem, id=1)
  idx: bits[1] = input_port(name=idx, id=2)
  value: bits[8] = array_index(mem, indices=[idx], id=3)
  one: bits[8] = literal(value=1, id=4)
  a: bits[8] = add(value, one, id=5)
  b: bits[8] = add(a, one, id=6)
  c: bits[8] = add(b, one, id=7)
  d: bits[8] = add(c, one, id=8)
  e: bits[8] = add(d, one, id=9)
  f: bits[8] = add(e, one, id=10)
  g: bits[8] = add(f, one, id=11)
  updated: bits[8][2] = array_update(mem, g, indices=[idx], id=12)
  result: () = output_port(updated, name=result, id=13)
}
top block dut(clk: clock) {
  reg ram(bits[8][2])
  instantiation first(block=update, kind=block)
  instantiation second(block=update, kind=block)
  old: bits[8][2] = register_read(register=ram, id=14)
  lo: bits[1] = literal(value=0, id=15)
  hi: bits[1] = literal(value=1, id=16)
  a: () = instantiation_input(old, instantiation=first, port_name=mem, id=17)
  b: () = instantiation_input(lo, instantiation=first, port_name=idx, id=18)
  tmp: bits[8][2] = instantiation_output(instantiation=first, port_name=result, id=19)
  c: () = instantiation_input(tmp, instantiation=second, port_name=mem, id=20)
  d: () = instantiation_input(hi, instantiation=second, port_name=idx, id=21)
  next: bits[8][2] = instantiation_output(instantiation=second, port_name=result, id=22)
  w: () = register_write(next, register=ram, id=23)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    // The very same body as an entry writes through the result table.
    // Its update chain must target the array, never the pointer slot.
    let entry = BlockCompilation::prepare(&package, "update")?.compile()?;
    assert_eq!(entry.tick_code()?.in_place_parameter(), Some(0));
    let mut standalone = entry.new_tick_continuation(RegisterInit::AllZeros)?;
    for (index, expected) in [
        (false, "[bits[8]:9, bits[8]:3]"),
        (true, "[bits[8]:2, bits[8]:10]"),
    ] {
        standalone.tick(&[
            IrValue::parse_typed("[bits[8]:2, bits[8]:3]")?,
            IrValue::bool(index),
        ])?;
        assert_eq!(standalone.output(0)?, IrValue::parse_typed(expected)?);
    }
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.retained.len(), 1);
    let code = compilation.compile()?;
    assert_eq!(code.in_place_register_bytes(), 2);
    assert!(code.top.storage.current_layout.is_none());
    let planned = plan_reachable_functions(
        Some(&code.package),
        Body::Block(&code.top),
        NodeSchedule::Interpreter,
    )?;
    // Both calls update their first input. The same logical pairing on
    // the parent refers to a register instead of a block port.
    let child = &planned.plans["update"].abi;
    assert_eq!(child.inputs[0].source, InputSource::InputPort(0));
    assert_eq!(child.inputs[0].location, InputLocation::NativePointer(0));
    assert_eq!(
        child.outputs[0].destination,
        OutputDestination::OutputPort(0)
    );
    assert_eq!(child.outputs[0].location, OutputLocation::InPlace(0));
    let entry = &planned.plans["dut"].abi;
    assert_eq!(entry.inputs[0].source, InputSource::Register(0));
    assert_eq!(
        entry.inputs[0].location,
        InputLocation::InPlaceState { offset: 0 }
    );
    assert_eq!(
        entry.outputs[0].destination,
        OutputDestination::NextRegister(0)
    );
    assert_eq!(entry.outputs[0].location, OutputLocation::InPlace(0));
    assert_eq!(
        entry.arguments,
        [
            AbiArgument::InputTable,
            AbiArgument::OutputTable,
            AbiArgument::Scratch,
            AbiArgument::Context,
            AbiArgument::InPlaceState,
        ]
    );
    assert_eq!(code.tick_code()?.scratch_byte_count(), 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[])?;
    assert_eq!(
        sim.snapshot()?.values(),
        &[IrValue::parse_typed("[bits[8]:7, bits[8]:7]")?]
    );
    Ok(())
}

/// Retained instances own independent memories. A conflict in the second
/// instance must preserve both memories even after repeated settles.
#[test]
fn retained_memories_observe_old_data_and_commit_together() -> Result {
    let ir = r#"package memories
block bank(clk: clock, addr: bits[2], data: bits[8], fail: bits[1], q: bits[8]) {
  reg mem(bits[8][3])
  reg mirror(bits[8][3])
  addr: bits[2] = input_port(name=addr, id=1)
  data: bits[8] = input_port(name=data, id=2)
  fail: bits[1] = input_port(name=fail, id=3)
  old: bits[8][3] = register_read(register=mem, id=4)
  row: bits[8] = array_index(old, indices=[addr], id=5)
  sum: bits[8] = add(row, data, id=6)
  mask: bits[8] = literal(value=15, id=7)
  inverse: bits[8] = not(mask, id=8)
  upper: bits[8] = and(row, inverse, id=9)
  lower: bits[8] = and(sum, mask, id=10)
  merged: bits[8] = or(upper, lower, id=11)
  next: bits[8][3] = array_update(old, merged, indices=[addr], id=12)
  backup: bits[8] = not(data, id=13)
  other: bits[8][3] = array_update(old, backup, indices=[addr], id=14)
  yes: bits[1] = literal(value=1, id=15)
  w: () = register_write(next, register=mem, load_enable=yes, id=16)
  v: () = register_write(other, register=mem, load_enable=fail, id=17)
  prev: bits[8][3] = register_read(register=mirror, id=34)
  updated: bits[8][3] = array_update(prev, merged, indices=[addr], id=35)
  m: () = register_write(updated, register=mirror, id=36)
  q: () = output_port(row, name=q, id=18)
}
top block dut(clk: clock, addr: bits[2], fail: bits[1], a: bits[8], b: bits[8]) {
  instantiation first(block=bank, kind=block)
  instantiation second(block=bank, kind=block)
  addr: bits[2] = input_port(name=addr, id=19)
  fail: bits[1] = input_port(name=fail, id=20)
  no: bits[1] = literal(value=0, id=21)
  one: bits[8] = literal(value=1, id=22)
  two: bits[8] = literal(value=2, id=23)
  ax: () = instantiation_input(addr, instantiation=first, port_name=addr, id=24)
  ad: () = instantiation_input(one, instantiation=first, port_name=data, id=25)
  af: () = instantiation_input(no, instantiation=first, port_name=fail, id=26)
  bx: () = instantiation_input(addr, instantiation=second, port_name=addr, id=27)
  bd: () = instantiation_input(two, instantiation=second, port_name=data, id=28)
  bf: () = instantiation_input(fail, instantiation=second, port_name=fail, id=29)
  qa: bits[8] = instantiation_output(instantiation=first, port_name=q, id=30)
  qb: bits[8] = instantiation_output(instantiation=second, port_name=q, id=31)
  a: () = output_port(qa, name=a, id=32)
  b: () = output_port(qb, name=b, id=33)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let compilation = BlockCompilation::prepare(&package, "dut")?;
    assert_eq!(compilation.retained.len(), 1);
    let code = compilation.compile()?;
    // Both three-byte mirrors update in place even though another
    // register in the same child can have conflicting writers.
    assert!(code.in_place_register_bytes() >= 6);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 31 };
    let mut state = oracle.initial_state(init.clone())?;
    let mut tick = code.new_tick_continuation(init.clone())?;
    let mut sim = code.new_event_continuation(init)?;
    for (addr, fail) in [(2, false), (2, true), (2, false), (3, false), (0, false)] {
        let inputs = [IrValue::make_ubits(2, addr)?, IrValue::bool(fail)];
        sim.settle(&[IrValue::make_ubits(2, 1)?, IrValue::bool(false)])?;
        sim.settle(&inputs)?;
        assert_eq!(sim.snapshot()?.values(), state.values());
        if fail {
            assert!(matches!(
                sim.commit(),
                Err(CompiledBlockError::Evaluation(BlockEvalError::ConflictingWrites {
                    register, first: 16, second: 17,
                })) if register == "second.mem"
            ));
            let saved = tick.snapshot()?;
            assert!(matches!(
                tick.tick(&inputs),
                Err(CompiledBlockError::Evaluation(
                    BlockEvalError::ConflictingWrites { .. }
                ))
            ));
            assert!(matches!(
                tick.snapshot(),
                Err(CompiledBlockError::NeedsRestore)
            ));
            tick.restore(&saved)?;
        } else {
            let expected = oracle.step(&state, &inputs)?;
            sim.commit()?;
            tick.tick(&inputs)?;
            assert_eq!(
                [tick.output(0)?, tick.output(1)?],
                expected.outputs.as_slice()
            );
            assert_eq!(
                [sim.output(0)?, sim.output(1)?],
                expected.outputs.as_slice()
            );
            state = expected.next_state;
        }
        assert_eq!(sim.snapshot()?.values(), state.values());
        assert_eq!(tick.snapshot()?.values(), state.values());
    }
    Ok(())
}
