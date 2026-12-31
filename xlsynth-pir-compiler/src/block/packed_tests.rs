// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt::Write;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalPlan, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, CompiledBlock, callees};
use crate::{Body, NativeValueLayout, NodeSchedule, plan_reachable_functions};

/// A single packed input holds both registers. Only the port occupies the
/// result buffer, even when the next state is much wider.
#[test]
fn packed_registers_use_a_separate_destination() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package packed
top block dut(clk: clock, out: bits[1]) {
  reg flag(bits[1])
  reg data(bits[64])
  flag_q: bits[1] = register_read(register=flag, id=1)
  data_q: bits[64] = register_read(register=data, id=2)
  flag_d: bits[1] = not(flag_q, id=3)
  data_d: bits[64] = not(data_q, id=4)
  a: () = register_write(flag_d, register=flag, id=5)
  b: () = register_write(data_d, register=data, id=6)
  out: () = output_port(flag_q, name=out, id=7)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let [NativeValueLayout::Tuple { fields, .. }] = code.abi.layouts.params.as_slice() else {
        panic!("expected a single packed state parameter");
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[1].offset, 8);
    assert_eq!(code.abi.layouts.result.byte_count(), 1);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[])?;
    assert_eq!(sim.output(0)?, IrValue::bool(false));
    assert_eq!(
        sim.snapshot()?.values(),
        [IrValue::bool(true), IrValue::make_ubits(64, u64::MAX)?]
    );
    Ok(())
}

/// A whole-register write selects the reset image directly, even when
/// the array is too wide for an immediate and is not an indexed RAM.
#[test]
fn packed_array_reset_needs_no_scratch() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package packed
top block dut(clk: clock, rst: bits[1], d: bits[32][3], out: bits[32][3]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg r(bits[32][3], reset_value=[3, 7, 11])
  rst: bits[1] = input_port(name=rst, id=1)
  d: bits[32][3] = input_port(name=d, id=2)
  q: bits[32][3] = register_read(register=r, id=3)
  w: () = register_write(d, register=r, reset=rst, id=4)
  out: () = output_port(q, name=out, id=5)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [false]);
    assert_eq!(code.abi.native.entry_scratch().byte_count, 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let data = IrValue::parse_typed("[bits[32]:1, bits[32]:2, bits[32]:4]")?;
    let reset = IrValue::parse_typed("[bits[32]:3, bits[32]:7, bits[32]:11]")?;
    for rst in [false, true, false, true] {
        sim.tick(&[IrValue::bool(rst), data.clone()])?;
        assert_eq!(
            &sim.snapshot()?.values()[0],
            if rst { &reset } else { &data }
        );
    }
    Ok(())
}

/// A RAM occupies its own allocation. Reset and indexed writes leave both
/// scalar fields intact, including a field held by a disabled write.
#[test]
fn reset_and_update_a_ram_between_scalars() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package packed
top block dut(clk: clock, rst: bits[1], x: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg flag(bits[1])
  reg mem(bits[8][2], reset_value=[3, 7])
  reg held(bits[1])
  rst: bits[1] = input_port(name=rst, id=1)
  x: bits[1] = input_port(name=x, id=2)
  before: bits[1] = register_read(register=flag, id=3)
  old: bits[8][2] = register_read(register=mem, id=4)
  last: bits[1] = register_read(register=held, id=5)
  data: bits[8] = literal(value=42, id=6)
  next: bits[8][2] = array_update(old, data, indices=[x], id=7)
  no: bits[1] = literal(value=0, id=8)
  a: () = register_write(x, register=flag, id=9)
  b: () = register_write(next, register=mem, reset=rst, id=10)
  c: () = register_write(last, register=held, load_enable=no, id=11)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(
        code.storage
            .fields
            .iter()
            .map(|r| r.offset)
            .collect::<Vec<_>>(),
        [0, 0, 1]
    );
    assert_eq!(code.storage.in_place, [false, true, false]);
    assert!(code.storage.has_in_place);
    let mut sim = code.new_continuation(RegisterInit::Supplied(vec![
        IrValue::bool(false),
        IrValue::parse_typed("[bits[8]:0, bits[8]:0]")?,
        IrValue::bool(true),
    ]))?;
    for (reset, x, expected) in [
        (true, true, "[bits[8]:3, bits[8]:7]"),
        (false, false, "[bits[8]:42, bits[8]:7]"),
        (false, true, "[bits[8]:42, bits[8]:42]"),
    ] {
        sim.tick(&[IrValue::bool(reset), IrValue::bool(x)])?;
        assert_eq!(
            sim.snapshot()?.values(),
            &[
                IrValue::bool(x),
                IrValue::parse_typed(expected)?,
                IrValue::bool(true)
            ]
        );
    }
    Ok(())
}

/// The bounds annotation affects neither register storage nor whether an
/// out-of-range write takes effect.
#[test]
fn in_place_updates_ignore_assumed_in_bounds() -> Result<(), Box<dyn std::error::Error>> {
    for assumed in [false, true] {
        let ir = format!(
            r#"package bounds
top block dut(clk: clock, i: bits[2]) {{
  reg mem(bits[8][2])
  i: bits[2] = input_port(name=i, id=1)
  old: bits[8][2] = register_read(register=mem, id=2)
  data: bits[8] = literal(value=42, id=3)
  next: bits[8][2] = array_update(old, data, indices=[i], assumed_in_bounds={assumed}, id=4)
  w: () = register_write(next, register=mem, id=5)
}}"#
        );
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let code = CompiledBlock::compile(&package, "dut")?;
        assert_eq!(code.storage.in_place, [true], "assumed_in_bounds={assumed}");
        let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
        sim.tick(&[IrValue::make_ubits(2, 2)?])?;
        assert_eq!(
            sim.snapshot()?.values(),
            &[IrValue::parse_typed("[bits[8]:0, bits[8]:0]")?]
        );
        sim.tick(&[IrValue::make_ubits(2, 1)?])?;
        assert_eq!(
            sim.snapshot()?.values(),
            &[IrValue::parse_typed("[bits[8]:0, bits[8]:42]")?]
        );
    }
    Ok(())
}

/// A whole-array port shares the projected RAM's allocation. A second
/// array written only as a whole belongs in ordinary double-buffered state.
#[test]
fn whole_and_indexed_writes_share_one_ram() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package ports
top block dut(clk: clock, row: bits[1], full: bits[1], value: bits[8][2], y: bits[8][2]) {
  reg mem(bits[8][2])
  reg captured(bits[8][2])
  row: bits[1] = input_port(name=row, id=1)
  full: bits[1] = input_port(name=full, id=2)
  value: bits[8][2] = input_port(name=value, id=3)
  old: bits[8][2] = register_read(register=mem, id=4)
  data: bits[8] = literal(value=42, id=5)
  next: bits[8][2] = array_update(old, data, indices=[row], id=6)
  a: () = register_write(next, register=mem, load_enable=row, id=7)
  b: () = register_write(value, register=mem, load_enable=full, id=8)
  last: bits[8][2] = register_read(register=captured, id=9)
  c: () = register_write(old, register=captured, id=10)
  y: () = output_port(last, name=y, id=11)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [true, false]);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
    let saved = sim.snapshot()?;
    for (row, full) in [(false, true), (true, false), (false, false), (false, false)] {
        let inputs = [
            IrValue::bool(row),
            IrValue::bool(full),
            IrValue::parse_typed("[bits[8]:5, bits[8]:7]")?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    sim.restore(&saved)?;
    assert_eq!(sim.snapshot()?.values(), saved.values());
    Ok(())
}

/// A disabled second writer must not force a scratch copy of the old array.
#[test]
fn explicit_hold_port_uses_no_array_scratch() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package hold
top block dut(clk: clock, enable: bits[1]) {
  reg mem(bits[32][1024])
  enable: bits[1] = input_port(name=enable, id=1)
  hold: bits[1] = not(enable, id=2)
  old: bits[32][1024] = register_read(register=mem, id=3)
  data: bits[32] = literal(value=42, id=4)
  next: bits[32][1024] = array_update(old, data, indices=[enable], id=5)
  a: () = register_write(next, register=mem, load_enable=enable, id=6)
  b: () = register_write(old, register=mem, load_enable=hold, id=7)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert!(code.storage.has_in_place);
    assert_eq!(code.abi.native.entry_scratch().byte_count, 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[IrValue::bool(true)])?;
    let saved = sim.snapshot()?;
    sim.tick(&[IrValue::bool(false)])?;
    assert_eq!(sim.snapshot()?.values(), saved.values());
    Ok(())
}

/// A child with only in-place state still has an empty ordinary state bank.
/// Exercise both direct calls and the pointer table used above 64 arguments.
#[test]
fn retained_memory_only_child() -> Result<(), Box<dyn std::error::Error>> {
    for count in [2, 64] {
        let mut ir = String::from("package nested\nblock leaf(clk: clock, addr: bits[1]");
        let mut connections = String::new();
        let mut drives = String::new();
        let mut operands = Vec::new();
        for i in 1..=count {
            write!(ir, ", d{i}: bits[8]")?;
            writeln!(drives, "  d{i}: bits[8] = input_port(name=d{i}, id={i})")?;
            operands.push(format!("d{i}"));
            let source = if i == count { "data" } else { "zero" };
            writeln!(
                connections,
                "  c{i}: () = instantiation_input({source}, instantiation=mem, port_name=d{i}, id={})",
                i + 100
            )?;
        }
        writeln!(
            ir,
            r#", out: bits[8], previous: bits[8][2]) {{
  reg rows(bits[8][2])
  addr: bits[1] = input_port(name=addr, id=65)
{drives}  value: bits[8] = xor({}, id=66)
  old: bits[8][2] = register_read(register=rows, id=67)
  read: bits[8] = array_index(old, indices=[addr], id=68)
  next: bits[8][2] = array_update(old, value, indices=[addr], id=69)
  w: () = register_write(next, register=rows, id=70)
  out: () = output_port(read, name=out, id=71)
  previous: () = output_port(old, name=previous, id=78)
}}
top block dut(clk: clock, addr: bits[1], data: bits[8], out: bits[8], previous: bits[8][2]) {{
  instantiation mem(block=leaf, kind=block)
  addr: bits[1] = input_port(name=addr, id=72)
  data: bits[8] = input_port(name=data, id=73)
  zero: bits[8] = literal(value=0, id=74)
  a: () = instantiation_input(addr, instantiation=mem, port_name=addr, id=75)
{connections}  read: bits[8] = instantiation_output(instantiation=mem, port_name=out, id=76)
  out: () = output_port(read, name=out, id=77)
  old: bits[8][2] = instantiation_output(instantiation=mem, port_name=previous, id=79)
  previous: () = output_port(old, name=previous, id=80)
}}"#,
            operands.join(", ")
        )?;
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let prepare = || -> Result<_, Box<dyn std::error::Error>> {
            let (plan, retained) =
                BlockEvalPlan::prepare_program(&package, "dut", |_| HashSet::from(["leaf"]))?;
            Ok(BlockCompilation {
                package: callees(&package, plan.graph(), &retained)?,
                plan,
                retained,
            })
        };
        let mut inspect = prepare()?;
        let top = inspect.lower_blocks()?.top;
        let planned = plan_reachable_functions(
            Some(&inspect.package),
            Body::Block(&top),
            NodeSchedule::Interpreter,
        )?;
        let leaf = &planned.plans["leaf"].abi;
        assert_eq!(leaf.native().uses_pointer_table(), count == 64);

        let code = prepare()?.compile()?;
        assert_eq!(code.storage.in_place, [true]);
        let oracle = BlockEvaluator::prepare(&package, "dut")?;
        let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
        let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
        for (addr, byte) in [(false, 42), (true, 98), (false, 13), (true, 17)] {
            let inputs = [IrValue::bool(addr), IrValue::make_ubits(8, byte)?];
            let expected = oracle.step(&state, &inputs)?;
            assert_eq!(sim.snapshot()?.values(), state.values());
            if addr {
                sim.settle(&inputs)?;
                assert_eq!(sim.output(1)?, expected.outputs[1]);
                assert_eq!(sim.snapshot()?.values(), state.values());
                sim.commit()?;
            } else {
                sim.tick(&inputs)?;
            }
            assert_eq!(sim.output(0)?, expected.outputs[0]);
            assert_eq!(sim.output(1)?, expected.outputs[1]);
            state = expected.next_state;
            assert_eq!(sim.snapshot()?.values(), state.values());
        }
    }
    Ok(())
}

/// A narrow dynamic update can straddle two limbs, land in the partial
/// final limb, or miss the register entirely. The output reads old state.
#[test]
fn wide_register_slice_updates_in_place() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package slices
top block dut(clk: clock, rst: bits[1], en: bits[1], idx: bits[65], val: bits[17], out: bits[257]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  reg r(bits[257], reset_value=3)
  rst: bits[1] = input_port(name=rst, id=1)
  en: bits[1] = input_port(name=en, id=2)
  idx: bits[65] = input_port(name=idx, id=3)
  val: bits[17] = input_port(name=val, id=4)
  q: bits[257] = register_read(register=r, id=5)
  update: bits[257] = bit_slice_update(q, idx, val, id=6)
  w: () = register_write(update, register=r, reset=rst, load_enable=en, id=7)
  out: () = output_port(q, name=out, id=8)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [true]);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 79 };
    let mut state = oracle.initial_state(init.clone())?;
    let mut sim = code.new_continuation(init)?;
    for (rst, en, idx) in [
        (false, true, "0"),
        (true, true, "0"),
        (true, true, "63"),
        (true, false, "64"),
        (true, true, "127"),
        (true, true, "192"),
        (true, true, "250"),
        (true, true, "256"),
        (true, true, "257"),
        (true, true, "0x1_0000_0000_0000_0001"),
    ] {
        let inputs = [
            IrValue::bool(rst),
            IrValue::bool(en),
            IrValue::parse_typed(&format!("bits[65]:{idx}"))?,
            IrValue::make_ubits(17, 0x1a5a5)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values(), "start {idx}");
    }
    Ok(())
}

/// The second update reads the old register, including the low limb
/// overwritten by the first update. A self-aliasing copy must not cascade.
#[test]
fn chained_slice_updates_preserve_borrowed_old_data() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package slices
top block dut(clk: clock, en: bits[1]) {
  reg r(bits[191])
  en: bits[1] = input_port(name=en, id=1)
  q: bits[191] = register_read(register=r, id=2)
  zero: bits[8] = literal(value=0, id=3)
  one: bits[8] = literal(value=1, id=4)
  amount: bits[8] = literal(value=64, id=5)
  lo: bits[191] = bit_slice_update(q, zero, one, id=6)
  shifted: bits[191] = bit_slice_update(lo, amount, q, id=7)
  chosen: bits[191] = sel(en, cases=[q, shifted], id=8)
  w: () = register_write(chosen, register=r, id=9)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [true]);
    let init = RegisterInit::Random { seed: 911 };
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let mut state = oracle.initial_state(init.clone())?;
    let mut sim = code.new_continuation(init)?;
    for enable in [true, false, true] {
        let inputs = [IrValue::bool(enable)];
        state = oracle.step(&state, &inputs)?.next_state;
        sim.settle(&inputs)?;
        sim.commit()?;
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    Ok(())
}

/// The nested memory keeps its address as sibling arrays exchange values.
/// Both the exchange and the sampled output must see the pre-edge state.
#[test]
fn nested_tuple_update_preserves_borrowed_siblings() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package packed
top block dut(clk: clock, rst: bits[1], hold: bits[1], i: bits[2], data: bits[8], old_word: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg state((bits[8], (bits[8][3], bits[8][2]), bits[8][2]), reset_value=(4, ([1, 2, 3], [10, 11]), [20, 21]))
  rst: bits[1] = input_port(name=rst, id=1)
  hold: bits[1] = input_port(name=hold, id=2)
  i: bits[2] = input_port(name=i, id=3)
  data: bits[8] = input_port(name=data, id=4)
  old: (bits[8], (bits[8][3], bits[8][2]), bits[8][2]) = register_read(register=state, id=5)
  inner: (bits[8][3], bits[8][2]) = tuple_index(old, index=1, id=6)
  mem: bits[8][3] = tuple_index(inner, index=0, id=7)
  a: bits[8][2] = tuple_index(inner, index=1, id=8)
  b: bits[8][2] = tuple_index(old, index=2, id=9)
  read: bits[8] = array_index(mem, indices=[i], id=10)
  updated: bits[8][3] = array_update(mem, data, indices=[i], id=11)
  nested: (bits[8][3], bits[8][2]) = tuple(updated, b, id=12)
  next: (bits[8], (bits[8][3], bits[8][2]), bits[8][2]) = tuple(read, nested, a, id=13)
  gated: (bits[8], (bits[8][3], bits[8][2]), bits[8][2]) = sel(hold, cases=[next, old], id=14)
  w: () = register_write(gated, register=state, reset=rst, id=15)
  old_word: () = output_port(read, name=old_word, id=16)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [true]);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
    for (reset, hold, index) in [
        (true, false, 0),
        (false, false, 1),
        (false, true, 2),
        (false, false, 3),
        (false, false, 1),
        (true, true, 1),
    ] {
        let inputs = [
            IrValue::bool(reset),
            IrValue::bool(hold),
            IrValue::make_ubits(2, index)?,
            IrValue::make_ubits(8, 42)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        assert_eq!(sim.snapshot()?.values(), expected.next_state.values());
        state = expected.next_state;
    }
    Ok(())
}
