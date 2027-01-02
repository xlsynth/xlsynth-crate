// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::fmt::Write;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, CompiledBlock};
use crate::{Body, NativeValueLayout, plan_reachable_functions};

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
    let [NativeValueLayout::Tuple { fields, .. }] = code.compiler.param_layouts() else {
        panic!("expected a single packed state parameter");
    };
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[1].offset, 8);
    assert_eq!(code.compiler.result_layout().byte_count(), 1);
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
    assert_eq!(code.compiler.scratch_byte_count(), 0);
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
top block dut(clk: clock, rst: bits[1], x: bits[1], updated: bits[8][2]) {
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
  updated: () = output_port(next, name=updated, id=12)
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
        // The output consumes the updated image before reset may overwrite
        // it, even though the output port follows the register write in PIR.
        let image = if reset {
            "[bits[8]:0, bits[8]:42]"
        } else {
            expected
        };
        assert_eq!(sim.output(0)?, IrValue::parse_typed(image)?);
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

/// A single register write can select either the updated row or a complete
/// replacement. A second array captures the old memory on the same edge.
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
  held: bits[8][2] = sel(row, cases=[old, next], id=7)
  selected: bits[8][2] = sel(full, cases=[held, value], id=8)
  write: () = register_write(selected, register=mem, id=12)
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
    for (row, full) in [(false, true), (true, false), (false, false), (true, true)] {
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
    sim.reset(RegisterInit::Supplied(saved.values().to_vec()))?;
    assert_eq!(sim.snapshot()?.values(), saved.values());
    Ok(())
}

/// The register write must capture the borrowed row before its in-place
/// update. Exercise both source orders, with and without output fanout.
#[test]
fn capture_wide_row_before_in_place_update() -> Result<(), Box<dyn std::error::Error>> {
    let read = "row: bits[129] = array_index(old, indices=[i], id=5)";
    let update = "next: bits[129][2] = array_update(old, d, indices=[i], id=6)";
    for (first, second, fanout) in [
        (update, read, false),
        (read, update, false),
        (update, read, true),
        (read, update, true),
    ] {
        let (port, sink) = if fanout {
            (
                ", old_row: bits[129]",
                "  old_row: () = output_port(row, name=old_row, id=10)",
            )
        } else {
            ("", "")
        };
        let ir = format!(
            r#"package capture
top block dut(clk: clock, i: bits[1], d: bits[129], out: bits[129]{port}) {{
  reg mem(bits[129][2])
  reg captured(bits[129])
  i: bits[1] = input_port(name=i, id=1)
  d: bits[129] = input_port(name=d, id=2)
  old: bits[129][2] = register_read(register=mem, id=3)
  prior: bits[129] = register_read(register=captured, id=4)
  {first}
  {second}
  write: () = register_write(next, register=mem, id=7)
  save: () = register_write(row, register=captured, id=8)
  out: () = output_port(prior, name=out, id=9)
{sink}
}}"#
        );
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let code = CompiledBlock::compile(&package, "dut")?;
        assert_eq!(
            code.storage.in_place,
            [true, false],
            "{first}, fanout={fanout}"
        );
        assert_eq!(code.compiler.scratch_byte_count(), 0);
        let oracle = BlockEvaluator::prepare(&package, "dut")?;
        let init = RegisterInit::Random { seed: 29 };
        let mut state = oracle.initial_state(init.clone())?;
        let mut sim = code.new_continuation(init)?;
        for (i, d) in [(true, 17), (true, 23), (false, 39)] {
            let inputs = [IrValue::bool(i), IrValue::make_ubits(129, d)?];
            let expected = oracle.step(&state, &inputs)?;
            sim.tick(&inputs)?;
            assert_eq!(sim.output(0)?, expected.outputs[0]);
            if fanout {
                assert_eq!(sim.output(1)?, expected.outputs[1]);
            }
            state = expected.next_state;
            assert_eq!(sim.snapshot()?.values(), state.values());
        }
    }
    Ok(())
}

/// A disabled register write holds the old array without a scratch copy.
#[test]
fn disabled_write_uses_no_array_scratch() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package hold
top block dut(clk: clock, enable: bits[1]) {
  reg mem(bits[32][1024])
  enable: bits[1] = input_port(name=enable, id=1)
  old: bits[32][1024] = register_read(register=mem, id=3)
  data: bits[32] = literal(value=42, id=4)
  next: bits[32][1024] = array_update(old, data, indices=[enable], id=5)
  write: () = register_write(next, register=mem, load_enable=enable, id=6)
}"#;
    let package = Parser::new(ir).parse_package().map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert!(code.storage.has_in_place);
    assert_eq!(code.compiler.scratch_byte_count(), 0);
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
        let prepare =
            || BlockCompilation::prepare_with_policy(&package, "dut", |_| HashSet::from(["leaf"]));
        let mut inspect = prepare()?;
        let top = inspect.lower_blocks()?.top;
        let [call] = top.calls.as_slice() else {
            panic!("expected one retained memory");
        };
        assert_eq!(call.inputs.len(), count + 1);
        assert_eq!(call.registers, 0..1);
        let planned = plan_reachable_functions(Some(&inspect.package), Body::Block(&top))?;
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

/// A conditional reset at the start of a chain must never leave the
/// following update pointing at a shared read-only literal.
#[test]
fn reset_image_before_guarded_update() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package reset_before_update
top block dut(clk: clock, clear: bits[1], enable: bits[1], index: bits[2], data: bits[8], initial: bits[8][3], result: bits[8][3]) {
  reg mem(bits[8][3])
  clear: bits[1] = input_port(name=clear, id=1)
  enable: bits[1] = input_port(name=enable, id=2)
  index: bits[2] = input_port(name=index, id=3)
  data: bits[8] = input_port(name=data, id=4)
  old: bits[8][3] = register_read(register=mem, id=5)
  image: bits[8][3] = literal(value=[3, 5, 7], id=6)
  base: bits[8][3] = sel(clear, cases=[old, image], id=7)
  updated: bits[8][3] = array_update(base, data, indices=[index], id=8)
  next: bits[8][3] = sel(enable, cases=[base, updated], id=9)
  write: () = register_write(next, register=mem, id=10)
  initial: () = output_port(base, name=initial, id=11)
  result: () = output_port(next, name=result, id=12)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [true]);
    assert_eq!(code.compiler.scratch_byte_count(), 0);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
    for (clear, enable, index) in [
        (true, true, 1),
        (false, true, 0),
        (true, false, 0),
        (true, true, 3),
        (false, true, 2),
    ] {
        let inputs = [
            IrValue::bool(clear),
            IrValue::bool(enable),
            IrValue::make_ubits(2, index)?,
            IrValue::make_ubits(8, 42)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.tick(&inputs)?;
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        assert_eq!(sim.output(1)?, expected.outputs[1]);
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    Ok(())
}

/// Both arms die at the select. Only a's next value includes a partial
/// write, even when b also captures the intermediate select.
#[test]
fn select_reuses_the_destination_register() -> Result<(), Box<dyn std::error::Error>> {
    for (arms, other) in [
        ("a, b", "fresh"),
        ("b, a", "fresh"),
        ("a, b", "base"),
        ("b, a", "base"),
    ] {
        let ir = format!(
            r#"package selected
top block dut(clk: clock, p: bits[1], i: bits[2], d: bits[8], fresh: bits[8][4]) {{
  reg ra(bits[8][4])
  reg rb(bits[8][4])
  p: bits[1] = input_port(name=p, id=1)
  i: bits[2] = input_port(name=i, id=2)
  d: bits[8] = input_port(name=d, id=3)
  fresh: bits[8][4] = input_port(name=fresh, id=4)
  a: bits[8][4] = register_read(register=ra, id=5)
  b: bits[8][4] = register_read(register=rb, id=6)
  base: bits[8][4] = sel(p, cases=[{arms}], id=7)
  next: bits[8][4] = array_update(base, d, indices=[i], id=8)
  wa: () = register_write(next, register=ra, id=9)
  wb: () = register_write({other}, register=rb, id=10)
}}"#
        );
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let code = CompiledBlock::compile(&package, "dut")?;
        assert_eq!(code.storage.in_place, [true, false], "{arms}, rb={other}");
        let oracle = BlockEvaluator::prepare(&package, "dut")?;
        let init = RegisterInit::Random { seed: 17 };
        let mut state = oracle.initial_state(init.clone())?;
        let mut sim = code.new_continuation(init)?;
        for p in [false, true, false] {
            let inputs = [
                IrValue::bool(p),
                IrValue::make_ubits(2, 2)?,
                IrValue::make_ubits(8, 42)?,
                IrValue::parse_typed("[bits[8]:1, bits[8]:2, bits[8]:3, bits[8]:4]")?,
            ];
            state = oracle.step(&state, &inputs)?.next_state;
            sim.tick(&inputs)?;
            assert_eq!(sim.snapshot()?.values(), state.values());
        }
    }
    Ok(())
}

/// The two dynamic patches can straddle words and extend past the end.
/// The output port must still return the committed value before each tick.
#[test]
fn in_place_wide_patch_chain_with_guards() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package wide
top block dut(clk: clock, en: bits[1], i: bits[8], j: bits[8], d: bits[16], out: bits[129]) {
  reg mem(bits[129])
  en: bits[1] = input_port(name=en, id=1)
  i: bits[8] = input_port(name=i, id=2)
  j: bits[8] = input_port(name=j, id=3)
  d: bits[16] = input_port(name=d, id=4)
  old: bits[129] = register_read(register=mem, id=5)
  first: bits[129] = bit_slice_update(old, i, d, id=6)
  middle: bits[129] = sel(en, cases=[first, old], id=7)
  second: bits[129] = bit_slice_update(middle, j, d, id=8)
  write: () = register_write(second, register=mem, id=9)
  out: () = output_port(old, name=out, id=10)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [true]);
    assert_eq!(code.compiler.scratch_byte_count(), 0);
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let init = RegisterInit::Random { seed: 87 };
    let mut sim = code.new_continuation(init.clone())?;
    let mut state = oracle.initial_state(init)?;
    for (en, i, j) in [
        (false, 61, 127),
        (true, 0, 200),
        (false, 123, 63),
        (true, 63, 0),
    ] {
        let inputs = [
            IrValue::bool(en),
            IrValue::make_ubits(8, i)?,
            IrValue::make_ubits(8, j)?,
            IrValue::make_ubits(16, 0xfaa5)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.settle(&inputs)?;
        assert_eq!(sim.snapshot()?.values(), state.values());
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        if en {
            sim.commit()?;
        } else {
            sim.tick(&inputs)?;
        }
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values());
    }
    Ok(())
}

/// The next register value can reuse storage only if every version can.
/// The late scalar read below uses an address computed from the second
/// write, making it impossible to read the first version before that write.
#[test]
fn register_reuse_requires_the_whole_chain() -> Result<(), Box<dyn std::error::Error>> {
    for (address, expected) in [("i", true), ("late", false)] {
        let ir = format!(
            r#"package complete
top block dut(clk: clock, i: bits[2], j: bits[2], d: bits[8], out: bits[8]) {{
  reg mem(bits[8][4])
  i: bits[2] = input_port(name=i, id=1)
  j: bits[2] = input_port(name=j, id=2)
  d: bits[8] = input_port(name=d, id=3)
  old: bits[8][4] = register_read(register=mem, id=4)
  first: bits[8][4] = array_update(old, d, indices=[i], id=5)
  second: bits[8][4] = array_update(first, d, indices=[j], id=6)
  read: bits[8] = array_index(second, indices=[i], id=7)
  late: bits[2] = bit_slice(read, start=0, width=2, id=8)
  prior: bits[8] = array_index(first, indices=[{address}], id=9)
  write: () = register_write(second, register=mem, id=10)
  out: () = output_port(prior, name=out, id=11)
}}"#
        );
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let code = CompiledBlock::compile(&package, "dut")?;
        assert_eq!(code.storage.in_place, [expected], "{address}");
        if expected {
            assert_eq!(code.compiler.scratch_byte_count(), 0);
        }
    }
    Ok(())
}

/// A whole-array clear overrides a conditional row update. The register's
/// own reset has even higher priority, including after a discarded settle.
#[test]
fn clear_after_enabled_update_obeys_register_reset() -> Result<(), Box<dyn std::error::Error>> {
    for (arms, clear_high) in [("held, zeros", true), ("zeros, held", false)] {
        let ir = format!(
            r#"package clear
top block dut(clk: clock, rst: bits[1], clear: bits[1], en: bits[1], i: bits[1], d: bits[8]) {{
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg taps(bits[8][2], reset_value=[5, 6])
  rst: bits[1] = input_port(name=rst, id=1)
  clear: bits[1] = input_port(name=clear, id=2)
  en: bits[1] = input_port(name=en, id=3)
  i: bits[1] = input_port(name=i, id=4)
  d: bits[8] = input_port(name=d, id=5)
  old: bits[8][2] = register_read(register=taps, id=6)
  updated: bits[8][2] = array_update(old, d, indices=[i], id=7)
  held: bits[8][2] = sel(en, cases=[old, updated], id=8)
  zeros: bits[8][2] = literal(value=[0, 0], id=9)
  next: bits[8][2] = sel(clear, cases=[{arms}], id=10)
  write: () = register_write(next, register=taps, reset=rst, id=11)
}}"#
        );
        let package = Parser::new(&ir).parse_and_validate_package()?;
        let code = CompiledBlock::compile(&package, "dut")?;
        assert_eq!(code.storage.in_place, [true]);
        assert_eq!(code.compiler.scratch_byte_count(), 0);
        let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
        for (rst, clear, enable, expected) in [
            (true, true, true, "[bits[8]:5, bits[8]:6]"),
            (false, false, false, "[bits[8]:5, bits[8]:6]"),
            (false, false, true, "[bits[8]:5, bits[8]:42]"),
            (false, true, true, "[bits[8]:0, bits[8]:0]"),
            (false, false, true, "[bits[8]:0, bits[8]:42]"),
        ] {
            let mut inputs = [
                IrValue::bool(rst),
                IrValue::bool(clear != clear_high),
                IrValue::bool(enable),
                IrValue::bool(true),
                IrValue::make_ubits(8, 42)?,
            ];
            let before = sim.snapshot()?;
            sim.settle(&inputs)?;
            inputs[1] = IrValue::bool(clear == clear_high);
            sim.settle(&inputs)?;
            assert_eq!(sim.snapshot()?.values(), before.values());
            sim.commit()?;
            assert_eq!(sim.snapshot()?.values(), &[IrValue::parse_typed(expected)?]);
        }
    }
    Ok(())
}

/// The read address depends on the selected value, so the intermediate
/// array must survive the clear even when the register itself is dead.
#[test]
fn clear_preserves_an_intermediate_with_a_later_reader() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package live
top block dut(clk: clock, clear: bits[1], i: bits[1], d: bits[8], out: bits[8]) {
  reg mem(bits[8][2])
  clear: bits[1] = input_port(name=clear, id=1)
  i: bits[1] = input_port(name=i, id=2)
  d: bits[8] = input_port(name=d, id=3)
  old: bits[8][2] = register_read(register=mem, id=4)
  updated: bits[8][2] = array_update(old, d, indices=[i], id=5)
  zeros: bits[8][2] = literal(value=[0, 0], id=6)
  next: bits[8][2] = sel(clear, cases=[updated, zeros], id=7)
  value: bits[8] = array_index(next, indices=[i], id=8)
  addr: bits[1] = bit_slice(value, start=0, width=1, id=9)
  prior: bits[8] = array_index(updated, indices=[addr], id=10)
  write: () = register_write(next, register=mem, id=11)
  out: () = output_port(prior, name=out, id=12)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.storage.in_place, [false]);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[
        IrValue::bool(true),
        IrValue::bool(false),
        IrValue::make_ubits(8, 37)?,
    ])?;
    assert_eq!(sim.output(0)?, IrValue::make_ubits(8, 37)?);
    assert_eq!(
        sim.snapshot()?.values(),
        &[IrValue::parse_typed("[bits[8]:0, bits[8]:0]")?]
    );
    Ok(())
}

/// Coalesce the fused operation even when its original PIR node was a select.
#[test]
fn conditional_patch_writes_the_output_buffer() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package conditional
top block dut(x: bits[129], p: bits[1], i: bits[8], y: bits[129]) {
  x: bits[129] = input_port(name=x, id=1)
  p: bits[1] = input_port(name=p, id=2)
  i: bits[8] = input_port(name=i, id=3)
  d: bits[8] = literal(value=255, id=4)
  update: bits[129] = bit_slice_update(x, i, d, id=5)
  selected: bits[129] = sel(p, cases=[x, update], id=6)
  y: () = output_port(selected, name=y, id=7)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(code.compiler.scratch_byte_count(), 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    for (enabled, expected) in [(true, 0xff1), (false, 1)] {
        sim.tick(&[
            IrValue::make_ubits(129, 1)?,
            IrValue::bool(enabled),
            IrValue::make_ubits(8, 4)?,
        ])?;
        assert_eq!(sim.output(0)?, IrValue::make_ubits(129, expected)?);
    }
    Ok(())
}
