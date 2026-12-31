// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::CompiledBlock;
use crate::NativeValueLayout;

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
    assert_eq!(code.compiler.scratch_byte_count(), 0);
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[IrValue::bool(true)])?;
    let saved = sim.snapshot()?;
    sim.tick(&[IrValue::bool(false)])?;
    assert_eq!(sim.snapshot()?.values(), saved.values());
    Ok(())
}
