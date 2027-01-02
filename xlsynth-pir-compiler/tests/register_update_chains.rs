// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, RegisterInit};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// Reading a scalar from each version must capture it before the next
/// overwrite.
#[test]
fn scalar_reads_observe_each_version_of_an_update_chain() -> Result {
    let ir = r#"package chain
top block dut(clk: clock, i: bits[1], j: bits[1], d: bits[8], before: bits[8], middle: bits[8], after: bits[8]) {
  reg mem(bits[8][2])
  i: bits[1] = input_port(name=i, id=1)
  j: bits[1] = input_port(name=j, id=2)
  d: bits[8] = input_port(name=d, id=3)
  old: bits[8][2] = register_read(register=mem, id=4)
  a: bits[8] = array_index(old, indices=[j], id=5)
  first: bits[8][2] = array_update(old, d, indices=[i], id=6)
  b: bits[8] = array_index(first, indices=[j], id=7)
  sum: bits[8] = add(a, b, id=8)
  next: bits[8][2] = array_update(first, sum, indices=[j], id=9)
  c: bits[8] = array_index(next, indices=[j], id=10)
  write: () = register_write(next, register=mem, id=11)
  before: () = output_port(a, name=before, id=12)
  middle: () = output_port(b, name=middle, id=13)
  after: () = output_port(c, name=after, id=14)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let init = IrValue::parse_typed("[bits[8]:3, bits[8]:7]")?;
    let mut sim = code.new_continuation(RegisterInit::Supplied(vec![init]))?;
    for (i, j, d, outputs, state) in [
        (false, false, 11, [3, 11, 14], "[bits[8]:14, bits[8]:7]"),
        (false, true, 19, [7, 7, 14], "[bits[8]:19, bits[8]:14]"),
        (true, true, 23, [14, 23, 37], "[bits[8]:19, bits[8]:37]"),
    ] {
        sim.tick(&[
            IrValue::bool(i),
            IrValue::bool(j),
            IrValue::make_ubits(8, d)?,
        ])?;
        for (index, expected) in outputs.into_iter().enumerate() {
            assert_eq!(sim.output(index)?, IrValue::make_ubits(8, expected)?);
        }
        assert_eq!(sim.snapshot()?.values(), &[IrValue::parse_typed(state)?]);
    }
    Ok(())
}

/// A read of first depends on second, so the middle update cannot consume
/// first. Even the otherwise reusable prefix must leave the register intact.
#[test]
fn incomplete_chain_preserves_committed_state_on_failed_commit() -> Result {
    let ir = r#"package fallback
top block dut(clk: clock, i: bits[1], j: bits[1], k: bits[1], d: bits[8], ok: bits[1], out: bits[8]) {
  reg mem(bits[8][2])
  i: bits[1] = input_port(name=i, id=1)
  j: bits[1] = input_port(name=j, id=2)
  k: bits[1] = input_port(name=k, id=3)
  d: bits[8] = input_port(name=d, id=4)
  ok: bits[1] = input_port(name=ok, id=5)
  old: bits[8][2] = register_read(register=mem, id=6)
  first: bits[8][2] = array_update(old, d, indices=[i], id=7)
  data: bits[8] = literal(value=42, id=8)
  second: bits[8][2] = array_update(first, data, indices=[j], id=9)
  row: bits[8] = array_index(second, indices=[k], id=10)
  addr: bits[1] = bit_slice(row, start=0, width=1, id=11)
  prior: bits[8] = array_index(first, indices=[addr], id=12)
  one: bits[1] = literal(value=1, id=13)
  next: bits[8][2] = array_update(second, prior, indices=[one], id=14)
  write: () = register_write(next, register=mem, id=15)
  out: () = output_port(prior, name=out, id=16)
  t: token = after_all(id=17)
  check: token = assert(t, ok, message="reject tick", label="check", id=18)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let mut inputs = [
        IrValue::bool(false),
        IrValue::bool(false),
        IrValue::bool(false),
        IrValue::make_ubits(8, 17)?,
        IrValue::bool(true),
    ];
    sim.tick(&inputs)?;
    assert_eq!(sim.output(0)?, inputs[3]);
    let expected = IrValue::parse_typed("[bits[8]:42, bits[8]:17]")?;
    assert_eq!(sim.snapshot()?.values(), std::slice::from_ref(&expected));

    // The first write would corrupt mem[0] even if later updates use scratch.
    inputs[3] = IrValue::make_ubits(8, 99)?;
    inputs[4] = IrValue::bool(false);
    sim.settle(&inputs)?;
    assert_eq!(sim.output(0)?, inputs[3]);
    assert!(matches!(
        sim.commit(),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(_)))
    ));
    assert_eq!(sim.snapshot()?.values(), &[expected]);
    Ok(())
}

/// A wide row is a borrowed address. The second write must still see the
/// original row when the first write replaces its source.
#[test]
fn borrowed_wide_row_survives_an_overlapping_write() -> Result {
    let ir = r#"package wide_row
top block dut(clk: clock, src: bits[1], dst: bits[1], d: bits[129]) {
  reg mem(bits[129][2])
  src: bits[1] = input_port(name=src, id=1)
  dst: bits[1] = input_port(name=dst, id=2)
  d: bits[129] = input_port(name=d, id=3)
  old: bits[129][2] = register_read(register=mem, id=4)
  borrowed: bits[129] = array_index(old, indices=[src], id=5)
  first: bits[129][2] = array_update(old, d, indices=[src], id=6)
  next: bits[129][2] = array_update(first, borrowed, indices=[dst], id=7)
  write: () = register_write(next, register=mem, id=8)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let a = IrValue::parse_typed("bits[129]:0x1_0123_4567_89ab_cdef_fedc_ba98_7654_3210")?;
    let b = IrValue::parse_typed("bits[129]:0x0_ffff_ffff_ffff_ffff_0000_0000_0000_0001")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[IrValue::bool(false), IrValue::bool(true), a.clone()])?;
    let initial = IrValue::make_array(&[a.clone(), IrValue::make_ubits(129, 0)?])?;
    assert_eq!(sim.snapshot()?.values(), std::slice::from_ref(&initial));
    sim.settle(&[IrValue::bool(false), IrValue::bool(true), b.clone()])?;
    assert_eq!(sim.snapshot()?.values(), &[initial]);
    sim.commit()?;
    let swapped = IrValue::make_array(&[b, a])?;
    assert_eq!(sim.snapshot()?.values(), std::slice::from_ref(&swapped));
    // A coincident source and destination restores the original row.
    sim.tick(&[
        IrValue::bool(true),
        IrValue::bool(true),
        IrValue::make_ubits(129, 0)?,
    ])?;
    assert_eq!(sim.snapshot()?.values(), &[swapped]);
    Ok(())
}
