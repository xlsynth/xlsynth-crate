// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// Both row operands borrow the original matrix. The final scalar update
/// overwrites one element of the swap only when both indices are in bounds.
#[test]
fn row_swap_reads_the_old_matrix_through_tick_and_settle() -> Result {
    let ir = r#"package matrix
top block dut(clk: clock, rst: bits[1], en: bits[1], i: bits[2], j: bits[2], out: bits[8][3][2]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg mem(bits[8][3][2], reset_value=[[1, 2, 3], [4, 5, 6]])
  rst: bits[1] = input_port(name=rst, id=1)
  en: bits[1] = input_port(name=en, id=2)
  i: bits[2] = input_port(name=i, id=3)
  j: bits[2] = input_port(name=j, id=4)
  old: bits[8][3][2] = register_read(register=mem, id=5)
  zero: bits[1] = literal(value=0, id=6)
  one: bits[1] = literal(value=1, id=7)
  a: bits[8][3] = array_index(old, indices=[zero], id=8)
  b: bits[8][3] = array_index(old, indices=[one], id=9)
  first: bits[8][3][2] = array_update(old, b, indices=[zero], id=10)
  swap: bits[8][3][2] = array_update(first, a, indices=[one], id=11)
  data: bits[8] = literal(value=42, id=12)
  next: bits[8][3][2] = array_update(swap, data, indices=[i, j], id=13)
  write: () = register_write(next, register=mem, load_enable=en, reset=rst, id=14)
  out: () = output_port(old, name=out, id=15)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let oracle = BlockEvaluator::prepare(&package, "dut")?;
    let mut state = oracle.initial_state(RegisterInit::AllZeros)?;
    let discarded = [
        IrValue::bool(false),
        IrValue::bool(true),
        IrValue::make_ubits(2, 0)?,
        IrValue::make_ubits(2, 0)?,
    ];
    for (cycle, (rst, en, i, j)) in [
        (true, false, 0, 0),
        (false, true, 0, 3), // A flattened index would clobber row 1.
        (false, true, 2, 1),
        (false, false, 0, 1),
        (false, true, 1, 2),
        (true, true, 1, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let inputs = [
            IrValue::bool(rst),
            IrValue::bool(en),
            IrValue::make_ubits(2, i)?,
            IrValue::make_ubits(2, j)?,
        ];
        let expected = oracle.step(&state, &inputs)?;
        sim.settle(&discarded)?;
        if cycle % 2 == 0 {
            sim.tick(&inputs)?;
        } else {
            sim.settle(&inputs)?;
            assert_eq!(sim.snapshot()?.values(), state.values());
            assert_eq!(sim.output(0)?, expected.outputs[0]);
            sim.commit()?;
        }
        assert!(sim.commit().is_err());
        assert_eq!(sim.output(0)?, expected.outputs[0]);
        state = expected.next_state;
        assert_eq!(sim.snapshot()?.values(), state.values(), "cycle {cycle}");
    }
    Ok(())
}

/// A failed commit discards the working copy. A failed tick may already have
/// overwritten committed memory, even if a working copy was allocated earlier.
#[test]
fn failed_tick_requires_restore_but_failed_commit_preserves_state() -> Result {
    let ir = r#"package checked
top block dut(clk: clock, d: bits[8], q: bits[8]) {
  reg mem(bits[8][2])
  d: bits[8] = input_port(name=d, id=1)
  old: bits[8][2] = register_read(register=mem, id=2)
  index: bits[1] = literal(value=0, id=3)
  read: bits[8] = array_index(old, indices=[index], id=4)
  next: bits[8][2] = array_update(old, d, indices=[index], id=5)
  write: () = register_write(next, register=mem, id=6)
  q: () = output_port(read, name=q, id=7)
  zero: bits[8] = literal(value=0, id=8)
  ok: bits[1] = ne(d, zero, id=9)
  t: token = after_all(id=10)
  check: token = assert(t, ok, message="zero write", label="check", id=11)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let mut sim = code.new_continuation(RegisterInit::AllZeros)?;
    let good = [IrValue::make_ubits(8, 7)?];
    let bad = [IrValue::make_ubits(8, 0)?];
    sim.tick(&good)?;
    let saved = sim.snapshot()?;
    let foreign =
        BlockEvaluator::prepare(&package, "dut")?.initial_state(RegisterInit::AllZeros)?;
    // A rejected restore cancels a pending edge but leaves the committed state
    // intact.
    sim.settle(&[IrValue::make_ubits(8, 5)?])?;
    assert!(matches!(
        sim.restore(&foreign),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ForeignState))
    ));
    assert!(sim.commit().is_err());
    assert_eq!(sim.snapshot()?.values(), saved.values());
    assert_eq!(sim.output(0)?, good[0]);
    sim.settle(&bad)?;
    assert!(matches!(
        sim.commit(),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(_)))
    ));
    assert!(sim.commit().is_err());
    assert_eq!(sim.snapshot()?.values(), saved.values());
    // Invalid drives fail before executing native code.
    assert!(sim.tick(&[]).is_err());
    assert_eq!(sim.snapshot()?.values(), saved.values());
    sim.tick(&[IrValue::make_ubits(8, 5)?])?;
    assert_eq!(sim.output(0)?, good[0]);

    assert!(matches!(
        sim.tick(&bad),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(_)))
    ));
    // The rejected tick must not publish the newly read 5.
    assert_eq!(sim.output(0)?, good[0]);
    assert!(sim.snapshot().is_err());
    assert!(sim.commit().is_err());
    assert!(sim.tick(&good).is_err());
    assert!(sim.settle(&good).is_err());
    // Only a successful restore can recover a failed in-place tick.
    assert!(sim.restore(&foreign).is_err());
    assert!(matches!(
        sim.snapshot(),
        Err(CompiledBlockError::NeedsRestore)
    ));
    sim.restore(&saved)?;
    sim.settle(&good)?;
    assert_eq!(sim.output(0)?, good[0]);
    sim.commit()?;
    assert_eq!(sim.snapshot()?.values(), saved.values());
    Ok(())
}
