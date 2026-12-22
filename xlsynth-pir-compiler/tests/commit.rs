// SPDX-License-Identifier: Apache-2.0

use bitvec::field::BitField;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, RegisterInit, test_fixtures};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

#[test]
fn settle_commit_matches_tick_with_reset_hold_and_simultaneous_writes() {
    let package = Parser::new(test_fixtures::MIXED_RESET)
        .parse_and_validate_package()
        .unwrap();
    let block = CompiledBlock::compile(&package, "pair").unwrap();
    let mut split = block.new_continuation(RegisterInit::AllZeros).unwrap();
    let mut direct = block.new_continuation(RegisterInit::AllZeros).unwrap();
    assert!(split.commit().is_err());
    for control in [0, 5, 7, 1, 4, 3, 2, 6, 7] {
        let inputs = [1, 2, 4].map(|bit| IrValue::bool(control & bit != 0));
        split
            .settle(&[
                IrValue::bool(true),
                IrValue::bool(false),
                IrValue::bool(false),
            ])
            .unwrap();
        split.settle(&inputs).unwrap();
        assert_eq!(
            split.snapshot().unwrap().values(),
            direct.snapshot().unwrap().values()
        );
        direct.tick(&inputs).unwrap();
        split.commit().unwrap();
        assert!(split.commit().is_err());
        for port in 0..2 {
            assert_eq!(split.output(port).unwrap(), direct.output(port).unwrap());
        }
        assert_eq!(
            split.snapshot().unwrap().values(),
            direct.snapshot().unwrap().values()
        );
    }

    let saved = split.snapshot().unwrap();
    let drives = [
        IrValue::bool(false),
        IrValue::bool(true),
        IrValue::bool(false),
    ];
    split.settle(&drives).unwrap();
    split.restore(&saved).unwrap();
    assert!(split.commit().is_err());
    split.settle(&drives).unwrap();
    assert!(split.settle(&[]).is_err());
    assert!(split.commit().is_err());
    split.settle(&drives).unwrap();
    split.tick(&drives).unwrap();
    assert!(split.commit().is_err());
}

#[test]
fn only_final_settle_generates_events_and_failed_commit_is_atomic() {
    let ir = r#"package example
top block dut(clk: clock, d: bits[1], en: bits[1], out: bits[1]) {
  reg q(bits[1])
  d: bits[1] = input_port(name=d, id=1)
  en: bits[1] = input_port(name=en, id=2)
  q: bits[1] = register_read(register=q, id=3)
  diff: bits[1] = xor(d, q, id=4)
  out: () = output_port(diff, name=out, id=5)
  enabled: bits[1] = literal(value=1, id=12)
  w: () = register_write(d, register=q, load_enable=enabled, id=6)
  other: () = register_write(q, register=q, load_enable=en, id=7)
  t: token = after_all(id=8)
  check: token = assert(t, d, message="must be high", label="high", id=9)
  hit: () = cover(d, label="seen", id=10)
  tr: token = trace(check, d, format="d={}", data_operands=[d], verbosity=0, id=11)
}"#;
    let package = Parser::new(ir).parse_and_validate_package().unwrap();
    let block = CompiledBlock::compile(&package, "dut").unwrap();
    let mut dut = block.new_continuation(RegisterInit::AllZeros).unwrap();
    let low = [IrValue::bool(false), IrValue::bool(false)];
    let high = [IrValue::bool(true), IrValue::bool(false)];
    let conflict = [IrValue::bool(true), IrValue::bool(true)];
    dut.settle(&conflict).unwrap();
    assert!(matches!(
        dut.commit(),
        Err(CompiledBlockError::Evaluation(
            BlockEvalError::ConflictingWrites { .. }
        ))
    ));
    assert!(dut.commit().is_err());
    assert_eq!(dut.snapshot().unwrap().values(), &low[..1]);
    assert_eq!(dut.output(0).unwrap(), high[0]);
    dut.settle(&low).unwrap();
    dut.settle(&high).unwrap();
    let edge = dut.commit().unwrap();
    assert!(matches!(&edge.cover_counts[..], [hit] if hit.count == 1));
    assert!(matches!(&edge.trace_messages[..], [tr] if tr.message=="d=1"));
    assert_eq!(dut.snapshot().unwrap().values(), &high[..1]);
    assert_eq!(dut.output(0).unwrap(), high[0]);
    dut.settle(&high).unwrap();
    assert_eq!(dut.output(0).unwrap(), low[0]);
    dut.settle(&low).unwrap();
    assert!(matches!(
        dut.commit(),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(_)))
    ));
    assert!(dut.commit().is_err());
    assert_eq!(dut.snapshot().unwrap().values(), &high[..1]);
}

#[test]
fn commit_applies_only_the_last_ram_write_and_invalidates_idle_outputs()
-> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package example
top block dut(clk: clock, addr: bits[1], data: bits[1], out: bits[1]) {
  reg mem(bits[1][2])
  addr: bits[1] = input_port(name=addr, id=1)
  data: bits[1] = input_port(name=data, id=2)
  old: bits[1][2] = register_read(register=mem, id=3)
  row: bits[1] = array_index(old, indices=[addr], id=4)
  out: () = output_port(row, name=out, id=5)
  next: bits[1][2] = array_update(old, data, indices=[addr], id=6)
  write: () = register_write(next, register=mem, id=7)
}"#;
    let package = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let block = CompiledBlock::compile(&package, "dut")?;
    let mut dut = block.new_continuation(RegisterInit::AllZeros)?;
    let idle = [IrValue::bool(false), IrValue::bool(false)];
    dut.tick(&idle)?;
    dut.tick(&idle)?;
    dut.settle(&[IrValue::bool(true), IrValue::bool(true)])?;
    dut.settle(&[IrValue::bool(false), IrValue::bool(true)])?;
    dut.commit()?;
    assert_eq!(dut.output(0)?, IrValue::bool(false));
    assert_eq!(
        dut.snapshot()?.values(),
        &[IrValue::parse_typed("[bits[1]:1, bits[1]:0]")?]
    );
    dut.tick(&idle)?;
    assert_eq!(dut.output(0)?, IrValue::bool(true));
    Ok(())
}

#[test]
fn native_drives_hold_between_ticks() -> Result<(), Box<dyn std::error::Error>> {
    let package = Parser::new(test_fixtures::MIXED_RESET)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let block = CompiledBlock::compile(&package, "pair")?;
    let mut native = block.new_continuation(RegisterInit::AllZeros)?;
    let mut reference = block.new_continuation(RegisterInit::AllZeros)?;
    let zeros = [
        IrValue::bool(false),
        IrValue::bool(false),
        IrValue::bool(false),
    ];
    // An invalid second port must not leave a stale idle-cache hit on
    // retry: the next native edge should see the last successful drives.
    for _ in 0..2 {
        native.tick(&zeros)?;
        reference.tick(&zeros)?;
    }
    let invalid = [IrValue::bool(true), IrValue::Token, IrValue::bool(false)];
    assert!(native.tick(&invalid).is_err());
    native.tick(&zeros)?;
    reference.tick(&zeros)?;
    assert!(!native.input_bits(0)?[0]);

    native.input_bits_mut(0)?.set(0, true);
    native.tick(&zeros)?;
    assert!(!native.input_bits(0)?[0]);
    reference.tick(&zeros)?;

    native.settle(&zeros)?;
    native.input_bits_mut(0)?.set(0, true);
    assert!(native.commit().is_err());

    for control in [1, 3, 7, 0, 2, 4, 5, 6] {
        let inputs = [1, 2, 4].map(|mask| IrValue::bool(control & mask != 0));
        for (index, value) in inputs.iter().enumerate() {
            native.input_bits_mut(index)?.set(0, value.to_bool()?);
        }
        // Repeat the same drives without rewriting them.
        for _ in 0..2 {
            reference.tick(&inputs)?;
            native.tick_native()?;
            for index in 0..2 {
                assert_eq!(
                    native.output_bits(index)?.load_le::<u64>(),
                    reference.output(index)?.to_u64()?
                );
            }
            assert_eq!(native.snapshot()?.values(), reference.snapshot()?.values());
        }
        reference.tick(&zeros)?;
        native.tick(&zeros)?;
        assert!(!native.input_bits(0)?[0]);
    }
    Ok(())
}
