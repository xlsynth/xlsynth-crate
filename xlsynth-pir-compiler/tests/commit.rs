// SPDX-License-Identifier: Apache-2.0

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

/// All three writes have identical data. The enable bits alone determine
/// the first conflicting pair, and an active reset suppresses all conflicts.
#[test]
fn conflict_reports_first_two_enabled_writers() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package writes
top block dut(clk: clock, rst_n: bits[1], en: bits[3], out: bits[1]) {
  #![reset(port="rst_n", asynchronous=false, active_low=true)]
  reg r(bits[1], reset_value=1)
  rst_n: bits[1] = input_port(name=rst_n, id=1)
  en: bits[3] = input_port(name=en, id=2)
  a: bits[1] = bit_slice(en, start=0, width=1, id=3)
  b: bits[1] = bit_slice(en, start=1, width=1, id=4)
  c: bits[1] = bit_slice(en, start=2, width=1, id=5)
  q: bits[1] = register_read(register=r, id=6)
  d: bits[1] = not(q, id=7)
  wa: () = register_write(d, register=r, load_enable=a, reset=rst_n, id=8)
  wb: () = register_write(d, register=r, load_enable=b, reset=rst_n, id=9)
  wc: () = register_write(d, register=r, load_enable=c, reset=rst_n, id=10)
  out: () = output_port(q, name=out, id=11)
}"#;
    let package = Parser::new(ir).parse_and_validate_package()?;
    let block = CompiledBlock::compile(&package, "dut")?;
    let mut split = block.new_continuation(RegisterInit::AllZeros)?;
    let mut tick = block.new_continuation(RegisterInit::AllZeros)?;
    for mask in 0u64..8 {
        let enables = IrValue::make_ubits(3, mask)?;
        let reset = [IrValue::bool(false), enables.clone()];
        split.settle(&reset)?;
        split.commit()?;
        tick.tick(&reset)?;
        assert_eq!(split.snapshot()?.values(), &[IrValue::bool(true)]);
        assert_eq!(tick.snapshot()?.values(), split.snapshot()?.values());

        let inputs = [IrValue::bool(true), enables];
        split.settle(&inputs)?;
        assert_eq!(split.output(0)?, IrValue::bool(true));
        let pair = match mask {
            0b011 | 0b111 => Some((8, 9)),
            0b101 => Some((8, 10)),
            0b110 => Some((9, 10)),
            _ => None,
        };
        for result in [split.commit(), tick.tick(&inputs)] {
            if let Some(pair) = pair {
                assert!(
                    matches!(
                        result,
                        Err(CompiledBlockError::Evaluation(BlockEvalError::ConflictingWrites {
                            register, first, second,
                        })) if register == "r" && (first, second) == pair
                    ),
                    "mask {mask:03b}"
                );
            } else {
                result?;
            }
        }
        // Only a single enabled writer toggles r. Holds and failed edges leave
        // it set.
        let expected = [IrValue::bool(mask.count_ones() != 1)];
        assert_eq!(split.snapshot()?.values(), &expected, "mask {mask:03b}");
        assert_eq!(tick.snapshot()?.values(), &expected, "mask {mask:03b}");
    }
    // A successful edge after conflicts must not inherit a stale diagnostic.
    let valid = [IrValue::bool(true), IrValue::make_ubits(3, 4)?];
    split.settle(&valid)?;
    split.commit()?;
    tick.tick(&valid)?;
    assert_eq!(split.snapshot()?.values(), &[IrValue::bool(false)]);
    assert_eq!(tick.snapshot()?.values(), split.snapshot()?.values());
    Ok(())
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
    // Assertions take precedence over conflicts unless explicitly masked.
    let both = [IrValue::bool(false), IrValue::bool(true)];
    dut.settle(&both).unwrap();
    assert!(matches!(
        dut.commit(),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)))
            if failure.assertion_failures.len() == 1
    ));
    assert!(matches!(
        dut.tick_without_assertions(&both),
        Err(CompiledBlockError::Evaluation(
            BlockEvalError::ConflictingWrites {
                first: 6,
                second: 7,
                ..
            }
        ))
    ));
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
    // An unchanged register and identical inputs must not suppress events
    // when a block has both conflict checks and observable effects.
    for _ in 0..2 {
        let events = dut.tick(&high).unwrap();
        assert!(matches!(&events.cover_counts[..], [hit] if hit.count == 1));
        assert!(matches!(&events.trace_messages[..], [tr] if tr.message == "d=1"));
    }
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
