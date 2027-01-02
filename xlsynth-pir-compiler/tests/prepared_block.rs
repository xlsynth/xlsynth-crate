// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;

use xlsynth_pir::block_eval::{BlockEvalError, BlockValueKind, RegisterInit, test_fixtures};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

// Port declaration order differs from node order. An assertion guards
// the caller's choice of source for the second register.
const TWO_REGISTERS: &str = r#"package design
top block dut(clk: clock, y: bits[1], data: bits[8], x: bits[1], out: bits[8]) {
  reg q(bits[8])
  reg r(bits[8])
  data: bits[8] = input_port(name=data, id=1)
  x: bits[1] = input_port(name=x, id=2)
  y: bits[1] = input_port(name=y, id=3)
  old_q: bits[8] = register_read(register=q, id=4)
  old_r: bits[8] = register_read(register=r, id=9)
  out: () = output_port(old_q, name=out, id=5)
  wq: () = register_write(data, register=q, id=6)
  selected: bits[8] = sel(y, cases=[data, old_q], id=7)
  enabled: bits[1] = or(x, y, id=8)
  wr: () = register_write(selected, register=r, load_enable=enabled, id=10)
  ok: bits[1] = nand(x, y, id=11)
  t: token = after_all(id=12)
  check: token = assert(t, ok, message="both sources enabled", label="single", id=13)
}"#;

#[test]
fn declaration_order_inputs_and_indexed_outputs() -> Result<(), Box<dyn std::error::Error>> {
    let package = Parser::new(TWO_REGISTERS).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    assert_eq!(
        code.inputs()
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>(),
        ["y", "data", "x"]
    );
    assert_eq!(code.outputs()[0].name, "out");
    let values = [
        IrValue::bool(false),
        IrValue::make_ubits(8, 42)?,
        IrValue::bool(true),
    ];
    let mut bad_count = code.new_continuation(RegisterInit::AllZeros)?;
    assert!(matches!(
        bad_count.tick(&values[..2]),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ValueCount {
            kind: BlockValueKind::Input,
            expected: 3,
            actual: 2
        }))
    ));
    assert!(matches!(
        bad_count.tick(&values),
        Err(CompiledBlockError::FailedTick)
    ));
    let mut bad_type = code.new_continuation(RegisterInit::AllZeros)?;
    let mut wrong = values.clone();
    wrong[1] = IrValue::make_tuple(&[values[1].clone()]);
    assert!(matches!(
        bad_type.tick(&wrong),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ValueType {
            kind: BlockValueKind::Input, name, ..
        })) if name == "data"
    ));

    let mut instance = code.new_continuation(RegisterInit::AllZeros)?;
    let mut peer = code.new_continuation(RegisterInit::Supplied(vec![values[1].clone(); 2]))?;
    assert!(instance.output(0).is_err());
    instance.tick(&values)?;
    peer.tick(&values)?;
    assert!(instance.output(1).is_err());
    assert_eq!(instance.output(0)?, IrValue::make_ubits(8, 0)?);
    assert_eq!(peer.output(0)?, values[1]);
    assert_eq!(
        instance.snapshot()?.values(),
        [values[1].clone(), values[1].clone()]
    );
    Ok(())
}

#[test]
fn failed_scalar_tick_invalidates_samples_and_state() -> Result<(), Box<dyn std::error::Error>> {
    let package = Parser::new(TWO_REGISTERS).parse_and_validate_package()?;
    let code = CompiledBlock::compile(&package, "dut")?;
    let mut instance = code.new_continuation(RegisterInit::AllZeros)?;
    let a = IrValue::make_ubits(8, 13)?;
    let b = IrValue::make_ubits(8, 24)?;
    instance.tick(&[IrValue::bool(false), a.clone(), IrValue::bool(true)])?;
    let saved = instance.snapshot()?;
    assert_eq!(saved.values(), [a.clone(), a.clone()]);
    assert_eq!(instance.output(0)?, IrValue::make_ubits(8, 0)?);
    let invalid = [IrValue::bool(true), b.clone(), IrValue::bool(true)];
    assert!(matches!(instance.tick(&invalid),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)))
            if matches!(&failure.assertion_failures[..], [a] if a.label == "single")
    ));
    assert!(matches!(
        instance.tick_without_assertions(&invalid),
        Err(CompiledBlockError::FailedTick)
    ));
    assert!(matches!(
        instance.snapshot(),
        Err(CompiledBlockError::FailedTick)
    ));
    assert!(matches!(
        instance.output(0),
        Err(CompiledBlockError::FailedTick)
    ));
    assert!(matches!(
        instance.reset(RegisterInit::AllZeros),
        Err(CompiledBlockError::FailedTick)
    ));

    let mut fresh = code.new_continuation(RegisterInit::Supplied(saved.values().to_vec()))?;
    let valid = [IrValue::bool(true), b.clone(), IrValue::bool(false)];
    fresh.tick(&valid)?;
    let owned_output = fresh.output(0)?;
    assert_eq!(fresh.snapshot()?.values(), [b, a.clone()]);
    fresh.reset(RegisterInit::Supplied(saved.values().to_vec()))?;
    assert!(fresh.output(0).is_err());
    assert_eq!(owned_output, a);
    fresh.tick(&valid)?;
    let expected = code.step(&saved, &valid)?;
    assert_eq!(fresh.output(0)?, expected.outputs[0]);
    assert_eq!(fresh.snapshot()?.values(), expected.next_state.values());
    Ok(())
}

#[test]
fn idle_ticks_resample_after_settle_and_trial_reset() {
    let source = r#"package design
top block dut(clk: clock, d: bits[1], en: bits[1], out: bits[1]) {
  reg q(bits[1])
  d: bits[1] = input_port(name=d, id=1)
  en: bits[1] = input_port(name=en, id=2)
  q: bits[1] = register_read(register=q, id=3)
  w: () = register_write(d, register=q, load_enable=en, id=4)
  changed: bits[1] = xor(d, q, id=5)
  out: () = output_port(changed, name=out, id=6)
}"#;
    let package = Parser::new(source).parse_and_validate_package().unwrap();
    let code = CompiledBlock::compile(&package, "dut").unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();

    let hold = [IrValue::bool(true), IrValue::bool(false)];
    instance.tick(&hold).unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(true));
    instance
        .tick(&[IrValue::bool(false), IrValue::bool(true)])
        .unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(false));

    // Identical inputs must still advance q before the output can repeat.
    let load = [IrValue::bool(true), IrValue::bool(true)];
    for changed in [true, false, false] {
        instance.tick(&load).unwrap();
        assert_eq!(instance.output(0).unwrap(), IrValue::bool(changed));
    }

    instance
        .settle(&[IrValue::bool(false), IrValue::bool(false)])
        .unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(true));
    instance.tick(&load).unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(false));
    for _ in 0..2 {
        instance.reset(RegisterInit::AllZeros).unwrap();
        assert!(instance.output(0).is_err());
        for expected in [true, false, false] {
            instance.tick(&load).unwrap();
            assert_eq!(instance.output(0).unwrap(), IrValue::bool(expected));
        }
    }
}

#[test]
fn settling_samples_drives_and_current_registers_without_an_edge() {
    let source = r#"package design
top block dut(clk: clock, d: bits[1], out: bits[1]) {
  reg q(bits[1])
  d: bits[1] = input_port(name=d, id=1)
  q: bits[1] = register_read(register=q, id=2)
  w: () = register_write(d, register=q, id=3)
  changed: bits[1] = xor(d, q, id=4)
  out: () = output_port(changed, name=out, id=5)
  t: token = after_all(id=6)
  check: token = assert(t, d, message="d must be high at the edge", label="driven", id=7)
  hit: () = cover(d, label="high", id=8)
}"#;
    let package = Parser::new(source).parse_and_validate_package().unwrap();
    let code = CompiledBlock::compile(&package, "dut").unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();
    let low = [IrValue::bool(false)];
    let high = [IrValue::bool(true)];

    instance.settle(&low).unwrap();
    assert_eq!(instance.output(0).unwrap(), low[0]);
    instance.settle(&high).unwrap();
    assert_eq!(instance.output(0).unwrap(), high[0]);
    assert!(instance.settle(&[]).is_err());
    instance.settle(&low).unwrap();
    assert!(matches!(
        instance.commit(),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(_)))
    ));
    assert_eq!(instance.output(0).unwrap(), low[0]);
    assert_eq!(instance.snapshot().unwrap().values(), low);

    let edge = instance.tick(&high).unwrap();
    assert!(matches!(&edge.cover_counts[..], [hit] if hit.count == 1));
    assert_eq!(instance.output(0).unwrap(), high[0]);
    instance.settle(&high).unwrap();
    assert_eq!(instance.output(0).unwrap(), low[0]);
    assert_eq!(instance.snapshot().unwrap().values(), high);
}

#[test]
fn marked_child_read_clamps_during_settle_and_tick() {
    let package = Parser::new(test_fixtures::CHILD_BOUNDS)
        .parse_and_validate_package()
        .unwrap();
    let code = CompiledBlock::compile(&package, "parent").unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();
    let data = IrValue::parse_typed("[bits[8]:11, bits[8]:22]").unwrap();
    let out_of_bounds = [data, IrValue::make_ubits(2, 2).unwrap()];
    instance.settle(&out_of_bounds).unwrap();
    assert_eq!(
        instance.output(0).unwrap(),
        IrValue::make_ubits(8, 0).unwrap()
    );
    instance.tick(&out_of_bounds).unwrap();
    instance.settle(&out_of_bounds).unwrap();
    assert_eq!(
        instance.output(0).unwrap(),
        IrValue::make_ubits(8, 22).unwrap()
    );
}

#[test]
fn masking_assertions_preserves_events_for_one_edge() {
    let source = r#"package design
fn lookup(i: bits[2] id=1) -> bits[8] {
  t: token = after_all(id=2)
  no: bits[1] = literal(value=0, id=3)
  yes: bits[1] = literal(value=1, id=4)
  check: token = assert(t, no, message="bad call", label="called", id=5)
  tr: token = trace(check, yes, format="i={}", data_operands=[i], verbosity=0, id=6)
  hit: () = cover(yes, label="lookup", id=7)
  data: bits[8][2] = literal(value=[17, 29], id=8)
  ret selected: bits[8] = array_index(data, indices=[i], assumed_in_bounds=true, id=9)
}
top block dut(clk: clock, i: bits[2], out: bits[8]) {
  reg q(bits[8])
  i: bits[2] = input_port(name=i, id=10)
  q: bits[8] = register_read(register=q, id=11)
  d: bits[8] = invoke(i, to_apply=lookup, id=12)
  w: () = register_write(d, register=q, id=13)
  out: () = output_port(q, name=out, id=14)
}"#;
    let package = Parser::new(source).parse_and_validate_package().unwrap();
    let code = CompiledBlock::compile(&package, "dut").unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();
    let inputs = [IrValue::make_ubits(2, 3).unwrap()];
    // Even once q stops changing, every masked tick must fire both events.
    for _ in 0..3 {
        let edge = instance.tick_without_assertions(&inputs).unwrap();
        assert!(matches!(&edge.trace_messages[..], [tr] if tr.message == "i=3"));
        assert!(matches!(&edge.cover_counts[..], [hit] if hit.count == 1));
    }
    let saved = instance.snapshot().unwrap();
    assert_eq!(saved.values(), [IrValue::make_ubits(8, 29).unwrap()]);
    assert!(matches!(
        instance.tick(&inputs),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(failure)))
            if matches!(&failure.assertion_failures[..], [a] if a.label == "called")
    ));
    assert!(matches!(
        instance.snapshot(),
        Err(CompiledBlockError::FailedTick)
    ));
    assert!(matches!(
        instance.output(0),
        Err(CompiledBlockError::FailedTick)
    ));
}

#[test]
fn memoization_checks_every_argument_and_preserves_covers() {
    for with_cover in [false, true] {
        let mut ir = String::from(
            r#"package design
fn mix(x: bits[129] id=1, y: bits[64] id=2) -> bits[64] {
  v0: bits[64] = bit_slice(x, start=65, width=64, id=3)
"#,
        );
        if with_cover {
            ir.push_str(
                r#"  flag: bits[1] = bit_slice(y, start=0, width=1, id=4)
  hit: () = cover(flag, label="sample", id=5)
"#,
            );
        }
        // Keep the body above the cost threshold with and without the cover.
        for i in 1..=256 {
            writeln!(ir, "  v{i}: bits[64] = add(v{}, y, id={})", i - 1, i + 5).unwrap();
        }
        ir.push_str(
            r#"  ret result: bits[64] = add(v256, y, id=262)
}
top block dut(clk: clock, x: bits[129], y: bits[64], bias: bits[64], q: bits[64]) {
  x: bits[129] = input_port(name=x, id=263)
  y: bits[64] = input_port(name=y, id=264)
  bias: bits[64] = input_port(name=bias, id=265)
  result: bits[64] = invoke(x, y, to_apply=mix, id=266)
  combined: bits[64] = xor(result, bias, id=267)
  q: () = output_port(combined, name=q, id=268)
}"#,
        );
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        let block = CompiledBlock::compile(&package, "dut").unwrap();
        if let Some(count) = block.memoized_sites() {
            assert_eq!(count, usize::from(!with_cover));
        }
        let mut instance = block.new_continuation(RegisterInit::AllZeros).unwrap();
        // Change an input outside the memo key so repeated arguments reach
        // the call-site cache even when the block would otherwise be idle.
        let keys = [
            (0, 1),
            (0, 1),
            (1, 1),
            (1, 3),
            (1, 3),
            (1, (1u64 << 63) | 3),
        ];
        for (bias, (high, y)) in (0u64..).zip(keys) {
            let mut bytes = [0; 17];
            bytes[16] = high;
            let x = IrValue::Bits(IrBits::from_le_bytes(129, &bytes).unwrap());
            let edge = instance
                .tick(&[
                    x,
                    IrValue::make_ubits(64, y).unwrap(),
                    IrValue::make_ubits(64, bias).unwrap(),
                ])
                .unwrap();
            if with_cover {
                assert!(matches!(&edge.cover_counts[..], [hit] if hit.count == 1));
            }
            let expected = (u64::from(high) << 63).wrapping_add(257u64.wrapping_mul(y)) ^ bias;
            assert_eq!(
                instance.output(0).unwrap(),
                IrValue::make_ubits(64, expected).unwrap()
            );
        }
    }
}

#[test]
fn memoized_scalar_argument_with_wide_result() {
    let mut ir = String::from(
        r#"package design
fn expand(x: bits[5] id=1) -> bits[65] {
  v0: bits[5] = identity(x, id=2)
"#,
    );
    // Cross the memoization threshold while preserving x modulo 32.
    for i in 1..=256 {
        writeln!(ir, "  v{i}: bits[5] = add(v{}, x, id={})", i - 1, i + 2).unwrap();
    }
    ir.push_str(
        r#"  zeros: bits[60] = literal(value=0, id=259)
  ret result: bits[65] = concat(v256, zeros, id=260)
}
top block dut(clk: clock, x: bits[5], tag: bits[1], q: bits[65], t: bits[1]) {
  x: bits[5] = input_port(name=x, id=261)
  tag: bits[1] = input_port(name=tag, id=262)
  result: bits[65] = invoke(x, to_apply=expand, id=263)
  q: () = output_port(result, name=q, id=264)
  t: () = output_port(tag, name=t, id=265)
}"#,
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let block = CompiledBlock::compile(&package, "dut").unwrap();
    if let Some(count) = block.memoized_sites() {
        assert_eq!(count, 1);
    }
    let mut instance = block.new_continuation(RegisterInit::AllZeros).unwrap();
    for (i, x) in [1u8, 1, 17, 17, 0, 0].into_iter().enumerate() {
        let tag = IrValue::bool(i % 2 != 0);
        instance
            .tick(&[IrValue::make_ubits(5, u64::from(x)).unwrap(), tag.clone()])
            .unwrap();
        let mut bytes = [0; 9];
        bytes[7] = x << 4;
        bytes[8] = x >> 4;
        assert_eq!(
            instance.output(0).unwrap(),
            IrValue::Bits(IrBits::from_le_bytes(65, &bytes).unwrap())
        );
        assert_eq!(instance.output(1).unwrap(), tag);
    }
}
