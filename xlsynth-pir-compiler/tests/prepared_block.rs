// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;

use xlsynth_pir::block_eval::{BlockEvalError, BlockValueKind, RegisterInit, test_fixtures};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_pir_compiler::CompilerError;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

// Writing q succeeds even on an edge where writes to r conflict. The runtime
// must discard both staged registers and the newly sampled outputs on failure.
const TWO_REGISTERS: &str = r#"package design
top block dut(clk: clock, data: bits[8], x: bits[1], y: bits[1], out: bits[8]) {
  reg q(bits[8])
  reg r(bits[8])
  data: bits[8] = input_port(name=data, id=1)
  x: bits[1] = input_port(name=x, id=2)
  y: bits[1] = input_port(name=y, id=3)
  old_q: bits[8] = register_read(register=q, id=4)
  old_r: bits[8] = register_read(register=r, id=9)
  out: () = output_port(old_q, name=out, id=5)
  wq: () = register_write(data, register=q, id=6)
  wx: () = register_write(data, register=r, load_enable=x, id=7)
  wy: () = register_write(old_q, register=r, load_enable=y, id=8)
}"#;

#[test]
fn port_bindings_check_names_owners_and_value_shapes() {
    let package = Parser::new(TWO_REGISTERS)
        .parse_and_validate_package()
        .unwrap();
    let code = CompiledBlock::compile(&package, "dut").unwrap();
    for (names, expected) in [
        (vec!["oops"], "unknown block input 'oops'"),
        (vec!["data", "data", "y"], "duplicate block input 'data'"),
        (vec!["data", "x"], "missing block input 'y'"),
    ] {
        assert!(
            matches!(code.bind_inputs(&names), Err(CompiledBlockError::Compiler(
            CompilerError::InvalidArgument(message))) if message == expected)
        );
    }
    assert!(
        matches!(code.bind_output("unknown"), Err(CompiledBlockError::Compiler(
        CompilerError::InvalidArgument(message))) if message == "unknown block output 'unknown'")
    );

    let other = CompiledBlock::compile(&package, "dut").unwrap();
    let other_binding = other.bind_inputs(&["y", "data", "x"]).unwrap();
    let other_port = other.bind_output("out").unwrap();
    let port = code.bind_output("out").unwrap();
    let binding = code.bind_inputs(&["y", "data", "x"]).unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();
    let values = [
        IrValue::bool(false),
        IrValue::make_ubits(8, 42).unwrap(),
        IrValue::bool(true),
    ];
    let mut peer = code
        .new_continuation(RegisterInit::Supplied(vec![values[1].clone(); 2]))
        .unwrap();
    assert!(instance.read_output(&port).is_err());
    assert!(instance.tick_bound(&other_binding, &values).is_err());
    assert!(matches!(
        instance.tick_bound(&binding, &values[..2]),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ValueCount {
            kind: BlockValueKind::Input,
            expected: 3,
            actual: 2
        }))
    ));
    let wrong = [
        values[0].clone(),
        IrValue::make_tuple(&[values[1].clone()]),
        values[2].clone(),
    ];
    assert!(
        matches!(instance.tick_bound(&binding, &wrong), Err(CompiledBlockError::Evaluation(
        BlockEvalError::ValueType { name, .. })) if name == "data")
    );

    instance.tick_bound(&binding, &values).unwrap();
    peer.tick_bound(&binding, &values).unwrap();
    assert!(instance.read_output(&other_port).is_err());
    assert_eq!(
        instance.read_output(&port).unwrap(),
        IrValue::make_ubits(8, 0).unwrap()
    );
    assert_eq!(peer.read_output(&port).unwrap(), values[1]);
    assert_eq!(
        instance.snapshot().unwrap().values(),
        [values[1].clone(), values[1].clone()]
    );
}

#[test]
fn output_and_register_commit_is_atomic_and_restore_discards_old_outputs() {
    let package = Parser::new(TWO_REGISTERS)
        .parse_and_validate_package()
        .unwrap();
    let code = CompiledBlock::compile(&package, "dut").unwrap();
    let other = CompiledBlock::compile(&package, "dut").unwrap();
    let foreign = other.initial_state(RegisterInit::AllZeros).unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();
    let zero = IrValue::make_ubits(8, 0).unwrap();
    let a = IrValue::make_ubits(8, 13).unwrap();
    let b = IrValue::make_ubits(8, 24).unwrap();
    instance
        .tick(&[a.clone(), IrValue::bool(true), IrValue::bool(false)])
        .unwrap();
    let saved = instance.snapshot().unwrap();
    assert_eq!(saved.values(), [a.clone(), a.clone()]);
    assert!(matches!(
        instance.tick(&[b.clone(), IrValue::bool(true), IrValue::bool(true)]),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ConflictingWrites {
            register, first: 7, second: 8
        })) if register == "r"
    ));
    assert!(matches!(
        instance.tick_without_assertions(&[b.clone(), IrValue::bool(true), IrValue::bool(true)]),
        Err(CompiledBlockError::Evaluation(
            BlockEvalError::ConflictingWrites { .. }
        ))
    ));
    assert!(matches!(
        instance.restore(&foreign),
        Err(CompiledBlockError::Evaluation(BlockEvalError::ForeignState))
    ));
    assert_eq!(instance.output(0).unwrap(), zero);
    assert_eq!(instance.snapshot().unwrap().values(), saved.values());

    let valid = [b.clone(), IrValue::bool(false), IrValue::bool(true)];
    instance.tick(&valid).unwrap();
    let owned_output = instance.output(0).unwrap();
    assert_eq!(owned_output, a);
    assert_eq!(
        instance.snapshot().unwrap().values(),
        [b.clone(), a.clone()]
    );
    instance.restore(&saved).unwrap();
    assert!(instance.output(0).is_err());
    assert_eq!(owned_output, a);
    instance.tick(&valid).unwrap();
    let expected = code.step(&saved, &valid).unwrap();
    assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
    assert_eq!(
        instance.snapshot().unwrap().values(),
        expected.next_state.values()
    );
}

#[test]
fn idle_ticks_follow_port_bindings_and_resample_after_settle_and_restore() {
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
    let reversed = code.bind_inputs(&["en", "d"]).unwrap();
    let mut instance = code.new_continuation(RegisterInit::AllZeros).unwrap();
    let zero = instance.snapshot().unwrap();

    // The same caller values drive different ports after rebinding.
    let hold = [IrValue::bool(true), IrValue::bool(false)];
    instance.tick(&hold).unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(true));
    instance.tick_bound(&reversed, &hold).unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(false));
    assert!(instance.tick_bound(&reversed, &hold[..1]).is_err());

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
    instance.restore(&zero).unwrap();
    instance.tick(&load).unwrap();
    assert_eq!(instance.output(0).unwrap(), IrValue::bool(true));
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
    assert!(matches!(
        instance.tick(&low),
        Err(CompiledBlockError::Evaluation(BlockEvalError::Runtime(_)))
    ));
    assert_eq!(instance.output(0).unwrap(), high[0]);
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
    assert_eq!(instance.snapshot().unwrap().values(), saved.values());
    assert_eq!(instance.output(0).unwrap(), saved.values()[0]);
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
