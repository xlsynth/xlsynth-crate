// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::block::CompiledBlock;
use xlsynth_pir_compiler::{ExecutionContext, PirFunctionCompiler};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn shared_input_and_return_observe_old_rows_before_guarded_writes() -> Result {
    let ir = r#"package writes
top fn write(en: bits[1] id=1, a: bits[8][4] id=2, i: bits[3] id=3, j: bits[3] id=4) -> bits[8][4] {
  old: bits[8] = array_index(a, indices=[i], id=5)
  v: bits[8] = literal(value=42, id=6)
  first: bits[8][4] = array_update(a, v, indices=[i], id=7)
  second: bits[8][4] = array_update(first, old, indices=[j], id=8)
  ret selected: bits[8][4] = sel(en, cases=[a, second], id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let jit = PirFunctionCompiler::compile_package(&pkg)?;
    assert_eq!(jit.in_place_parameter(), Some(1));
    assert_eq!(jit.scratch_byte_count(), 0);
    let mut context = ExecutionContext::new(jit.metadata());
    for (enable, i, j, expected) in [
        (0u8, 0u8, 1u8, [1, 2, 3, 4]),
        (1, 0, 1, [42, 1, 3, 4]),
        (1, 0, 0, [1, 2, 3, 4]),
        (1, 5, 1, [1, 4, 3, 4]),
        (1, 3, 6, [1, 2, 3, 42]),
    ] {
        let mut data = [1u8, 2, 3, 4];
        let inputs = [&enable as *const u8, &i, &j];
        // SAFETY: each scalar occupies one byte. The four array bytes are
        // uniquely writable and the compiled graph needs no scratch.
        unsafe {
            jit.run_native_in_place(
                data.as_mut_ptr(),
                &inputs,
                std::ptr::null_mut(),
                0,
                &mut context,
            )?;
        }
        assert_eq!(data, expected);
        let original = IrValue::parse_typed("[bits[8]:1, bits[8]:2, bits[8]:3, bits[8]:4]")?;
        let borrowed = jit.run_ir_values(&[
            IrValue::bool(enable != 0),
            original,
            IrValue::make_ubits(3, i.into())?,
            IrValue::make_ubits(3, j.into())?,
        ])?;
        let expected = expected
            .into_iter()
            .map(|v| IrValue::make_ubits(8, v.into()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(borrowed, IrValue::make_array(&expected)?);
    }
    Ok(())
}

#[test]
fn projected_output_must_not_overwrite_a_register_during_settle() -> Result {
    let ir = r#"package preview
top block preview(clk: clock, i: bits[1], data: bits[8], out: bits[8][2]) {
  reg flag(bits[1])
  reg memory(bits[8][2])
  i: bits[1] = input_port(name=i, id=1)
  data: bits[8] = input_port(name=data, id=2)
  flag_q: bits[1] = register_read(register=flag, id=3)
  old: bits[8][2] = register_read(register=memory, id=4)
  n: bits[8][2] = array_update(old, data, indices=[i], id=5)
  set: () = register_write(i, register=flag, id=6)
  wr: () = register_write(n, register=memory, id=7)
  out: () = output_port(n, name=out, id=8)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let jit = CompiledBlock::compile_for_events(&pkg, "preview")?;
    let mut events = jit.new_event_continuation(RegisterInit::AllZeros)?;
    let initial = events.snapshot()?;
    events.settle(&[IrValue::bool(false), IrValue::make_ubits(8, 10)?])?;
    assert_eq!(
        events.output(0)?,
        IrValue::parse_typed("[bits[8]:10, bits[8]:0]")?
    );
    events.settle(&[IrValue::bool(true), IrValue::make_ubits(8, 7)?])?;
    assert_eq!(events.snapshot()?.values(), initial.values());
    let next = IrValue::parse_typed("[bits[8]:0, bits[8]:7]")?;
    assert_eq!(events.output(0)?, next);
    events.commit()?;
    assert_eq!(events.snapshot()?.values(), [IrValue::bool(true), next]);
    Ok(())
}

#[test]
fn independent_continuations_preserve_reads_resets_and_restores() -> Result {
    let ir = r#"package memories
top block mem(clk: clock, rst: bits[1], en: bits[1], i: bits[3], d: bits[8], q: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg ram(bits[8][4], reset_value=[1,2,3,4])
  rst: bits[1] = input_port(name=rst, id=1)
  en: bits[1] = input_port(name=en, id=2)
  i: bits[3] = input_port(name=i, id=3)
  d: bits[8] = input_port(name=d, id=4)
  old: bits[8][4] = register_read(register=ram, id=5)
  n: bits[8][4] = array_update(old, d, indices=[i], id=6)
  v: bits[8] = array_index(old, indices=[i], id=7)
  q: () = output_port(v, name=q, id=8)
  wr: () = register_write(n, register=ram, load_enable=en, reset=rst, id=9)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let jit = CompiledBlock::compile(&pkg, "mem")?;
    assert_eq!(jit.in_place_register_bytes(), 4);
    let mut events = jit.new_event_continuation(RegisterInit::AllZeros)?;
    let mut ticks = jit.new_tick_continuation(RegisterInit::AllZeros)?;
    let initial = events.snapshot()?;
    for _ in 0..2 {
        for (rst, en, i, d, old) in [
            (true, true, 0, 40, 0),
            (false, true, 1, 10, 2),
            (false, false, 1, 9, 10),
            (false, true, 7, 11, 4),
            (false, true, 3, 12, 4),
            (false, true, 3, 12, 12),
            (false, true, 0, 8, 1),
        ] {
            let inputs = [
                IrValue::bool(rst),
                IrValue::bool(en),
                IrValue::make_ubits(3, i)?,
                IrValue::make_ubits(8, d)?,
            ];
            let before = events.snapshot()?;
            events.settle(&[
                IrValue::bool(false),
                IrValue::bool(true),
                IrValue::make_ubits(3, 0)?,
                IrValue::make_ubits(8, 99)?,
            ])?;
            events.settle(&inputs)?;
            ticks.tick(&inputs)?;
            assert_eq!(events.snapshot()?.values(), before.values());
            assert_eq!(ticks.output(0)?, IrValue::make_ubits(8, old)?);
            assert_eq!(events.output(0)?, ticks.output(0)?);
            events.commit()?;
            assert_eq!(ticks.snapshot()?.values(), events.snapshot()?.values());
        }
        ticks.restore(&initial)?;
        events.restore(&initial)?;
    }
    Ok(())
}

#[test]
fn tuple_register_reads_old_row_and_resets_before_writing_the_same_field() -> Result {
    let ir = r#"package field
top block field(clk: clock, reset: bits[1], en: bits[1], d: bits[128], q: bits[128]) {
  reg state((bits[128], bits[128][3]))
  reset: bits[1] = input_port(name=reset, id=1)
  en: bits[1] = input_port(name=en, id=2)
  d: bits[128] = input_port(name=d, id=3)
  r: (bits[128], bits[128][3]) = register_read(register=state, id=4)
  old: bits[128][3] = tuple_index(r, index=1, id=5)
  previous: bits[128] = tuple_index(r, index=0, id=6)
  i: bits[2] = literal(value=1, id=7)
  data: bits[128] = array_index(old, indices=[i], id=8)
  initial: bits[128][3] = literal(value=[1, 2, 3], id=9)
  base: bits[128][3] = sel(reset, cases=[old, initial], id=10)
  changed: bits[128][3] = array_update(base, d, indices=[i], id=11)
  next_array: bits[128][3] = sel(en, cases=[base, changed], id=12)
  n: (bits[128], bits[128][3]) = tuple(data, next_array, id=13)
  wr: () = register_write(n, register=state, id=14)
  q: () = output_port(previous, name=q, id=15)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let jit = CompiledBlock::compile(&pkg, "field")?;
    assert_eq!(jit.in_place_register_bytes(), 64);
    let mut ticks = jit.new_tick_continuation(RegisterInit::AllZeros)?;
    let mut events = jit.new_event_continuation(RegisterInit::AllZeros)?;
    for (reset, enable, data, prev, read, stored) in [
        (true, false, 4, 0, 0, 2),
        (false, true, 8, 0, 2, 8),
        (false, false, 3, 2, 8, 8),
        (true, true, 9, 8, 8, 9),
        (true, false, 1, 8, 9, 2),
    ] {
        let drives = [
            IrValue::bool(reset),
            IrValue::bool(enable),
            IrValue::make_ubits(128, data)?,
        ];
        let before = ticks.snapshot()?;
        events.settle(&drives)?;
        assert_eq!(events.snapshot()?.values(), before.values());
        ticks.tick(&drives)?;
        events.commit()?;
        let expected = IrValue::parse_typed(&format!(
            "(bits[128]:{read}, [bits[128]:1, bits[128]:{stored}, bits[128]:3])"
        ))?;
        assert_eq!(events.output(0)?, IrValue::make_ubits(128, prev)?);
        assert_eq!(ticks.output(0)?, events.output(0)?);
        assert_eq!(ticks.snapshot()?.values(), [expected]);
        assert_eq!(events.snapshot()?.values(), ticks.snapshot()?.values());
    }
    Ok(())
}
