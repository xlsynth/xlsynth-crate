// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir_compiler::block::CompiledBlock;
use xlsynth_pir_compiler::{ExecutionContext, PirFunctionCompiler};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// An entire array or just its written row can be selected. The old row
/// spans two limbs, so treating it as write data would preclude aliasing.
#[test]
fn guarded_wide_rows_reuse_the_array_for_either_polarity() -> Result {
    for (body, write_when) in [
        (
            r#"changed: bits[128][3] = array_update(a, d, indices=[i], id=5)
  ret next: bits[128][3] = sel(en, cases=[a, changed], id=6)"#,
            1u8,
        ),
        (
            r#"old: bits[128] = array_index(a, indices=[i], id=5)
  row: bits[128] = sel(en, cases=[d, old], id=6)
  ret next: bits[128][3] = array_update(a, row, indices=[i], id=7)"#,
            0u8,
        ),
    ] {
        let ir = format!(
            r#"package guards
top fn write(a: bits[128][3] id=1, en: bits[1] id=2, i: bits[2] id=3, d: bits[128] id=4) -> bits[128][3] {{
  {body}
}}"#
        );
        let pkg = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let jit = PirFunctionCompiler::compile_package(&pkg)?;
        assert_eq!(jit.in_place_parameter(), Some(0));
        let mut context = ExecutionContext::new(jit.metadata());
        let mut scratch = vec![0u64; jit.scratch_byte_count().div_ceil(8)];
        let original = [[1u64, 2], [3, 4], [5, 6]];
        let data = [7u64, 8];
        for en in [0u8, 1] {
            for i in 0..4u8 {
                let mut expected = original;
                if en == write_when
                    && let Some(row) = expected.get_mut(usize::from(i))
                {
                    *row = data;
                }
                let mut shared = original;
                let mut separate = [[0u64; 2]; 3];
                let d = data.as_ptr().cast::<u8>();
                // SAFETY: each row occupies two aligned u64 limbs. Inputs,
                // output and scratch are disjoint except for the donated array.
                unsafe {
                    jit.run_native_in_place(
                        shared.as_mut_ptr().cast(),
                        &[&en, &i, d],
                        scratch.as_mut_ptr().cast(),
                        jit.scratch_byte_count(),
                        &mut context,
                    )?;
                    jit.run_native(
                        &[original.as_ptr().cast(), &en, &i, d],
                        separate.as_mut_ptr().cast(),
                    )?;
                }
                assert_eq!(shared, expected);
                assert_eq!(separate, expected);
            }
        }
    }
    Ok(())
}

/// A different index copies a row. Reading the original array after a
/// write to the same index restores the old row. Neither arm is a hold.
#[test]
fn a_hold_requires_the_same_array_version_and_index() -> Result {
    for (base, read_index, expected) in [
        ("a", "j", "[bits[128]:2, bits[128]:2]"),
        ("first", "i", "[bits[128]:1, bits[128]:2]"),
    ] {
        let ir = format!(
            r#"package rows
top fn copy(a: bits[128][2] id=1, i: bits[1] id=2, j: bits[1] id=3, en: bits[1] id=4) -> bits[128][2] {{
  d: bits[128] = literal(value=42, id=5)
  first: bits[128][2] = array_update(a, d, indices=[i], id=6)
  old: bits[128] = array_index(a, indices=[{read_index}], id=7)
  row: bits[128] = sel(en, cases=[old, d], id=8)
  ret next: bits[128][2] = array_update({base}, row, indices=[i], id=9)
}}"#
        );
        let pkg = Parser::new(&ir)
            .parse_and_validate_package()
            .map_err(|e| e.to_string())?;
        let jit = PirFunctionCompiler::compile_package(&pkg)?;
        assert_eq!(jit.in_place_parameter(), None);
        let result = jit.run_ir_values(&[
            IrValue::parse_typed("[bits[128]:1, bits[128]:2]")?,
            IrValue::bool(false),
            IrValue::bool(true),
            IrValue::bool(false),
        ])?;
        assert_eq!(result, IrValue::parse_typed(expected)?);
    }
    Ok(())
}

/// Both the selected row and the old row have independent users. The
/// register write may consume the array only after both outputs are sampled.
#[test]
fn guarded_register_preserves_shared_reads_and_row_selects() -> Result {
    let ir = r#"package rows
top block rows(clk: clock, en: bits[1], i: bits[1], j: bits[1], d: bits[128], q: bits[128], y: bits[128]) {
  reg a(bits[128][2][2])
  en: bits[1] = input_port(name=en, id=1)
  i: bits[1] = input_port(name=i, id=2)
  j: bits[1] = input_port(name=j, id=3)
  d: bits[128] = input_port(name=d, id=4)
  base: bits[128][2][2] = register_read(register=a, id=5)
  old: bits[128] = array_index(base, indices=[i, j], id=6)
  row: bits[128] = sel(en, cases=[old, d], id=7)
  next: bits[128][2][2] = array_update(base, row, indices=[i, j], id=8)
  wr: () = register_write(next, register=a, id=9)
  q: () = output_port(old, name=q, id=10)
  y: () = output_port(row, name=y, id=11)
}"#;
    let pkg = Parser::new(ir)
        .parse_and_validate_package()
        .map_err(|e| e.to_string())?;
    let jit = CompiledBlock::compile(&pkg, "rows")?;
    assert_eq!(jit.in_place_register_bytes(), 64);
    let mut ticks = jit.new_tick_continuation(RegisterInit::AllZeros)?;
    for (enable, data, old, selected) in [(true, 42, 0, 42), (false, 9, 42, 42), (true, 7, 42, 7)] {
        ticks.tick(&[
            IrValue::bool(enable),
            IrValue::bool(true),
            IrValue::bool(false),
            IrValue::make_ubits(128, data)?,
        ])?;
        assert_eq!(ticks.output(0)?, IrValue::make_ubits(128, old)?);
        assert_eq!(ticks.output(1)?, IrValue::make_ubits(128, selected)?);
    }
    Ok(())
}
