// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::CompiledBlock;

/// Vary each lane and make the second wave consume the first. In a chain
/// every invoke immediately needs the preceding invoke's result instead.
fn repeated_calls(
    width: usize,
    field_width: usize,
    count: usize,
    stages: usize,
    chain: bool,
) -> Result<String, std::fmt::Error> {
    let mut ir = format!(
        r#"package parallel
fn mix(input: bits[{width}] id=1, b: bits[{field_width}] id=2) -> bits[{width}] {{
  a: bits[{field_width}] = bit_slice(input, start=0, width={field_width}, id=3)
"#
    );
    let mut x = "a".to_owned();
    let mut id = 4;
    let op = if field_width <= 32 { "smul" } else { "sub" };
    for i in 0..stages {
        writeln!(
            ir,
            r#"  cmp{i}: bits[1] = slt({x}, b, id={id})
  prod{i}: bits[{field_width}] = {op}({x}, b, id={})
  sum{i}: bits[{field_width}] = add({x}, b, id={})
  pick{i}: bits[{field_width}] = sel(cmp{i}, cases=[prod{i}, sum{i}], id={})"#,
            id + 1,
            id + 2,
            id + 3
        )?;
        x = format!("pick{i}");
        id += 4;
    }
    let bits = width * count;
    if width == field_width {
        writeln!(ir, "  ret r: bits[{field_width}] = xor({x}, a, id={id})")?;
    } else {
        // Five 13-bit fields cross both 32- and 64-bit boundaries.
        writeln!(
            ir,
            "  ret r: bits[{width}] = concat({x}, a, b, a, {x}, id={id})"
        )?;
    }
    writeln!(
        ir,
        r#"}}
top block dut(clk: clock, x: bits[{width}], q: bits[{bits}]) {{
  x: bits[{width}] = input_port(name=x, id={})"#,
        id + 1
    )?;
    id += 2;
    let mut last = "x".to_owned();
    for prefix in ["a", "b"] {
        for i in 0..count {
            let src = if chain {
                last
            } else if prefix == "a" {
                "x".to_owned()
            } else {
                format!("a{i}")
            };
            last = format!("{prefix}{i}");
            writeln!(
                ir,
                r#"  k{last}: bits[{field_width}] = literal(value={}, id={id})
  {last}: bits[{width}] = invoke({src}, k{last}, to_apply=mix, id={})"#,
                i + 3,
                id + 1
            )?;
            id += 2;
        }
    }
    let results = (0..count)
        .map(|i| format!("b{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    writeln!(
        ir,
        r#"  all_results: bits[{bits}] = concat({results}, id={id})
  q: () = output_port(all_results, name=q, id={})
}}"#,
        id + 1
    )?;
    Ok(ir)
}

#[test]
fn wave_boundaries_partial_vectors_and_scalar_fallback() {
    for (width, field_width, count, stages, chain, sites) in [
        (13, 13, 7, 5, false, 14),
        (65, 13, 7, 5, false, 14),
        (61, 61, 5, 5, false, 10),
        (79, 79, 67, 5, false, 134),
        (13, 13, 7, 1, false, 0),
        (13, 13, 7, 5, true, 0),
    ] {
        let ir = repeated_calls(width, field_width, count, stages, chain).unwrap();
        let package = Parser::new(&ir).parse_package().unwrap();
        let block = CompiledBlock::compile(&package, "dut").unwrap();
        if crate::batch::SUPPORTED {
            assert_eq!(
                block.compiler.batched_sites, sites,
                "{width}-bit, stages={stages}, chained={chain}"
            );
        }
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let oracle = BlockEvaluator::prepare(&package, "dut").unwrap();
        let state = oracle.initial_state(RegisterInit::AllZeros).unwrap();
        for first in ['0', '1'] {
            let x = IrValue::parse_typed(&format!(
                "bits[{width}]:0b{first}{}",
                "01".repeat(width / 2)
            ))
            .unwrap();
            let inputs = [x];
            let expected = oracle.step(&state, &inputs).unwrap();
            instance.tick(&inputs).unwrap();
            assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
        }
    }
}

#[test]
fn batched_invokes_only_reserve_their_rows() {
    if !crate::batch::SUPPORTED {
        return;
    }
    let ir = repeated_calls(13, 13, 7, 5, false).unwrap();
    let package = Parser::new(&ir).parse_package().unwrap();
    let block = CompiledBlock::compile(&package, "dut").unwrap();
    // Two waves of seven calls, each with two inputs and one output.
    // The final 91-bit concat needs two more words.
    let words = 2 * 7 * 3 + 2;
    assert_eq!(
        block.compiler.scratch_byte_count(),
        words * size_of::<u64>()
    );
}
