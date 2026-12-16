// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::{BlockCompilation, CompiledBlock};
use crate::PirFunctionCompiler;

/// Emit both calls for lane 0, then both for lane 1, etc. Only the chain
/// carries a dependency from one lane to the next.
fn repeated_calls(
    width: usize,
    field_width: usize,
    op: &str,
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
    for i in 0..stages {
        writeln!(
            ir,
            r#"  cmp{i}: bits[1] = slt({x}, b, id={id})
  alt{i}: bits[{field_width}] = {op}({x}, b, id={})
  sum{i}: bits[{field_width}] = add({x}, b, id={})
  pick{i}: bits[{field_width}] = sel(cmp{i}, cases=[alt{i}, sum{i}], id={})"#,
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
        // Mix narrow arithmetic with a borrow across the limb boundary.
        writeln!(
            ir,
            r#"  packed: bits[{width}] = concat({x}, a, b, a, {x}, id={id})
  ret r: bits[{width}] = sub(packed, input, id={})"#,
            id + 1
        )?;
        id += 1;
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
    for i in 0..count {
        for prefix in ["a", "b"] {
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
    // Count original calls handled by kernels across both groups. Two
    // 67-element maps cover 134 calls, including both three-element tails.
    // Checking the count catches accidental fallback to the scalar loop.
    for (width, field_width, op, count, stages, chain, sites) in [
        (13, 13, "sub", 7, 5, false, 0),
        (13, 13, "sub", 67, 5, false, 134),
        (65, 13, "sub", 67, 5, false, 134),
        (8, 8, "smul", 64, 5, false, 128),
        // These groups are independent, but their bit-sliced arithmetic
        // costs more than the scalar operations they would replace.
        (13, 13, "smul", 67, 5, false, 0),
        (61, 61, "sub", 65, 5, false, 0),
        (79, 79, "sub", 67, 5, false, 0),
        (13, 13, "sub", 67, 1, false, 0),
        (13, 13, "sub", 67, 5, true, 0),
    ] {
        let ir = repeated_calls(width, field_width, op, count, stages, chain).unwrap();
        let package = Parser::new(&ir).parse_package().unwrap();
        let block = CompiledBlock::compile(&package, "dut").unwrap();
        if crate::batch::SUPPORTED {
            assert_eq!(
                block.compiler.batched_sites, sites,
                "{width}-bit {op}, stages={stages}, chained={chain}"
            );
        }
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let oracle = BlockEvaluator::prepare(&package, "dut").unwrap();
        let state = oracle.initial_state(RegisterInit::AllZeros).unwrap();
        let pattern = "01".repeat(width / 2);
        let low = &pattern[..width - 1];
        for first in ['0', '1'] {
            let x = IrValue::parse_typed(&format!("bits[{width}]:0b{first}{low}")).unwrap();
            let inputs = [x];
            let expected = oracle.step(&state, &inputs).unwrap();
            instance.tick(&inputs).unwrap();
            assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
        }
    }
}

#[test]
fn form_maps_in_the_selected_function_even_when_it_is_not_top() {
    let ir = repeated_calls(13, 13, "sub", 64, 5, false).unwrap();
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let BlockCompilation { plan, mut package } =
        BlockCompilation::prepare(&package, "dut").unwrap();
    package.set_top_fn("mix").unwrap();
    let entry = plan.function();
    let compiler = PirFunctionCompiler::compile_package_function(&package, &entry.name).unwrap();
    if crate::batch::SUPPORTED {
        assert_eq!(compiler.batched_sites, 128);
    }
    let inputs = [IrValue::make_ubits(13, 0x1103).unwrap()];
    let expected = xlsynth_pir::ir_eval::eval_fn_in_package_value(&package, entry, &inputs);
    assert_eq!(compiler.run_ir_values(&inputs).unwrap(), expected);
}

#[test]
fn already_mapped_function_with_a_partial_final_word() {
    let mut ir = String::from("package array\nfn mix(x: bits[13] id=1) -> bits[13] {\n");
    let mut source = String::from("x");
    for i in 2..=19 {
        let op = if i % 2 == 0 { "add" } else { "xor" };
        let ret = if i == 19 { "ret " } else { "" };
        writeln!(ir, "  {ret}v{i}: bits[13] = {op}({source}, x, id={i})").unwrap();
        source = format!("v{i}");
    }
    ir.push_str(
        r#"}
top fn f(xs: bits[13][67] id=20) -> bits[13][67] {
  ret ys: bits[13][67] = map(xs, to_apply=mix, id=21)
}"#,
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let compiler = PirFunctionCompiler::compile_package(&package).unwrap();
    if crate::batch::SUPPORTED {
        assert_eq!(compiler.batched_sites, 67);
    }
    for seed in 0..8 {
        let elements: Vec<_> = (0..67)
            .map(|i| IrValue::make_ubits(13, (i * 73 + seed * 1311) % 8192).unwrap())
            .collect();
        let inputs = [IrValue::make_array(&elements).unwrap()];
        let expected = xlsynth_pir::ir_eval::eval_fn_in_package_value(
            &package,
            package.get_top_fn().unwrap(),
            &inputs,
        );
        assert_eq!(compiler.run_ir_values(&inputs).unwrap(), expected);
    }
}

#[test]
fn map_reuses_array_storage_instead_of_per_invoke_scratch() {
    if !crate::batch::SUPPORTED {
        return;
    }
    let count = 67;
    let ir = repeated_calls(13, 13, "sub", count, 5, false).unwrap();
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let block = CompiledBlock::compile(&package, "dut").unwrap();
    assert_eq!(block.compiler.batched_sites, 2 * count);
    // Two waves of native u32 inputs and u16 results, one final concat,
    // plus one argument pointer and alignment padding per map.
    let arrays = 2 * count * (size_of::<u32>() + size_of::<u16>());
    let concat = (13 * count).div_ceil(64) * size_of::<u64>();
    let overhead = 2 * (size_of::<usize>() + size_of::<u64>());
    let bytes = block.compiler.scratch_byte_count();
    assert!(bytes <= arrays + concat + overhead, "used {bytes} bytes");
}
