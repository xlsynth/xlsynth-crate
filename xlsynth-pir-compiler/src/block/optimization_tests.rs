// SPDX-License-Identifier: Apache-2.0

use std::fmt::Write;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::ir_parser::Parser;

use super::CompiledBlock;

/// Vary each lane and make the second wave consume the first. In a chain
/// every invoke immediately needs the preceding invoke's result instead.
fn repeated_calls(w: usize, count: usize, stages: usize, chain: bool) -> String {
    let mut ir =
        format!("package parallel\nfn mix(a: bits[{w}] id=1, b: bits[{w}] id=2) -> bits[{w}] {{\n");
    let mut x = "a".to_owned();
    let mut id = 3;
    for i in 0..stages {
        let op = if w <= 32 { "smul" } else { "sub" };
        writeln!(ir, "  cmp{i}: bits[1] = slt({x}, b, id={id})").unwrap();
        writeln!(ir, "  prod{i}: bits[{w}] = {op}({x}, b, id={})", id + 1).unwrap();
        writeln!(ir, "  sum{i}: bits[{w}] = add({x}, b, id={})", id + 2).unwrap();
        writeln!(
            ir,
            "  pick{i}: bits[{w}] = sel(cmp{i}, cases=[prod{i}, sum{i}], id={})",
            id + 3
        )
        .unwrap();
        x = format!("pick{i}");
        id += 4;
    }
    let bits = w * count;
    writeln!(ir, "  ret r: bits[{w}] = xor({x}, a, id={id})\n}}").unwrap();
    writeln!(
        ir,
        "top block dut(clk: clock, x: bits[{w}], q: bits[{bits}]) {{"
    )
    .unwrap();
    writeln!(ir, "  x: bits[{w}] = input_port(name=x, id={})", id + 1).unwrap();
    id += 2;
    let mut last = "x".to_owned();
    let mut results = Vec::new();
    for prefix in ["a", "b"] {
        for i in 0..count {
            let src = if chain {
                last.clone()
            } else if prefix == "a" {
                "x".to_owned()
            } else {
                format!("a{i}")
            };
            last = format!("{prefix}{i}");
            writeln!(
                ir,
                "  k{last}: bits[{w}] = literal(value={}, id={id})",
                i + 3
            )
            .unwrap();
            writeln!(
                ir,
                "  {last}: bits[{w}] = invoke({src}, k{last}, to_apply=mix, id={})",
                id + 1
            )
            .unwrap();
            id += 2;
            if prefix == "b" {
                results.push(last.clone());
            }
        }
    }
    writeln!(
        ir,
        "  all_results: bits[{bits}] = concat({}, id={id})",
        results.join(", ")
    )
    .unwrap();
    writeln!(
        ir,
        "  q: () = output_port(all_results, name=q, id={})\n}}",
        id + 1
    )
    .unwrap();
    ir
}

#[test]
fn wave_boundaries_partial_vectors_and_scalar_fallback() {
    for (w, count, stages, chain, sites) in [
        (13, 7, 5, false, 14),
        (61, 5, 5, false, 10),
        (79, 67, 5, false, 134),
        (13, 7, 1, false, 0),
        (13, 7, 5, true, 0),
    ] {
        let ir = repeated_calls(w, count, stages, chain);
        let package = Parser::new(&ir).parse_package().unwrap();
        let block = CompiledBlock::compile(&package, "dut").unwrap();
        if cfg!(all(
            target_pointer_width = "64",
            target_endian = "little",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )) {
            assert_eq!(
                block.compiler._batches.site_count(),
                sites,
                "{w}-bit, stages={stages}, chained={chain}"
            );
        }
        let mut instance = block.prepare_instance(RegisterInit::AllZeros).unwrap();
        let oracle = BlockEvaluator::prepare(&package, "dut").unwrap();
        let state = oracle.initial_state(RegisterInit::AllZeros).unwrap();
        for first in ['0', '1'] {
            let x = IrValue::parse_typed(&format!("bits[{w}]:0b{first}{}", "01".repeat(w / 2)))
                .unwrap();
            let inputs = [x];
            let expected = oracle.step(&state, &inputs).unwrap();
            instance.tick(&inputs).unwrap();
            assert_eq!(instance.output(0).unwrap(), expected.outputs[0]);
        }
    }
}
