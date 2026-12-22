// SPDX-License-Identifier: Apache-2.0

//! Run emitted Lean models on concrete inputs and check the resulting traces
//! and values.

mod common;

use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

use xlsynth_g8r::aig::{AigBitVector, GateFn};
use xlsynth_g8r::aig_sim::gate_sim::PreparedGateSim;
use xlsynth_g8r::gate_builder::{GateBuilder, GateBuilderOptions};
use xlsynth_ir_value::IrBits;
use xlsynth_lean::{
    LeanError, LeanEvaluator, LeanExportOptions, LeanModuleName, export_gate_fn, write_lean_support,
};
use xlsynth_pir::{IrValue, ir_parser::Parser};

static EVALUATOR: OnceLock<LeanEvaluator> = OnceLock::new();

/// Initializes one evaluator for all explicitly enabled Lean integration tests.
fn evaluator() -> &'static LeanEvaluator {
    EVALUATOR.get_or_init(|| {
        let executable = std::env::var_os("XLSYNTH_LEAN")
            .expect("set XLSYNTH_LEAN to the actual Lean executable path");
        LeanEvaluator::new(PathBuf::from(executable)).unwrap()
    })
}

// Verifies: Trace outputs use old state across simultaneous writes and reset.
// Catches: Swapping positional fields whose names clash with Lean declarations.
#[test]
fn block_trace_observes_old_state_and_carries_simultaneous_writes() {
    // Exercise positional trace construction with a generated-name collision
    // and nonalphabetical declaration order in both input and state records.
    let ir = include_str!("fixtures/block_step.ir")
        .replace("rst", "recOn")
        .replace("reg a(", "reg noConfusion(")
        .replace("register=a", "register=noConfusion");
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let block = package.get_top_block().unwrap();
    let word = |n| IrValue::make_ubits(2, n).unwrap();
    let bit = |n| IrValue::make_ubits(1, n).unwrap();
    // Starting at (2, 3), swap, reset a with enable low, then hold a.
    // b samples old a on all three clocks, including the reset clock.
    let inputs = vec![
        vec![bit(1), bit(1)],
        vec![bit(0), bit(0)],
        vec![bit(1), bit(0)],
    ];
    let trace = evaluator()
        .eval_block_trace(&package, block, &[word(2), word(3)], &inputs)
        .unwrap();
    let expected = [(2, [3, 2]), (3, [1, 3]), (1, [1, 1])];
    assert_eq!(trace.len(), expected.len());
    for (cycle, (output, next)) in trace.iter().zip(expected) {
        assert_eq!(cycle.outputs, [word(output)]);
        assert_eq!(cycle.next_state, next.map(word));
    }
}

// Verifies: Combinational outputs and a direct read all observe pre-clock
// state. Catches: Using the helper's new value too early or ignoring enable or
// reset.
#[test]
fn block_trace_distinguishes_helper_writes_from_current_outputs() {
    let package = Parser::new(
        r#"package transitions
fn bump(x: bits[8] id=1) -> bits[8] {
  one: bits[8] = literal(value=1, id=2)
  ret next: bits[8] = add(x, one, id=3)
}

fn helper(x: bits[8] id=4) -> bits[8] {
  ret result: bits[8] = invoke(x, to_apply=bump, id=5)
}

top block sample(clk: clock, rst: bits[1], x: bits[8], plus: bits[8], minus: bits[8], direct: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg gated(bits[8], reset_value=0)
  reg always_load(bits[8], reset_value=0)
  rst: bits[1] = input_port(name=rst, id=6)
  x: bits[8] = input_port(name=x, id=7)
  q: bits[8] = register_read(register=gated, id=8)
  previous: bits[8] = register_read(register=always_load, id=9)
  value: bits[8] = invoke(x, to_apply=helper, id=10)
  odd: bits[1] = bit_slice(x, start=0, width=1, id=11)
  square: bits[8] = umul(x, x, id=12)
  sum: bits[8] = add(q, square, id=13)
  difference: bits[8] = sub(q, square, id=14)
  write_gated: () = register_write(value, register=gated, load_enable=odd, reset=rst, id=15)
  write_always: () = register_write(value, register=always_load, reset=rst, id=16)
  plus: () = output_port(sum, name=plus, id=17)
  minus: () = output_port(difference, name=minus, id=18)
  direct: () = output_port(previous, name=direct, id=19)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let block = package.get_top_block().unwrap();
    let byte = |n| IrValue::make_ubits(8, n).unwrap();
    // Even inputs hold q while both arithmetic outputs change. The last
    // odd input would enable both writes, but synchronous reset wins.
    let cases = [
        (false, 2, [46, 38, 17], [42, 3]),
        (false, 4, [58, 26, 3], [42, 5]),
        (false, 3, [51, 33, 5], [4, 4]),
        (true, 5, [29, 235, 4], [0, 0]),
        (false, 2, [4, 252, 0], [0, 3]),
    ];
    let inputs = cases.map(|(reset, x, _, _)| vec![IrValue::bool(reset), byte(x)]);
    let trace = evaluator()
        .eval_block_trace(&package, block, &[byte(42), byte(17)], &inputs)
        .unwrap();
    assert_eq!(trace.len(), cases.len());
    for (cycle, (_, _, outputs, next)) in trace.iter().zip(cases) {
        assert_eq!(cycle.outputs, outputs.map(byte));
        assert_eq!(cycle.next_state, next.map(byte));
    }
}

// Verifies: Array registers carry wide and zero-width tuple fields over clocks.
// Catches: Reordered elements, lost high bits, or reads of a same-clock write.
#[test]
fn block_trace_carries_arrays_of_tuples_across_clocks() {
    let package = Parser::new(
        r#"package pipeline
top block pipeline(clk: clock, data: (bits[3], bits[0], bits[65])[2], index: bits[1], empty: bits[0],
                   selected: bits[65], old_data: (bits[3], bits[0], bits[65])[2], empty_out: bits[0]) {
  reg saved((bits[3], bits[0], bits[65])[2])
  data: (bits[3], bits[0], bits[65])[2] = input_port(name=data, id=1)
  index: bits[1] = input_port(name=index, id=2)
  empty: bits[0] = input_port(name=empty, id=3)
  old: (bits[3], bits[0], bits[65])[2] = register_read(register=saved, id=4)
  item: (bits[3], bits[0], bits[65]) = array_index(old, indices=[index], id=5)
  payload: bits[65] = tuple_index(item, index=2, id=6)
  write: () = register_write(data, register=saved, id=7)
  empty_out: () = output_port(empty, name=empty_out, id=8)
  old_data: () = output_port(old, name=old_data, id=9)
  selected: () = output_port(payload, name=selected, id=10)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let high = IrValue::parse_typed("bits[65]:0x10000000000000003").unwrap();
    let empty = IrValue::parse_typed("bits[0]:0").unwrap();
    let a = IrValue::make_tuple(&[
        IrValue::make_ubits(3, 5).unwrap(),
        empty.clone(),
        high.clone(),
    ]);
    let b = IrValue::parse_typed("(bits[3]:2, bits[0]:0, bits[65]:7)").unwrap();
    let initial = IrValue::make_array(&[a.clone(), b.clone()]).unwrap();
    let first = IrValue::make_array(&[b.clone(), a]).unwrap();
    let second = IrValue::make_array(&[b.clone(), b]).unwrap();
    let trace = evaluator()
        .eval_block_trace(
            &package,
            package.get_top_block().unwrap(),
            std::slice::from_ref(&initial),
            &[
                vec![first.clone(), IrValue::bool(false), empty.clone()],
                vec![second.clone(), IrValue::bool(true), empty.clone()],
            ],
        )
        .unwrap();
    assert_eq!(trace.len(), 2);
    assert_eq!(trace[0].outputs, [high.clone(), initial, empty.clone()]);
    assert_eq!(trace[0].next_state, std::slice::from_ref(&first));
    assert_eq!(trace[1].outputs, [high, first, empty]);
    assert_eq!(trace[1].next_state, [second]);
}

// Negative test: A tuple at an array port must report the cycle and type.
#[test]
fn block_trace_rejects_equal_width_input_with_the_wrong_shape() {
    let package = Parser::new(
        r#"package input_shape
top block input_shape(data: bits[1][2], out: bits[1][2]) {
  data: bits[1][2] = input_port(name=data, id=1)
  out: () = output_port(data, name=out, id=2)
}"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let tuple = IrValue::make_tuple(&[IrValue::bool(false), IrValue::bool(true)]);
    let error = evaluator()
        .eval_block_trace(
            &package,
            package.get_top_block().unwrap(),
            &[],
            &[vec![tuple]],
        )
        .unwrap_err();
    assert_eq!(error.to_string(), "block inputs at cycle 0");
    assert_eq!(
        error.root_cause().to_string(),
        "expected bits[1][2] for «data», got (bits[1], bits[1])"
    );
}

// Verifies: Bit 64 survives in the output and the updated register.
// Catches: Truncation to 64 bits on the round trip through Lean.
#[test]
fn block_trace_preserves_bits_above_the_machine_word() {
    let ir = include_str!("fixtures/block_step.ir").replace("bits[2]", "bits[65]");
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let high = IrValue::parse_typed("bits[65]:0x10000000000000000").unwrap();
    let low = IrValue::parse_typed("bits[65]:1").unwrap();
    let enabled = IrValue::make_ubits(1, 1).unwrap();
    let trace = evaluator()
        .eval_block_trace(
            &package,
            package.get_top_block().unwrap(),
            &[high.clone(), low.clone()],
            &[vec![enabled.clone(), enabled]],
        )
        .unwrap();
    assert_eq!(trace[0].outputs, std::slice::from_ref(&high));
    assert_eq!(trace[0].next_state, [low, high]);
}

#[test]
fn evaluates_wide_and_non_topological_graph_like_g8r() {
    let graph = common::interface_graph();
    let widths = graph
        .inputs
        .iter()
        .map(|input| input.get_bit_count())
        .collect::<Vec<_>>();
    let mut cases = vec![
        widths
            .iter()
            .map(|width| IrBits::zero(*width))
            .collect::<Vec<_>>(),
        widths
            .iter()
            .map(|width| IrBits::all_ones(*width))
            .collect::<Vec<_>>(),
    ];
    for (active_port, width) in widths.iter().copied().enumerate() {
        for active_bit in 0..width {
            cases.push(
                widths
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(port, width)| {
                        IrBits::from_lsb_fn(width, |bit| port == active_port && bit == active_bit)
                    })
                    .collect(),
            );
        }
    }
    let mut simulator = PreparedGateSim::new(&graph);
    let expected = cases
        .iter()
        .map(|inputs| simulator.eval_outputs(inputs))
        .collect::<Vec<_>>();
    let options = LeanExportOptions {
        module_name: LeanModuleName::new("Generated.def").unwrap(),
    };
    let bundle = export_gate_fn(&graph, &options).unwrap();
    let actual = evaluator().eval_circuit_batch(&bundle, &cases).unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn evaluates_empty_interfaces_and_batches() {
    let graph = GateFn {
        name: "empty".to_string(),
        inputs: vec![],
        outputs: vec![],
        gates: vec![],
    };
    assert_eq!(
        evaluator().eval_gate_fn(&graph, &[]).unwrap(),
        Vec::<IrBits>::new()
    );
    assert_eq!(
        evaluator().eval_gate_fn_batch(&graph, &[]).unwrap(),
        Vec::<Vec<IrBits>>::new()
    );
    assert_eq!(
        evaluator()
            .eval_gate_fn_batch(&graph, &[vec![], vec![]])
            .unwrap(),
        vec![Vec::<IrBits>::new(), Vec::<IrBits>::new()]
    );

    let mut builder = GateBuilder::new("zero_width".to_string(), GateBuilderOptions::no_opt());
    builder.add_input("input".to_string(), 0);
    builder.add_output("output".to_string(), AigBitVector::from_lsb_is_index_0(&[]));
    assert_eq!(
        evaluator()
            .eval_gate_fn(&builder.build(), &[IrBits::zero(0)])
            .unwrap(),
        vec![IrBits::zero(0)]
    );
}

#[test]
fn rejects_input_shape_mismatches() {
    let graph = common::and3();
    assert!(matches!(
        evaluator().eval_gate_fn(&graph, &[]),
        Err(LeanError::InputCount {
            expected: 3,
            actual: 0,
            ..
        })
    ));
    assert!(matches!(
        evaluator().eval_gate_fn(&graph, &[IrBits::zero(1), IrBits::zero(2), IrBits::zero(1)]),
        Err(LeanError::InputWidth {
            input_index: 1,
            expected: 1,
            actual: 2,
            ..
        })
    ));
}

#[test]
fn exported_module_and_lean_regressions_compile() {
    let options = LeanExportOptions {
        module_name: LeanModuleName::new("Generated.And3").unwrap(),
    };
    let bundle = export_gate_fn(&common::and3(), &options).unwrap();
    let directory = tempfile::tempdir().unwrap();
    write_lean_support(directory.path()).unwrap();
    let written = bundle.write_to(directory.path()).unwrap();
    let regression_source = directory.path().join("Tests.lean");
    std::fs::write(&regression_source, include_str!("../lean/Tests.lean")).unwrap();
    for source in [
        directory.path().join("XlsynthLean/Aig.lean"),
        directory.path().join("XlsynthLean/Aag.lean"),
        directory.path().join("XlsynthLean/IR.lean"),
        directory.path().join("XlsynthLean.lean"),
        written.source,
        regression_source,
    ] {
        let output = Command::new(evaluator().lean_executable())
            .arg("-o")
            .arg(source.with_extension("olean"))
            .arg(&source)
            .current_dir(directory.path())
            .env("LEAN_PATH", directory.path())
            .env_remove("LEAN_SYSROOT")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "Lean failed for {}:\n{}\n{}",
            source.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
