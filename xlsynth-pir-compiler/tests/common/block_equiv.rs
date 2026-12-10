// SPDX-License-Identifier: Apache-2.0

//! Differential oracle shared by block regressions and the coverage-guided
//! fuzzer.

use rand::{RngCore, SeedableRng, rngs::StdRng, seq::IteratorRandom};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_random::{
    ArrayAssumptionMode, BlockPackageOptions, DepletableBytes, OperationSet, RandomBlockOptions,
    RandomBlockResetTiming, RandomFnOptions, RandomOperation, StopPolicy, generate_block_package,
};
use xlsynth_pir::random_inputs::generate_mixed_values_with_rng;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError};

/// Generates a synchronous block and runs eight clocks from arbitrary state.
pub fn check_random_block(data: &[u8]) {
    // Keep stimulus entropy separate from the wiring and graph bytes. Short
    // inputs still have enough entropy to generate logic after the header.
    let (prefix, body) = data.split_at(data.len().min(8));
    let mut seed = [0; 8];
    seed[..prefix.len()].copy_from_slice(prefix);
    let mut rng = StdRng::seed_from_u64(u64::from_le_bytes(seed));
    let mut padded = [0; 2048];
    let graph = if body.len() < padded.len() {
        rng.fill_bytes(&mut padded);
        padded[..body.len()].copy_from_slice(body);
        &padded[..]
    } else {
        body
    };
    let mut ops = OperationSet::all_supported();
    let compact = seed[0] & 1 != 0;
    if compact {
        // Smaller type and operation pools increase the chance of matching
        // a register or reusing a helper. No particular wiring is required.
        let required = [RandomOperation::Literal, RandomOperation::Invoke];
        let extra = ops
            .iter()
            .filter(|op| !required.contains(op))
            .choose_multiple(&mut rng, 6);
        ops = OperationSet::new(required.into_iter().chain(extra));
    }
    let options = RandomBlockOptions {
        min_input_ports: 1,
        max_input_ports: 3,
        min_output_ports: 1,
        reset_timing: RandomBlockResetTiming::Synchronous,
        allow_zero_width_ports_and_registers: true,
        function_options: RandomFnOptions {
            max_nodes: 32,
            max_functions: 3,
            max_invokes_per_function: 8,
            max_bit_width: if compact { 8 } else { 129 },
            max_aggregate_leaves: 12,
            allow_zero_width_bits: true,
            allow_arbitrary_width_multiply: true,
            allow_empty_case_sel: true,
            allow_gate: true,
            allow_events: !compact,
            allow_extension_ops: true,
            array_assumption_mode: ArrayAssumptionMode::Unrestricted,
            enabled_operations: ops,
            ..Default::default()
        },
        ..Default::default()
    };
    let package = generate_block_package(
        &mut DepletableBytes::new(graph),
        BlockPackageOptions::AllowInvokes(&options),
        StopPolicy::WhenEntropyDepleted,
    )
    .expect("bounded block generation")
    .package;
    let block = package.get_top_block().unwrap();
    let initial = generate_mixed_values_with_rng(&mut rng, block.registers.iter().map(|r| &r.ty));
    let clocks: Vec<_> = (0..8)
        .map(|clock| {
            let mut inputs = generate_mixed_values_with_rng(
                &mut rng,
                block.input_ports().map(|port| block.port_type(port)),
            );
            if let Some(reset) = &block.reset {
                let index = block.input_ports().position(|p| p == reset.port).unwrap();
                inputs[index] = IrValue::bool(matches!(clock, 0 | 4) != reset.active_low);
            }
            inputs
        })
        .collect();
    compare(
        &package,
        &block.name,
        RegisterInit::Supplied(initial),
        &clocks,
    );
}

/// Compare structured errors, including all observations made on a failed edge.
pub fn check_error(expected: &BlockEvalError, actual: &CompiledBlockError) {
    let CompiledBlockError::Evaluation(actual) = actual else {
        panic!("expected an evaluation failure: {actual:?}");
    };
    assert_eq!(
        std::mem::discriminant(expected),
        std::mem::discriminant(actual)
    );
    assert_eq!(expected.to_string(), actual.to_string());
    if let (BlockEvalError::Runtime(expected), BlockEvalError::Runtime(actual)) = (expected, actual)
    {
        assert_eq!(actual.assertion_failures, expected.assertion_failures);
        assert_eq!(actual.assumption_failures, expected.assumption_failures);
        assert_eq!(actual.trace_messages, expected.trace_messages);
        assert_eq!(actual.cover_counts, expected.cover_counts);
    }
}

/// Advance independent states along the same stimulus, retrying failures at the
/// same edge.
pub fn compare(package: &Package, top: &str, init: RegisterInit, clocks: &[Vec<IrValue>]) {
    let interpreter =
        BlockEvaluator::prepare(package, top).unwrap_or_else(|e| panic!("{e}\n{package}"));
    let compiled =
        CompiledBlock::compile(package, top).unwrap_or_else(|e| panic!("{e}\n{package}"));
    assert_eq!(compiled.inputs(), interpreter.inputs());
    assert_eq!(compiled.outputs(), interpreter.outputs());
    assert_eq!(compiled.registers(), interpreter.registers());
    let mut oracle_state = interpreter.initial_state(init.clone()).unwrap();
    let mut compiled_state = compiled.initial_state(init.clone()).unwrap();
    let mut instance = compiled.prepare_instance(init).unwrap();
    let mut last_outputs = Vec::new();
    assert_eq!(compiled_state.values(), oracle_state.values());
    assert_eq!(instance.snapshot().unwrap().values(), oracle_state.values());
    for (clock, inputs) in clocks.iter().enumerate() {
        let typed = compiled.step(&compiled_state, inputs);
        let prepared = instance.tick(inputs);
        match interpreter.step(&oracle_state, inputs) {
            Ok(expected) => {
                let typed = typed.unwrap_or_else(|e| panic!("step {clock}: {e}\n{package}"));
                let events = prepared.unwrap_or_else(|e| panic!("tick {clock}: {e}\n{package}"));
                assert_eq!(typed.outputs, expected.outputs, "clock {clock}\n{package}");
                assert_eq!(typed.trace_messages, expected.trace_messages);
                assert_eq!(typed.cover_counts, expected.cover_counts);
                assert_eq!(events.trace_messages, expected.trace_messages);
                assert_eq!(events.cover_counts, expected.cover_counts);
                last_outputs = expected.outputs;
                compiled_state = typed.next_state;
                oracle_state = expected.next_state;
            }
            Err(error) => {
                check_error(&error, &typed.unwrap_err());
                check_error(&error, &prepared.unwrap_err());
            }
        }
        // A failed tick keeps every output from the last successful edge.
        for (index, output) in last_outputs.iter().enumerate() {
            assert_eq!(
                &instance.output(index).unwrap(),
                output,
                "clock {clock}, output {index}\n{package}"
            );
        }
        assert_eq!(
            compiled_state.values(),
            oracle_state.values(),
            "clock {clock}\n{package}"
        );
        assert_eq!(
            instance.snapshot().unwrap().values(),
            oracle_state.values(),
            "clock {clock}\n{package}"
        );
    }
}
