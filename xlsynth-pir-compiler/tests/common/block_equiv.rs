// SPDX-License-Identifier: Apache-2.0

use rand::{SeedableRng, rngs::StdRng};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvalError, BlockEvalField, BlockEvaluator, RegisterInit};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_random::{
    ArrayAssumptionMode, BlockPackageOptions, BlockTopology, DepletableBytes, EntropySource,
    RandomBlockOptions, RandomBlockResetTiming, RandomFnOptions, StopPolicy,
    generate_block_package,
};
use xlsynth_pir::random_inputs::generate_mixed_values_with_rng;
use xlsynth_pir_compiler::block::{CompiledBlock, CompiledBlockError, PreparedBlockInstance};

/// Compare structured errors, including all observations made on a failed edge.
pub fn check_error(
    expected: &BlockEvalError,
    actual: &CompiledBlockError,
    context: impl std::fmt::Display,
) {
    let CompiledBlockError::Evaluation(actual) = actual else {
        panic!("expected an evaluation failure: {actual:?}\n{context}");
    };
    assert_eq!(actual, expected, "{context}");
}

/// Check the last published outputs, or their absence before the first
/// successful tick or settle.
fn check_outputs(
    instance: &PreparedBlockInstance<'_>,
    ports: &[BlockEvalField],
    expected: Option<&[IrValue]>,
    context: impl std::fmt::Display,
) {
    if let Some(values) = expected {
        assert_eq!(values.len(), ports.len(), "{context}");
    }
    for (index, port) in ports.iter().enumerate() {
        let actual = instance.output(index);
        assert_eq!(
            actual.as_ref().ok(),
            expected.map(|values| &values[index]),
            "output {} returned {actual:?}: {context}",
            port.name
        );
    }
}

/// Advance three independent states, checking pre-edge outputs and committed
/// registers.
pub fn compare_block(
    package: &Package,
    top: &str,
    init: RegisterInit,
    clocks: &[Vec<IrValue>],
    expected_error: impl Fn(&BlockEvalError) -> bool,
) -> CompiledBlock {
    let interpreter = BlockEvaluator::prepare(package, top)
        .unwrap_or_else(|e| panic!("interpreter preparation failed: {e}\n{package}"));
    let compiled = CompiledBlock::compile(package, top)
        .unwrap_or_else(|e| panic!("compilation failed: {e}\n{package}"));
    assert_eq!(compiled.inputs(), interpreter.inputs(), "{package}");
    assert_eq!(compiled.outputs(), interpreter.outputs(), "{package}");
    assert_eq!(compiled.registers(), interpreter.registers(), "{package}");
    let mut oracle_state = interpreter.initial_state(init.clone()).unwrap();
    let mut compiled_state = compiled.initial_state(init.clone()).unwrap();
    let mut instance = compiled.prepare_instance(init.clone()).unwrap();
    let mut last_outputs = None;
    assert_eq!(compiled_state.values(), oracle_state.values(), "{package}");
    assert_eq!(
        instance.snapshot().unwrap().values(),
        oracle_state.values(),
        "{package}"
    );
    for (cycle, inputs) in clocks.iter().enumerate() {
        let context = format_args!("cycle {cycle}, init={init:?}, inputs={inputs:?}\n{package}");
        let oracle = interpreter.step(&oracle_state, inputs);
        // BX can sample between edges. Mix in settles while also exercising
        // consecutive ticks with no intervening evaluation.
        if cycle % 4 == 0
            && let Ok(expected) = &oracle
        {
            instance
                .settle(inputs)
                .unwrap_or_else(|e| panic!("settle failed: {e}\n{context}"));
            check_outputs(
                &instance,
                compiled.outputs(),
                Some(&expected.outputs),
                format_args!("settle: {context}"),
            );
            assert_eq!(
                instance.snapshot().unwrap().values(),
                oracle_state.values(),
                "settle: {context}"
            );
        }
        let typed = compiled.step(&compiled_state, inputs);
        let prepared = instance.tick(inputs);
        match (oracle, typed, prepared) {
            (Ok(expected), Ok(typed), Ok(events)) => {
                assert_eq!(typed.outputs, expected.outputs, "{context}");
                assert_eq!(typed.trace_messages, expected.trace_messages, "{context}");
                assert_eq!(typed.cover_counts, expected.cover_counts, "{context}");
                assert_eq!(events.trace_messages, expected.trace_messages, "{context}");
                assert_eq!(events.cover_counts, expected.cover_counts, "{context}");
                last_outputs = Some(expected.outputs);
                compiled_state = typed.next_state;
                oracle_state = expected.next_state;
            }
            (Err(error), Err(typed), Err(prepared)) if expected_error(&error) => {
                check_error(&error, &typed, context);
                check_error(&error, &prepared, context);
            }
            (oracle, typed, prepared) => panic!(
                "unexpected cycle result: interpreter={oracle:?}, step={typed:?}, tick={prepared:?}\n{context}"
            ),
        }
        // Failed ticks publish no new outputs or register values.
        check_outputs(
            &instance,
            compiled.outputs(),
            last_outputs.as_deref(),
            format_args!("tick: {context}"),
        );
        assert_eq!(
            compiled_state.values(),
            oracle_state.values(),
            "step: {context}"
        );
        assert_eq!(
            instance.snapshot().unwrap().values(),
            oracle_state.values(),
            "tick: {context}"
        );
    }
    compiled
}

/// Decode a synchronous block and a reproducible sequence of register and input
/// values.
pub fn compare_random_block(data: &[u8]) {
    let mut entropy = DepletableBytes::new(data);
    // Mutating the stimulus seed leaves the graph unchanged.
    let seed = entropy.take_u64();
    let pipeline = entropy.take_u64() & 1 != 0;
    let options = RandomBlockOptions {
        topology: if pipeline {
            BlockTopology::FeedForwardPipeline
        } else {
            BlockTopology::GeneralSequential
        },
        min_input_ports: usize::from(pipeline),
        min_output_ports: 1,
        allow_zero_width_ports_and_registers: true,
        reset_timing: RandomBlockResetTiming::Synchronous,
        function_options: RandomFnOptions {
            max_bit_width: 129,
            allow_arbitrary_width_multiply: true,
            allow_zero_width_bits: true,
            allow_gate: true,
            allow_events: true,
            array_assumption_mode: ArrayAssumptionMode::Unrestricted,
            ..RandomFnOptions::default()
        },
        ..RandomBlockOptions::default()
    };
    let package = generate_block_package(
        &mut entropy,
        BlockPackageOptions::AllowInvokes(&options),
        StopPolicy::WhenEntropyDepleted,
    )
    .expect("valid options should generate a block package")
    .package;
    let block = package.get_top_block().expect("generated top block");
    let mut rng = StdRng::seed_from_u64(seed);
    let clocks: Vec<_> = (0..32)
        .map(|_| {
            generate_mixed_values_with_rng(
                &mut rng,
                block.input_ports().map(|p| block.port_type(p)),
            )
        })
        .collect();
    compare_block(
        &package,
        &block.name,
        RegisterInit::Random { seed },
        &clocks,
        |error| {
            // Only an explicit assertion can fail for a generated block.
            matches!(error, BlockEvalError::Runtime(failure)
                if !failure.assertion_failures.is_empty() && failure.assumption_failures.is_empty())
        },
    );
}
