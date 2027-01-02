// SPDX-License-Identifier: Apache-2.0

use rand::{SeedableRng, rngs::StdRng};
use xlsynth_pir::block_eval::{
    BlockCoverCount, BlockEvalError, BlockEvalField, BlockEvaluator, BlockRuntimeFailure,
    RegisterInit,
};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_eval::TraceMessage;
use xlsynth_pir::ir_random::{
    ArrayAssumptionMode, BlockPackageOptions, BlockTopology, DepletableBytes, EntropySource,
    RandomBlockOptions, RandomBlockResetTiming, RandomFnOptions, StopPolicy,
    generate_block_package,
};
use xlsynth_pir::random_inputs::generate_mixed_values_with_rng;
use xlsynth_pir::{BlockBuilder, IrValue};
use xlsynth_pir_compiler::CompilerError;
use xlsynth_pir_compiler::block::{BlockContinuation, CompiledBlock, CompiledBlockError};

/// The JIT may reorder independent events even within a single block.
/// Keep every occurrence, including zero-hit sites.
/// Directed tests separately pin the order of token-dependent traces.
fn sort_events(traces: &mut [TraceMessage], covers: &mut [BlockCoverCount]) {
    traces.sort_unstable_by(|a, b| (&a.message, a.verbosity).cmp(&(&b.message, b.verbosity)));
    covers.sort_unstable_by(|a, b| {
        (&a.site.instance, a.site.node_text_id).cmp(&(&b.site.instance, b.site.node_text_id))
    });
}

fn sorted_failure(failure: &BlockRuntimeFailure) -> BlockRuntimeFailure {
    let mut result = failure.clone();
    sort_events(&mut result.trace_messages, &mut result.cover_counts);
    result
        .assertion_failures
        .sort_unstable_by(|a, b| (&a.label, &a.message).cmp(&(&b.label, &b.message)));
    result
}

/// Compare structured errors, including all observations made on a failed edge.
pub fn check_error(
    expected: &BlockEvalError,
    actual: &CompiledBlockError,
    context: impl std::fmt::Display,
) {
    if let (
        BlockEvalError::Preparation(expected),
        CompiledBlockError::Compiler(CompilerError::UnsupportedNode(actual)),
    ) = (expected, actual)
    {
        // The same hierarchy validation is reported at different API
        // boundaries.
        assert_eq!(expected, actual, "{context}");
        return;
    }
    let CompiledBlockError::Evaluation(actual) = actual else {
        panic!("expected an evaluation failure: {actual:?}\n{context}");
    };
    if let (BlockEvalError::Runtime(a), BlockEvalError::Runtime(b)) = (actual, expected) {
        assert_eq!(sorted_failure(a), sorted_failure(b), "{context}");
    } else {
        assert_eq!(actual, expected, "{context}");
    }
}

/// Check the last published outputs, or their absence before the first
/// successful tick or settle.
fn check_outputs(
    instance: &BlockContinuation<'_>,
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
    let mut instance = compiled.new_continuation(init.clone()).unwrap();
    check_outputs(&instance, compiled.outputs(), None, package);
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
            (Ok(mut expected), Ok(mut typed), Ok(mut events)) => {
                assert_eq!(typed.outputs, expected.outputs, "{context}");
                sort_events(&mut expected.trace_messages, &mut expected.cover_counts);
                sort_events(&mut typed.trace_messages, &mut typed.cover_counts);
                sort_events(&mut events.trace_messages, &mut events.cover_counts);
                assert_eq!(events.trace_messages, expected.trace_messages, "{context}");
                assert_eq!(events.cover_counts, expected.cover_counts, "{context}");
                assert_eq!(typed.trace_messages, expected.trace_messages, "{context}");
                assert_eq!(typed.cover_counts, expected.cover_counts, "{context}");
                check_outputs(
                    &instance,
                    compiled.outputs(),
                    Some(&expected.outputs),
                    format_args!("tick: {context}"),
                );
                compiled_state = typed.next_state;
                oracle_state = expected.next_state;
            }
            (Err(error), Err(typed), Err(prepared)) if expected_error(&error) => {
                check_error(&error, &typed, context);
                check_error(&error, &prepared, context);
                // A failed direct tick is terminal. Its buffers can already
                // contain writes from the failed edge.
                break;
            }
            (oracle, typed, prepared) => panic!(
                "unexpected cycle result: interpreter={oracle:?}, step={typed:?}, tick={prepared:?}\n{context}"
            ),
        }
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

/// Require a specific compilation failure even when the enables cannot
/// conflict.
pub fn check_multiple_writers(package: &Package, top: &str, register: &str) {
    let error = CompiledBlock::compile(package, top).err();
    let Some(CompiledBlockError::Compiler(CompilerError::UnsupportedNode(message))) = error else {
        panic!("expected rejection of multiple writes to {register}, got {error:?}\n{package}");
    };
    assert_eq!(
        message,
        format!("multiple register writes to '{register}' are unsupported by the JIT"),
        "{package}"
    );
}

/// Exercise shared code for a generated child with independent data and
/// enables.
pub fn replicate_block(package: &mut Package) -> Result<(), Box<dyn std::error::Error>> {
    let child = package.get_top_block().expect("generated top block");
    let mut parent = BlockBuilder::new("parent");
    parent.clock_port("clk")?;
    let mut shared_reset = None;
    for name in ["left", "right"] {
        let inst = parent.instantiate(name, child)?;
        for port in child.input_ports() {
            let input = child.port_name(port);
            let value =
                parent.input_port(&format!("{name}_{input}"), child.port_type(port).clone())?;
            // Keep both sets of drives so the seed produces identical vectors.
            // The replicas must share the same synchronous reset domain.
            let drive = if child.reset.as_ref().is_some_and(|r| r.port == port) {
                *shared_reset.get_or_insert(value)
            } else {
                value
            };
            parent.instantiation_input(inst, input, drive)?;
        }
        for port in child.output_ports() {
            let output = child.port_name(port);
            let value = parent.instantiation_output(inst, output)?;
            parent.output_port(&format!("{name}_{output}"), value)?;
        }
    }
    parent.build_into_package(package)?;
    package.set_top_block("parent")?;
    Ok(())
}

/// Decode a synchronous block and a reproducible sequence of register and input
/// values.
pub fn compare_random_block(data: &[u8]) {
    let mut entropy = DepletableBytes::new(data);
    // Mutating the stimulus seed leaves the graph unchanged.
    let seed = entropy.take_u64();
    let topology = entropy.take_u64();
    let pipeline = topology & 1 != 0;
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
    let mut package = generate_block_package(
        &mut entropy,
        BlockPackageOptions::AllowInvokes(&options),
        StopPolicy::WhenEntropyDepleted,
    )
    .expect("valid options should generate a block package")
    .package;
    let child = package.get_top_block().expect("generated top block");
    let accesses = child.register_accesses();
    let multiple = child
        .registers
        .iter()
        .find(|reg| accesses.writes(&reg.name).expect("declared register").len() > 1)
        .map(|reg| reg.name.clone());
    if topology & 2 != 0 {
        replicate_block(&mut package).expect("generated block can be instantiated");
    }
    let block = package.get_top_block().expect("generated top block");
    if let Some(register) = multiple {
        // A multi-writer register is valid PIR but outside the JIT contract.
        // Any other compilation error still fails the sample.
        let path = if topology & 2 != 0 { "left" } else { "" };
        let name = xlsynth_pir::block_inline::qualified(path, &register);
        check_multiple_writers(&package, &block.name, &name);
        return;
    }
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
