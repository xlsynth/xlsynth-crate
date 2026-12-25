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
use xlsynth_pir_compiler::block::{BlockEventContinuation, CompiledBlock, CompiledBlockError};

/// Independent instances can emit in different orders in a flat schedule and
/// in shared block calls. Keep every occurrence, including zero-hit sites.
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
    hierarchical: bool,
    context: impl std::fmt::Display,
) {
    let CompiledBlockError::Evaluation(actual) = actual else {
        panic!("expected an evaluation failure: {actual:?}\n{context}");
    };
    if hierarchical
        && let (BlockEvalError::Runtime(a), BlockEvalError::Runtime(b)) = (actual, expected)
    {
        assert_eq!(sorted_failure(a), sorted_failure(b), "{context}");
    } else {
        assert_eq!(actual, expected, "{context}");
    }
}

/// Check the last published outputs, or their absence before the first
/// successful tick or settle.
fn check_outputs(
    instance: &BlockEventContinuation<'_>,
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

/// Check the combined schedule, atomic convenience tick and explicit
/// settle/commit against the interpreter on the same sequence of edges.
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
    let hierarchical = !package.get_block(top).unwrap().instantiations.is_empty();
    let mut oracle_state = interpreter.initial_state(init.clone()).unwrap();
    let mut compiled_state = compiled.initial_state(init.clone()).unwrap();
    let mut instance = compiled.new_continuation(init.clone()).unwrap();
    let mut split = compiled.new_event_continuation(init.clone()).unwrap();
    let mut tick = compiled.new_tick_continuation(init.clone()).unwrap();
    let mut last_outputs = None;
    let mut last_drive: Option<&[IrValue]> = None;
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
        // A speculative drive must not commit registers or report events.
        // The final settle can differ even when all output ports agree.
        if cycle % 2 == 0
            && let Some(previous) = last_drive
        {
            split.settle(previous).unwrap();
        }
        let edge = split.settle(inputs).and_then(|()| {
            assert_eq!(
                split.snapshot().unwrap().values(),
                oracle_state.values(),
                "{context}"
            );
            split.commit()
        });
        let combined = tick.tick(inputs);
        let typed = compiled.step(&compiled_state, inputs);
        let prepared = instance.tick(inputs);
        match (oracle, typed, prepared) {
            (Ok(mut expected), Ok(mut typed), Ok(events)) => {
                assert_eq!(typed.outputs, expected.outputs, "{context}");
                check_outputs(&split, compiled.outputs(), Some(&expected.outputs), context);
                for (i, output) in expected.outputs.iter().enumerate() {
                    assert_eq!(&tick.output(i).unwrap(), output, "{context}");
                }
                if hierarchical {
                    sort_events(&mut expected.trace_messages, &mut expected.cover_counts);
                    sort_events(&mut typed.trace_messages, &mut typed.cover_counts);
                }
                for mut observed in [events, edge.unwrap(), combined.unwrap()] {
                    if hierarchical {
                        sort_events(&mut observed.trace_messages, &mut observed.cover_counts);
                    }
                    assert_eq!(observed.trace_messages, typed.trace_messages, "{context}");
                    assert_eq!(observed.cover_counts, typed.cover_counts, "{context}");
                }
                assert_eq!(typed.trace_messages, expected.trace_messages, "{context}");
                assert_eq!(typed.cover_counts, expected.cover_counts, "{context}");
                last_drive = Some(inputs);
                last_outputs = Some(expected.outputs);
                compiled_state = typed.next_state;
                oracle_state = expected.next_state;
            }
            (Err(error), Err(typed), Err(prepared)) if expected_error(&error) => {
                check_error(&error, &typed, hierarchical, context);
                check_error(&error, &prepared, hierarchical, context);
                check_error(&error, &edge.unwrap_err(), hierarchical, context);
                check_error(&error, &combined.unwrap_err(), hierarchical, context);
                // A destructive tick implementation may invalidate its state
                // on failure. Explicitly restore before using it again.
                tick.restore(&compiled_state).unwrap();
            }
            (oracle, typed, prepared) => panic!(
                "unexpected cycle result: interpreter={oracle:?}, step={typed:?}, tick={prepared:?}\n{context}"
            ),
        }
        assert_eq!(
            tick.snapshot().unwrap().values(),
            oracle_state.values(),
            "{context}"
        );
        assert_eq!(
            split.snapshot().unwrap().values(),
            oracle_state.values(),
            "{context}"
        );
        // Failed atomic ticks publish no new outputs or register values.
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

/// Exercise shared code for a generated child with independently driven ports.
pub fn replicate_block(package: &mut Package) -> Result<(), Box<dyn std::error::Error>> {
    let child = package.get_top_block().expect("generated top block");
    let mut parent = BlockBuilder::new("parent");
    parent.clock_port("clk")?;
    for name in ["left", "right"] {
        let inst = parent.instantiate(name, child)?;
        for port in child.input_ports() {
            let input = child.port_name(port);
            let value =
                parent.input_port(&format!("{name}_{input}"), child.port_type(port).clone())?;
            parent.instantiation_input(inst, input, value)?;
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
    if topology & 2 != 0 {
        replicate_block(&mut package).expect("generated block can be instantiated");
    }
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
