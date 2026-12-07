// SPDX-License-Identifier: Apache-2.0

//! Generation options for the word-level Lean differential fuzz targets.
//!
//! Both targets draw from the same pure PIR operations and aggregate types.
//! Blocks can sample a generated function's result on each clock.

use rand::{Rng, RngCore};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_random::{
    ArrayAssumptionMode, BlockPackageOptions, DepletableBytes, OperationSet, RandomBlockOptions,
    RandomBlockResetTiming, RandomFnOptions, RandomOperation, RegisteredInvokeOutput, StopPolicy,
    generate_block_package,
};

/// Configures function generation for comparing pure return values in Lean and
/// PIR.
///
/// Generated packages can call helper functions and use arrays, tuples,
/// zero-width bits, and PIR extension operations. The generator excludes
/// events, counted loops, and partial products from these cases.
pub fn lean_function_options() -> RandomFnOptions {
    RandomFnOptions {
        max_nodes: 32,
        max_functions: 3,
        max_bit_width: 129,
        max_aggregate_leaves: 12,
        allow_gate: true,
        allow_map: true,
        allow_empty_case_sel: true,
        allow_zero_width_bits: true,
        allow_arbitrary_width_multiply: true,
        allow_extension_ops: true,
        allow_events: false,
        max_counted_fors_per_function: 0,
        array_assumption_mode: ArrayAssumptionMode::ProvenSafe,
        enabled_operations: OperationSet::new(OperationSet::all_supported().iter().filter(|op| {
            !matches!(
                op,
                RandomOperation::Smulp
                    | RandomOperation::Umulp
                    | RandomOperation::CountedFor
                    | RandomOperation::AfterAll
                    | RandomOperation::Assert
                    | RandomOperation::Trace
                    | RandomOperation::Cover
            )
        })),
        ..RandomFnOptions::default()
    }
}

/// Configures a call-free block with synchronous reset on every register.
///
/// Ports and registers may have zero width. The block reuses the function
/// generator's value operations except for `Invoke` and `Map`, which need a
/// separate callee.
pub fn lean_block_options() -> RandomBlockOptions {
    let function = lean_function_options();
    RandomBlockOptions {
        min_input_ports: 1,
        max_input_ports: 3,
        min_output_ports: 1,
        allow_zero_width_ports_and_registers: true,
        require_reset_on_all_registers: true,
        reset_timing: RandomBlockResetTiming::Synchronous,
        function_options: RandomFnOptions {
            max_functions: 1,
            max_invokes_per_function: 0,
            allow_map: false,
            enabled_operations: OperationSet::new(
                function
                    .enabled_operations
                    .iter()
                    .filter(|op| !matches!(op, RandomOperation::Invoke | RandomOperation::Map)),
            ),
            ..function
        },
        ..RandomBlockOptions::default()
    }
}

/// The first byte of a block fuzz input selects the wiring.
enum BlockMode {
    CallFree,
    RegisteredInvoke,
}

impl BlockMode {
    fn from_byte(byte: u8) -> Self {
        if byte.is_multiple_of(2) {
            Self::CallFree
        } else {
            Self::RegisteredInvoke
        }
    }
}

fn sample_invoke_output(rng: &mut impl RngCore) -> RegisteredInvokeOutput {
    const ARITHMETIC_WEIGHT: u32 = 9;
    const DIRECT_READ_WEIGHT: u32 = 1;
    const ADD_PROBABILITY: f64 = 0.5;

    let total_weight = ARITHMETIC_WEIGHT + DIRECT_READ_WEIGHT;
    if !rng.gen_ratio(ARITHMETIC_WEIGHT, total_weight) {
        RegisteredInvokeOutput::Register
    } else if rng.gen_bool(ADD_PROBABILITY) {
        RegisteredInvokeOutput::AddInputSquare
    } else {
        RegisteredInvokeOutput::SubtractInputSquare
    }
}

/// Builds a random sequential block or clocks the result of a random function
/// package into a register. Both use the same eight-clock differential oracle.
pub fn generate_lean_block(data: &[u8], rng: &mut impl RngCore) -> Package {
    // Call-free blocks consume a wiring header before any body operations.
    // Expand short corpus entries reproducibly so they can exercise both.
    let mut padded = [0u8; 512];
    let graph = if data.len() < padded.len() {
        padded[..data.len()].copy_from_slice(data);
        rng.fill_bytes(&mut padded[data.len()..]);
        &padded[..]
    } else {
        data
    };
    let (&mode_byte, graph) = graph.split_first().expect("padded graph");
    let mut source = DepletableBytes::new(graph);
    let options = match BlockMode::from_byte(mode_byte) {
        BlockMode::CallFree => BlockPackageOptions::CallFree(&lean_block_options()),
        BlockMode::RegisteredInvoke => BlockPackageOptions::RegisteredInvoke {
            // The block emitter lowers extensions in the block itself. Helpers
            // can invoke each other, but cannot contain maps or extensions.
            callee: &RandomFnOptions {
                allow_map: false,
                allow_extension_ops: false,
                ..lean_function_options()
            },
            output: sample_invoke_output(rng),
        },
    };
    generate_block_package(&mut source, options, StopPolicy::WhenEntropyDepleted)
        .expect("bounded block generation")
        .package
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};
    use xlsynth_ir_value::IrValue;
    use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
    use xlsynth_pir::ir::NodePayload;
    use xlsynth_pir::random_inputs::{BitValuePattern, generate_pattern_value};

    fn replay_package(seed: u32) -> Package {
        let data = seed.to_le_bytes();
        let mut rng = StdRng::from_seed(*blake3::hash(&data).as_bytes());
        generate_lean_block(&data, &mut rng)
    }

    #[test]
    fn only_odd_first_bytes_generate_calls() {
        for (byte, expected) in [(0, false), (1, true), (254, false), (255, true)] {
            let package = replay_package(byte);
            let block = package.get_top_block().unwrap();
            let has_call = block
                .nodes
                .iter()
                .any(|node| matches!(node.payload, NodePayload::Invoke { .. }));
            assert_eq!(has_call, expected, "first byte {byte}");
        }
    }

    #[test]
    fn constant_one_bit_helper_has_a_varying_arithmetic_output() {
        // This helper takes no arguments and always returns one.
        let package = replay_package(9);
        let block = package.get_top_block().unwrap();
        let evaluator = BlockEvaluator::prepare(&package, &block.name).unwrap();
        let mut state = evaluator
            .initial_state(RegisterInit::Supplied(vec![IrValue::bool(false)]))
            .unwrap();
        // The output is q - data^2, modulo 256.
        for (reset, data, expected) in [(false, 3, 247), (false, 5, 232), (true, 7, 208)] {
            let inputs = [IrValue::bool(reset), IrValue::make_ubits(8, data).unwrap()];
            let cycle = evaluator.step(&state, &inputs).unwrap();
            assert_eq!(cycle.outputs, [IrValue::make_ubits(8, expected).unwrap()]);
            assert_eq!(cycle.next_state.values(), [IrValue::bool(!reset)]);
            state = cycle.next_state;
        }
    }

    #[test]
    fn zero_bit_helper_registers_the_data_alongside_its_result() {
        let package = replay_package(17);
        let block = package.get_top_block().unwrap();
        let evaluator = BlockEvaluator::prepare(&package, &block.name).unwrap();
        let register = |data| {
            IrValue::make_tuple(&[
                IrValue::make_ubits(0, 0).unwrap(),
                IrValue::make_ubits(8, data).unwrap(),
            ])
        };
        let state = evaluator
            .initial_state(RegisterInit::Supplied(vec![register(11)]))
            .unwrap();
        // An even input holds even when the previous data is odd.
        for (data, next) in [(2, 11), (3, 3)] {
            let inputs: Vec<_> = block
                .input_ports()
                .map(|p| {
                    if block.port_name(p) == "data" {
                        IrValue::make_ubits(8, data).unwrap()
                    } else {
                        generate_pattern_value(block.port_type(p), BitValuePattern::Zero)
                    }
                })
                .collect();
            let cycle = evaluator.step(&state, &inputs).unwrap();
            assert_eq!(cycle.next_state.values(), [register(next)]);
            assert_eq!(
                cycle.outputs,
                [IrValue::make_ubits(8, 11 + data * data).unwrap()]
            );
        }
    }

    #[test]
    fn aggregate_state_contributes_one_only_when_nonzero() {
        // Seed 21 computes (q != [0]) - data^2 modulo 256.
        let package = replay_package(21);
        let block = package.get_top_block().unwrap();
        let evaluator = BlockEvaluator::prepare(&package, &block.name).unwrap();
        let inputs = [IrValue::bool(false), IrValue::make_ubits(8, 2).unwrap()];
        for (bit, expected) in [(false, 252), (true, 253)] {
            let register = IrValue::make_array(&[IrValue::bool(bit)]).unwrap();
            let state = evaluator
                .initial_state(RegisterInit::Supplied(vec![register]))
                .unwrap();
            let cycle = evaluator.step(&state, &inputs).unwrap();
            assert_eq!(cycle.outputs, [IrValue::make_ubits(8, expected).unwrap()]);
        }
    }

    #[test]
    fn previous_register_output_tracks_unconditional_helper_writes() {
        // This helper shifts p0 right by bits 1 and 2 of p0. Even inputs
        // still write the helper result in previous-register mode.
        let package = replay_package(2465);
        let block = package.get_top_block().unwrap();
        let evaluator = BlockEvaluator::prepare(&package, &block.name).unwrap();
        let mut state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
        for (p0, output, next) in [(10, 0, 5), (12, 5, 3)] {
            let inputs = [IrValue::bool(false), IrValue::make_ubits(5, p0).unwrap()];
            let cycle = evaluator.step(&state, &inputs).unwrap();
            assert_eq!(cycle.outputs, [IrValue::make_ubits(31, output).unwrap()]);
            assert_eq!(
                cycle.next_state.values(),
                [IrValue::make_ubits(31, next).unwrap()]
            );
            state = cycle.next_state;
        }
    }

    #[test]
    fn nested_invoke_seed_registers_the_leaf_result() {
        // Replay the four bytes 0b 00 00 00 in fuzz_block_lean_eval.
        let package = replay_package(11);
        let block = package.get_top_block().unwrap();
        let write_arg = block
            .nodes
            .iter()
            .find_map(|node| match &node.payload {
                NodePayload::RegisterWrite { arg, .. } => Some(*arg),
                _ => None,
            })
            .unwrap();
        let NodePayload::Invoke { to_apply, .. } = &block.get_node(write_arg).payload else {
            panic!("register must capture a helper call");
        };
        let helper = package.get_fn(to_apply).unwrap();
        assert!(matches!(
            helper.get_node(helper.ret_node_ref.unwrap()).payload,
            NodePayload::Invoke { .. }
        ));

        // The leaf sign-extends p1 from 15 to 48 bits. The output is q + p1^2.
        let evaluator = BlockEvaluator::prepare(&package, &block.name).unwrap();
        let state = evaluator
            .initial_state(RegisterInit::Supplied(vec![
                IrValue::make_ubits(48, 42).unwrap(),
            ]))
            .unwrap();
        for (reset, p1, output, next) in [
            (true, 2, 46, 0),
            (true, 4, 58, 0),
            (false, 2, 46, 42),
            (false, 3, 51, 3),
            (false, 0x4001, 42 + 0x4001 * 0x4001, 0xffff_ffff_c001),
        ] {
            let inputs: Vec<_> = block
                .input_ports()
                .map(|port| match block.port_name(port) {
                    "rst" => IrValue::bool(reset),
                    "p1" => IrValue::make_ubits(15, p1).unwrap(),
                    _ => generate_pattern_value(block.port_type(port), BitValuePattern::Zero),
                })
                .collect();
            let cycle = evaluator.step(&state, &inputs).unwrap();
            assert_eq!(cycle.outputs, [IrValue::make_ubits(48, output).unwrap()]);
            assert_eq!(
                cycle.next_state.values(),
                [IrValue::make_ubits(48, next).unwrap()]
            );
        }
    }
}
