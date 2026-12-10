// SPDX-License-Identifier: Apache-2.0

//! Generation options for the word-level Lean differential fuzz targets.
//!
//! Both targets draw from the same pure PIR operations and aggregate types.
//! Blocks can sample a generated function's result on each clock.

use libfuzzer_sys::arbitrary::Unstructured;
use rand::{RngCore, seq::IteratorRandom};
use xlsynth_pir::ir::Package;
use xlsynth_pir::ir_random::{
    ArrayAssumptionMode, BlockPackageOptions, DepletableBytes, OperationSet, RandomBlockOptions,
    RandomBlockResetTiming, RandomFnOptions, RandomOperation, StopPolicy, generate_block_package,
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

/// Configures a sequential block with synchronous reset on every register.
///
/// Ports and registers may have zero width. Passing these options directly
/// to PIR generates a block without calls.
pub fn lean_block_options() -> RandomBlockOptions {
    RandomBlockOptions {
        min_input_ports: 1,
        max_input_ports: 3,
        min_output_ports: 1,
        allow_zero_width_ports_and_registers: true,
        require_reset_on_all_registers: true,
        reset_timing: RandomBlockResetTiming::Synchronous,
        function_options: RandomFnOptions {
            allow_map: false,
            ..lean_function_options()
        },
        ..RandomBlockOptions::default()
    }
}

/// The first byte of a block fuzz input selects which operations are available.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockMode {
    CallFree,
    FullWithInvokes,
    CompactWithInvokes,
}

impl BlockMode {
    fn from_byte(byte: u8) -> Self {
        if byte.is_multiple_of(2) {
            return Self::CallFree;
        }
        // Skip the parity bit so odd inputs split evenly between profiles
        // without consuming any bytes from the block graph.
        let profile_bits = [byte >> 1];
        if Unstructured::new(&profile_bits)
            .ratio(1, 2)
            .expect("one byte suffices for a two-way choice")
        {
            Self::FullWithInvokes
        } else {
            Self::CompactWithInvokes
        }
    }
}

/// Shorter helpers leave more bytes for subsequent caller operations. A
/// smaller operation set makes calls more frequent, and narrow values are
/// more likely to match a register or another operation's operand type.
fn compact_call_options(options: &mut RandomFnOptions, rng: &mut impl RngCore) {
    const OTHER_OPERATIONS: usize = 6;
    let required = [RandomOperation::Literal, RandomOperation::Invoke];
    let sampled = options
        .enabled_operations
        .iter()
        .filter(|op| !required.contains(op))
        .choose_multiple(rng, OTHER_OPERATIONS);
    options.enabled_operations = OperationSet::new(required.into_iter().chain(sampled));
    options.max_nodes = 16;
    options.max_bit_width = 8;
}

/// Generates a sequential block for the eight-clock Lean/PIR comparison.
///
/// Odd inputs request a call with an observable use. Even inputs stay
/// call-free and retain the full set of block extension operations.
pub fn generate_lean_block(data: &[u8], rng: &mut impl RngCore) -> Package {
    // The wiring header, block body and callees share the byte stream.
    // Expand short inputs deterministically so a caller can keep building
    // after generating a helper.
    const MIN_GRAPH_BYTES: usize = 2048;
    let mut padded = [0u8; MIN_GRAPH_BYTES];
    let graph = if data.len() < padded.len() {
        padded[..data.len()].copy_from_slice(data);
        rng.fill_bytes(&mut padded[data.len()..]);
        &padded[..]
    } else {
        data
    };
    let (&mode_byte, graph) = graph.split_first().expect("padded graph");
    let mut source = DepletableBytes::new(graph);
    let mut options = lean_block_options();
    let mode = BlockMode::from_byte(mode_byte);
    let options = match mode {
        BlockMode::CallFree => BlockPackageOptions::CallFree(&options),
        BlockMode::FullWithInvokes | BlockMode::CompactWithInvokes => {
            // The Lean block emitter lowers extensions in the block itself,
            // but not in the functions it calls.
            options.function_options.allow_extension_ops = false;
            if matches!(mode, BlockMode::CompactWithInvokes) {
                compact_call_options(&mut options.function_options, rng);
            }
            BlockPackageOptions::RequireObservableInvoke(&options)
        }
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
    use xlsynth_pir::block_eval::{BlockCycleResult, BlockEvaluator, RegisterInit};
    use xlsynth_pir::ir::NodePayload;
    use xlsynth_pir::ir_utils::operands;
    use xlsynth_pir::ir_value_utils::{
        ir_value_from_lsb0_bits_with_layout, zero_ir_value_for_type,
    };

    fn replay_package(seed: u32) -> Package {
        let data = seed.to_le_bytes();
        let mut rng = StdRng::from_seed(*blake3::hash(&data).as_bytes());
        generate_lean_block(&data, &mut rng)
    }

    // Verifies: Only odd inputs require calls.
    // Catches: Routing old inputs to the wrong profile.
    #[test]
    fn block_profiles_allow_calls_only_on_odd_inputs() {
        for byte in 0..=u8::MAX {
            let package = replay_package(u32::from(byte));
            let has_call = package.members.len() > 1;
            // Pin the original four-byte cycle for corpus replay.
            match BlockMode::from_byte(byte) {
                BlockMode::CallFree => {
                    assert!(byte.is_multiple_of(2));
                    assert!(!has_call);
                }
                BlockMode::FullWithInvokes => {
                    assert_eq!(byte % 4, 1);
                    assert!(has_call);
                }
                BlockMode::CompactWithInvokes => {
                    assert_eq!(byte % 4, 3);
                    assert!(has_call);
                }
            }
        }
    }

    /// Evaluate two non-reset clocks with a forced result for the first call.
    ///
    /// Compare all-zero and all-one results. If their traces
    /// differ, at least one differs from the unmodified result. Two clocks
    /// expose both a register update and a later read of that register.
    fn forced_trace(mut package: Package, bit: bool) -> [BlockCycleResult; 2] {
        let block = package.get_top_block_mut().unwrap();
        let call = block
            .graph
            .nodes
            .iter_mut()
            .find(|n| matches!(n.payload, NodePayload::Invoke { .. }))
            .expect("required invoke");
        let bits = vec![bit; call.ty.bit_count()];
        call.payload =
            NodePayload::Literal(ir_value_from_lsb0_bits_with_layout(&call.ty, &bits).unwrap());

        let block = package.get_top_block().unwrap();
        let reset = block.reset.as_ref().unwrap();
        let inputs = block
            .input_ports()
            .map(|port| {
                if port == reset.port {
                    IrValue::bool(reset.active_low)
                } else {
                    zero_ir_value_for_type(block.port_type(port))
                }
            })
            .collect::<Vec<_>>();
        let eval = BlockEvaluator::prepare(&package, &block.name).unwrap();
        let state = eval.initial_state(RegisterInit::AllZeros).unwrap();
        let first = eval.step(&state, &inputs).unwrap();
        let second = eval.step(&first.next_state, &inputs).unwrap();
        [first, second]
    }

    // Verifies: Different call results reach outputs or state in both profiles.
    // Catches: Dead calls, masked writes and loss of either observation.
    #[test]
    fn changing_one_call_reaches_outputs_or_committed_state_in_both_profiles() {
        for profile in [BlockMode::FullWithInvokes, BlockMode::CompactWithInvokes] {
            let mut outputs = 0;
            let mut registers = 0;
            let mut total = 0;
            for byte in 0..=u8::MAX {
                if BlockMode::from_byte(byte) != profile {
                    continue;
                }
                let package = replay_package(u32::from(byte));
                let zeros = forced_trace(package.clone(), false);
                let ones = forced_trace(package, true);
                let mut clocks = zeros.iter().zip(&ones);
                let output = clocks.clone().any(|(a, b)| a.outputs != b.outputs);
                let state = clocks.any(|(a, b)| a.next_state.values() != b.next_state.values());
                assert!(output || state, "masked call on input {byte}");
                outputs += usize::from(output);
                registers += usize::from(state);
                total += 1;
            }
            assert!(total > 0 && outputs * 4 >= total && registers * 4 >= total);
        }
    }

    #[test]
    fn block_calls_compose_with_ordinary_logic() {
        // Search live paths, since a call with no users cannot affect the
        // comparison. Require both directions in one generated package:
        // ordinary logic feeds a call, and a non-sink operation transforms a
        // call-dependent value before it reaches an output or register write.
        let mut saw_computed_argument = false;
        let mut saw_computed_result = false;
        for seed in (1..4096).step_by(2) {
            let package = replay_package(seed);
            let block = package.get_top_block().unwrap();
            let is_call = |r| matches!(block.get_node(r).payload, NodePayload::Invoke { .. });
            let mut pending = block
                .nodes
                .iter()
                .filter_map(|node| match node.payload {
                    NodePayload::RegisterWrite { arg, .. }
                    | NodePayload::OutputPort { arg, .. } => Some(arg),
                    _ => None,
                })
                .collect::<Vec<_>>();
            let mut live = std::collections::HashSet::new();
            while let Some(r) = pending.pop() {
                if !live.insert(r) {
                    continue;
                }
                pending.extend(operands(&block.get_node(r).payload));
            }

            let mut call_dependent = std::collections::HashSet::new();
            let mut computed_argument = false;
            let mut computed_result = false;
            for (index, node) in block.nodes.iter().enumerate() {
                let r = xlsynth_pir::ir::NodeRef { index };
                if !live.contains(&r) {
                    continue;
                }
                let args = operands(&block.get_node(r).payload);
                if is_call(r) {
                    computed_argument |= args.iter().any(|&arg| {
                        !is_call(arg) && !operands(&block.get_node(arg).payload).is_empty()
                    });
                    call_dependent.insert(r);
                    continue;
                }
                if args.iter().any(|operand| call_dependent.contains(operand)) {
                    call_dependent.insert(r);
                    if !matches!(
                        &node.payload,
                        NodePayload::OutputPort { .. } | NodePayload::RegisterWrite { .. }
                    ) {
                        computed_result = true;
                    }
                }
            }
            saw_computed_argument |= computed_argument;
            saw_computed_result |= computed_result;
            if computed_argument && computed_result {
                return;
            }
        }
        panic!(
            "same-package live block calls: computed argument = {saw_computed_argument}, result transformed by later logic = {saw_computed_result}"
        );
    }
}
