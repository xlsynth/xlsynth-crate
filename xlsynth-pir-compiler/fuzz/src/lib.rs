// SPDX-License-Identifier: Apache-2.0

//! Connects the PIR random generators to the Cranelift translation validator
//! for fuzzing and replay. [`xlsynth_pir::ir_random`] builds the graphs and
//! measures their observable fan-in. This crate selects a supported subset
//! and accumulates those measurements only for programs that prove.

#![cfg(feature = "has-bitwuzla")]

mod map;
mod operand_widths;
pub mod validate;

pub use operand_widths::OperandWidths;

use std::collections::{BTreeMap, BTreeSet};

use rand::{RngCore, SeedableRng};
use rand_pcg::Pcg64;
use serde::Serialize;
use xlsynth_pir::block_transition::lower_block_transition;
use xlsynth_pir::ir::{NodeGraph, NodePayload};
use xlsynth_pir::ir_random::{
    DepletableBytes, GeneratedBlock, GeneratedFn, GeneratedFnStats, GenerationError, OperationSet,
    RandomBlockOptions, RandomBlockResetTiming, RandomFnOptions, RandomOperation as Op, StopPolicy,
    generate_block, generate_fn,
};

use validate::{Finding, prove};

/// Largest sampled width for standalone functions, blocks and the shift matrix.
pub const MAX_BIT_WIDTH: usize = 64;

/// Restricts generation to pure, scalar operations handled by both encoders.
fn options() -> RandomFnOptions {
    // Scalar division and remainder lower to potentially trapping CLIF.
    // The validator rejects those instructions even when guarded.
    let enabled_operations = OperationSet::new(
        OperationSet::all_supported()
            .iter()
            .filter(|op| !matches!(op, Op::Udiv | Op::Sdiv | Op::Umod | Op::Smod)),
    );
    RandomFnOptions {
        enabled_operations,
        max_nodes: 24,
        max_bit_width: MAX_BIT_WIDTH,
        allow_arrays: false,
        allow_tuples: false,
        allow_gate: true,
        allow_arbitrary_width_multiply: true,
        max_multiply_operand_bit_width: Some(8),
        ..RandomFnOptions::default()
    }
}

/// Produces ordinary libFuzzer corpus bytes. Consecutive seeds alternate
/// between scalar functions and lifted sequential block transitions.
pub fn seed_input(seed: u64) -> [u8; 1025] {
    let mut input = [0; 1025];
    input[0] = seed as u8;
    Pcg64::seed_from_u64(seed).fill_bytes(&mut input[1..]);
    input
}

/// The original program and its observable fan-in, before any block lifting.
pub enum Sample {
    Function(GeneratedFn),
    Block(GeneratedBlock),
}

/// Maps corpus bytes to the same original graph for proof and coverage replay.
pub fn generate_sample(data: &[u8]) -> Result<Sample, GenerationError> {
    let mut input = seed_input(data.first().copied().unwrap_or(0).into());
    let len = data.len().min(input.len());
    input[..len].copy_from_slice(&data[..len]);
    let options = options();
    let stop = StopPolicy::WhenEntropyDepleted;
    if input[0] & 1 == 0 {
        // generate_fn draws the parameter count first. Keep a nonempty
        // domain of symbolic inputs even for very short fuzz samples.
        let count = 1 + u64::from(input[1]) % options.max_params as u64;
        input[1..9].copy_from_slice(&count.to_le_bytes());
        generate_fn(&mut DepletableBytes::new(&input[1..]), &options, stop).map(Sample::Function)
    } else {
        let options = RandomBlockOptions {
            function_options: options,
            min_input_ports: 1,
            max_input_ports: 4,
            min_output_ports: 1,
            max_output_ports: 2,
            max_registers: 2,
            reset_timing: RandomBlockResetTiming::Synchronous,
            ..RandomBlockOptions::default()
        };
        generate_block(&mut DepletableBytes::new(&input[1..]), &options, stop).map(Sample::Block)
    }
}

/// Proven cases and structural coverage of their original PIR graphs. The
/// generator measures transitive fan-in of returns, outputs and register
/// writes.
#[derive(Default, Serialize)]
pub struct Coverage {
    proved_functions: u64,
    proved_scalar_maps: u64,
    proved_batched_maps: u64,
    proved_transitions: u64,
    proved_reset_writes: u64,
    proved_enabled_writes: u64,
    proved_writes_with_both: u64,
    proved_live_operations: BTreeMap<String, usize>,
    proved_live_widths: BTreeSet<usize>,
    proved_live_operand_widths: OperandWidths,
    unsupported: u64,
    unknown: u64,
    failed: u64,
}

impl Coverage {
    /// Returns the number of proved live PIR nodes with this ordered signature.
    pub fn live_operand_width_count(&self, op: &str, widths: &[usize]) -> usize {
        self.proved_live_operand_widths.count(op, widths)
    }

    /// Checks the same program under libFuzzer and corpus replay. Coverage is
    /// credited only after the complete translation has been proved.
    pub fn check(&mut self, data: &[u8]) -> Result<(), Finding> {
        let result = generate_sample(data)
            .map_err(|e| Finding::Failure(e.to_string()))
            .and_then(|sample| self.prove_sample(sample));
        self.record_outcome(result)
    }

    /// Proves a package from a little-endian seed. Short inputs are padded
    /// with zeroes and bytes beyond the first eight are ignored.
    pub fn check_map(&mut self, data: &[u8]) -> Result<(), Finding> {
        let mut seed = [0; 8];
        let len = data.len().min(seed.len());
        seed[..len].copy_from_slice(&data[..len]);
        let result = map::generate(u64::from_le_bytes(seed))
            .map_err(|e| Finding::Failure(e.to_string()))
            .and_then(|generated| {
                match validate::prove_map(&generated.package)? {
                    validate::MapLowering::Scalar => self.proved_scalar_maps += 1,
                    validate::MapLowering::Batched => self.proved_batched_maps += 1,
                }
                for (member, stats) in generated
                    .package
                    .members
                    .iter()
                    .zip(generated.function_stats)
                {
                    self.record(member.graph(), stats);
                }
                Ok(())
            });
        self.record_outcome(result)
    }

    /// Counts unsuccessful attempts separately from proved graph coverage.
    fn record_outcome(&mut self, result: Result<(), Finding>) -> Result<(), Finding> {
        if let Err(finding) = &result {
            match finding {
                Finding::Unsupported(_) => self.unsupported += 1,
                Finding::Unknown(_) => self.unknown += 1,
                Finding::Failure(_) => self.failed += 1,
            }
        }
        result
    }

    /// Adds original graph measurements once the validator has proved the
    /// sample.
    fn record(&mut self, graph: &NodeGraph, stats: GeneratedFnStats) {
        self.proved_live_operand_widths.record(graph, &stats);
        for (op, count) in stats.live_operations {
            *self.proved_live_operations.entry(op).or_default() += count;
        }
        self.proved_live_widths.extend(stats.live_bits_widths);
    }

    /// Proves the standalone lowering and credits the original source graph.
    fn prove_sample(&mut self, sample: Sample) -> Result<(), Finding> {
        let generated = match sample {
            Sample::Function(generated) => {
                prove(&generated.function)?;
                self.proved_functions += 1;
                self.record(&generated.function, generated.stats);
                return Ok(());
            }
            Sample::Block(generated) => generated,
        };
        let stats = generated.stats.clone();
        let package = generated.into_top_package("clif_proof");
        let block = package.get_top_block().expect("generated top block");
        let transition = lower_block_transition(&package, &block.name)
            .map_err(|e| Finding::Failure(format!("{e}\n{package}")))?;
        prove(&transition.function).map_err(|mut finding| {
            let (Finding::Failure(message)
            | Finding::Unsupported(message)
            | Finding::Unknown(message)) = &mut finding;
            message.push_str(&format!("\nOriginal block:\n{package}"));
            finding
        })?;
        self.proved_transitions += 1;
        for node in &block.nodes {
            if let NodePayload::RegisterWrite {
                reset, load_enable, ..
            } = &node.payload
            {
                self.proved_reset_writes += u64::from(reset.is_some());
                self.proved_enabled_writes += u64::from(load_enable.is_some());
                self.proved_writes_with_both += u64::from(reset.is_some() && load_enable.is_some());
            }
        }
        self.record(block, stats);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xlsynth_pir::ir_parser::Parser;
    use xlsynth_pir::ir_random::gather_block_stats;

    #[test]
    fn shift_widths_come_from_live_source_operands_in_order() {
        let package = Parser::new(
            r#"package shifts
top block shifts(a: bits[5], b: bits[16], out: bits[5]) {
  a: bits[5] = input_port(name=a, id=1)
  b: bits[16] = input_port(name=b, id=2)
  dead: bits[16] = shra(b, a, id=3)
  live: bits[5] = shra(a, b, id=4)
  twice: bits[5] = xor(live, live, id=5)
  out: () = output_port(twice, name=out, id=6)
}
"#,
        )
        .parse_and_validate_package()
        .unwrap();
        let block = package.get_top_block().unwrap().clone();
        let mut coverage = Coverage::default();
        coverage
            .prove_sample(Sample::Block(GeneratedBlock {
                stats: gather_block_stats(&block),
                block,
            }))
            .unwrap();
        assert_eq!(coverage.live_operand_width_count("shra", &[5, 16]), 1);
        assert_eq!(coverage.live_operand_width_count("shra", &[16, 5]), 0);
        assert_eq!(coverage.live_operand_width_count("xor", &[5, 5]), 1);
        let json = serde_json::to_value(coverage).unwrap();
        assert_eq!(
            json["proved_live_operand_widths"]["shra"],
            serde_json::json!([{"operand_widths": [5, 16], "nodes": 1}])
        );
    }

    #[test]
    fn prove_map_seeds() {
        let mut coverage = Coverage::default();
        for seed in 0_u64..8 {
            coverage.check_map(&seed.to_le_bytes()).unwrap();
        }
        assert_eq!(
            coverage.proved_scalar_maps + coverage.proved_batched_maps,
            8
        );
        assert_eq!(coverage.proved_live_operations["map"], 8);
        assert!(!coverage.proved_live_widths.is_empty());
    }

    #[test]
    fn prove_function_and_block_seeds() {
        let mut coverage = Coverage::default();
        for seed in 0..16 {
            coverage.check(&seed_input(seed)).unwrap();
        }
        assert_eq!(coverage.proved_functions, 8);
        assert_eq!(coverage.proved_transitions, 8);
        assert!(coverage.proved_reset_writes > 0);
        assert!(coverage.proved_enabled_writes > 0);
        assert!(
            coverage
                .proved_live_operations
                .contains_key("register_write")
        );
        assert!(
            ["shll", "shrl", "shra"]
                .iter()
                .any(|op| coverage.proved_live_operations.contains_key(*op))
        );
        assert!(
            coverage
                .proved_live_widths
                .iter()
                .any(|w| w % 2 == 1 && *w > 1)
        );
    }
}
