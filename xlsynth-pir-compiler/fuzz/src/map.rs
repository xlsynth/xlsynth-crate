// SPDX-License-Identifier: Apache-2.0

//! Generates packages with one observable map for translation validation.
//! Array lengths span one to two batches, including partial final batches.

use rand::SeedableRng;
use rand_pcg::Pcg64;
use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_random::{
    EntropySource, GeneratedPackage, GenerationError, OperationSet, RandomFnOptions,
    RandomOperation as Op, RngEntropy, StopPolicy, generate_map_package,
};

/// A bit-sliced word holds one bit from each of 64 array elements.
const LANES: usize = u64::BITS as usize;

/// Give the JIT a scalar body with enough arithmetic and bitwise work to
/// amortize packing. The compiler decides whether to batch each map.
pub(crate) fn generate(seed: u64) -> Result<GeneratedPackage, GenerationError> {
    let mut source = RngEntropy::new(Pcg64::seed_from_u64(seed));
    let length = LANES + (source.take_u64() % (LANES + 1) as u64) as usize;
    let options = RandomFnOptions {
        // Operand preparation inserts slices and extensions. Permit a
        // computed result narrower or wider than the input.
        max_bit_width: 128,
        max_nodes: 32,
        allow_arrays: false,
        allow_tuples: false,
        enabled_operations: OperationSet::new([
            Op::Literal,
            Op::Not,
            Op::Neg,
            Op::Reverse,
            Op::Add,
            Op::Sub,
            Op::And,
            Op::Or,
            Op::Xor,
            Op::Nand,
            Op::Nor,
        ]),
        ..RandomFnOptions::default()
    };
    let width = 1 + (source.take_u64() % options.max_bit_width as u64) as usize;
    generate_map_package(
        &mut source,
        &options,
        StopPolicy::ExactBodyNodes(options.max_nodes - 1),
        Type::Bits(width),
        length,
    )
}
