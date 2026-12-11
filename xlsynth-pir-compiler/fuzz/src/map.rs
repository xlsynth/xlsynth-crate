// SPDX-License-Identifier: Apache-2.0

//! Generates packages with one observable map for translation validation.
//! Array lengths span one to two batches, including partial final batches.

use rand::SeedableRng;
use rand_pcg::Pcg64;
use xlsynth_pir::ir::{Fn, NaryOp, NodePayload, PackageMember, Type};
use xlsynth_pir::ir_random::{
    EntropySource, GeneratedPackage, GenerationError, OperationSet, RandomFnOptions,
    RandomOperation as Op, RngEntropy, StopPolicy, generate_map_package,
};

/// A bit-sliced word holds one bit from each of 64 array elements.
const LANES: usize = u64::BITS as usize;

/// PIR operations with a bit-sliced lowering. The proof checks which
/// implementation was emitted, independently of the generator's choices.
pub(crate) const OPERATIONS: &[Op] = &[
    Op::Literal,
    Op::Identity,
    Op::Not,
    Op::Neg,
    Op::Reverse,
    Op::OrReduce,
    Op::AndReduce,
    Op::XorReduce,
    Op::Add,
    Op::Sub,
    Op::Umul,
    Op::Smul,
    Op::And,
    Op::Or,
    Op::Xor,
    Op::Nand,
    Op::Nor,
    Op::Eq,
    Op::Ne,
    Op::Ugt,
    Op::Uge,
    Op::Ult,
    Op::Ule,
    Op::Sgt,
    Op::Sge,
    Op::Slt,
    Op::Sle,
    Op::ZeroExt,
    Op::SignExt,
    Op::BitSlice,
    Op::Concat,
    Op::Sel,
];

/// Screen out bodies below the compiler's batching threshold. This only
/// shapes the sample. The proof independently checks the emitted caller.
fn enough_work(f: &Fn) -> bool {
    let limbs =
        f.get_node_ty(f.params[0]).bit_count().div_ceil(64) + f.ret_ty.bit_count().div_ceil(64);
    let work = f
        .nodes
        .iter()
        .filter(|node| {
            !matches!(
                node.payload,
                NodePayload::Nil
                    | NodePayload::Param
                    | NodePayload::Literal(_)
                    | NodePayload::BitSlice { .. }
                    | NodePayload::Nary(NaryOp::Concat, _)
                    | NodePayload::ZeroExt { .. }
            )
        })
        .count();
    work >= 12.max(3 * limbs)
}

/// Wider bodies need more work to amortize transposing multiple limbs.
/// Narrow bodies also vary the product width independently of both inputs.
pub(crate) fn generate(seed: u64) -> Result<GeneratedPackage, GenerationError> {
    let mut source = RngEntropy::new(Pcg64::seed_from_u64(seed));
    let length = LANES + (source.take_u64() % (LANES + 1) as u64) as usize;
    let (max_bit_width, max_nodes) = match source.take_u64() % 8 {
        0..=1 => (16, 40),
        2..=5 => (128, 40),
        6 => (256, 64),
        _ => (512, 112),
    };
    let options = RandomFnOptions {
        max_bit_width,
        max_nodes,
        allow_arrays: false,
        allow_tuples: false,
        // Product circuits grow quadratically in the result width.
        max_multiply_operand_bit_width: Some(8),
        allow_arbitrary_width_multiply: max_bit_width == 16,
        enabled_operations: OperationSet::new(OPERATIONS.iter().copied()).with_binary_selects(),
        ..RandomFnOptions::default()
    };
    let width = 1 + (source.take_u64() % options.max_bit_width as u64) as usize;
    // A draw with many slices can fall below the cutoff even with these
    // budgets. Retry from the same entropy stream before invoking the JIT.
    for _ in 0..8 {
        let generated = generate_map_package(
            &mut source,
            &options,
            StopPolicy::ExactBodyNodes(options.max_nodes - 1),
            Type::Bits(width),
            length,
        )?;
        let PackageMember::Function(body) = &generated.package.members[0] else {
            unreachable!("map body precedes its caller")
        };
        if enough_work(body) {
            return Ok(generated);
        }
    }
    Err(GenerationError::Construction(format!(
        "seed {seed} produced no map with enough work for batching"
    )))
}
