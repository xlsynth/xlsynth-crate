// SPDX-License-Identifier: Apache-2.0

//! Compares native package execution with the PIR evaluator on maps large
//! enough for bit-sliced execution. Returning the entire map makes every
//! lane observable, including a partially filled final batch.

#![no_main]

use libfuzzer_sys::fuzz_target;
use rand::SeedableRng;
use rand_pcg::Pcg64;
use xlsynth_pir::ir::{Package, Type};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package};
use xlsynth_pir::ir_random::{
    EntropySource, OperationSet, RandomFnOptions, RandomOperation as Op, RngEntropy, StopPolicy,
    generate_map_package,
};
use xlsynth_pir::random_inputs::generate_uniform_value;
use xlsynth_pir_compiler::PirFunctionCompiler;

/// A bit-sliced word holds one bit from each of 64 array elements.
const LANES: usize = u64::BITS as usize;

/// Give the JIT a scalar body with enough arithmetic and bitwise work to
/// amortize packing. The compiler decides whether to batch each map.
fn generate(source: &mut impl EntropySource) -> Package {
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
        source,
        &options,
        StopPolicy::ExactBodyNodes(options.max_nodes - 1),
        Type::Bits(width),
        length,
    )
    .expect("valid scalar map options")
    .package
}

fuzz_target!(|seed: u64| {
    let mut source = RngEntropy::new(Pcg64::seed_from_u64(seed));
    let package = generate(&mut source);
    let top = package.get_top_fn().expect("generated top");
    let args = [generate_uniform_value(
        &mut source,
        top.get_node_ty(top.params[0]),
    )];
    let expected = match eval_fn_in_package(&package, top, &args) {
        FnEvalResult::Success(success) => success.value,
        other => panic!("PIR evaluation failed:\n{package}\n{other:?}"),
    };
    let actual = PirFunctionCompiler::compile_package(&package)
        .and_then(|compiler| compiler.run_ir_values(&args))
        .unwrap_or_else(|error| panic!("native map failed:\n{package}\n{error}"));
    assert_eq!(actual, expected, "seed={seed}\n{package}\nargs={args:?}");
});
