// SPDX-License-Identifier: Apache-2.0

//! Start with independent calls so the JIT must discover both maps. Execute
//! the native code, including the Rust runner that transposes the batches.

#![no_main]

#[path = "../../tests/common/block_equiv.rs"]
pub mod block_equiv;

use std::fmt::Write;

use libfuzzer_sys::fuzz_target;
use rand::{Rng, RngCore, SeedableRng, rngs::StdRng, seq::SliceRandom};
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_random::{DepletableBytes, EntropySource};
use xlsynth_pir::random_inputs::generate_mixed_values_with_rng;
use xlsynth_pir_compiler::is_batch_candidate_after_simplification;

fuzz_target!(|data: &[u8]| {
    // Let the fuzzer change the tail length or carrier width independently
    // of the arithmetic and stimulus.
    let seed = DepletableBytes::new(data).take_u64();
    let [count, size, ..] = seed.to_le_bytes();
    let lanes = 64 + usize::from(count % 65);
    let width = 2 + usize::from(size % 64);
    let mut rng = StdRng::seed_from_u64(seed >> 16);
    let ir = block_ir(&mut rng, lanes, width).unwrap();
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    let block = package.get_top_block().unwrap();
    let init = RegisterInit::Random {
        seed: rng.next_u64(),
    };
    let clocks: Vec<_> = (0..8)
        .map(|_| {
            generate_mixed_values_with_rng(
                &mut rng,
                block.input_ports().map(|p| block.port_type(p)),
            )
        })
        .collect();
    let compiled = block_equiv::compare_block(&package, "dut", init, &clocks, |_| false);
    if let Some(elements) = compiled.batched_elements() {
        assert_eq!(elements, 2 * lanes, "expected both waves to batch\n{ir}");
    }
});

/// Generate the original two-input function, before packing or simplification.
fn mix_ir(rng: &mut StdRng, width: usize) -> Result<String, std::fmt::Error> {
    // Exercise native carrier and limb boundaries while keeping arithmetic
    // narrow enough to amortize the transpose even for a 65-bit result.
    let field = width.min(8);
    let half = field.div_ceil(2);
    let mul = if rng.gen_bool(0.5) { "smul" } else { "umul" };
    let mut ir = format!(
        r#"fn mix(x: bits[{width}] id=1, y: bits[{width}] id=2) -> bits[{width}] {{
  a: bits[{half}] = bit_slice(x, start=0, width={half}, id=3)
  b: bits[{field}] = bit_slice(y, start=0, width={field}, id=4)
  v0: bits[{field}] = {mul}(a, b, id=5)
"#
    );
    for i in 1..=16 {
        let op = ["xor", "add", "sub", "and", "or"].choose(rng).unwrap();
        let arg = if rng.gen_bool(0.5) { "v0" } else { "b" };
        writeln!(
            ir,
            "  v{i}: bits[{field}] = {op}(v{}, {arg}, id={})",
            i - 1,
            i + 5
        )?;
    }
    writeln!(
        ir,
        r#"  ext: bits[{width}] = sign_ext(v16, new_bit_count={width}, id=22)
  rev: bits[{width}] = reverse(y, id=23)
  ret result: bits[{width}] = xor(x, rev, ext, id=24)
}}"#
    )?;
    Ok(ir)
}

/// A cancellation such as sub(v0, v0) can make the simplified body too small
/// to batch. Resample only the arithmetic, keeping the width and lane count.
fn batchable_mix(rng: &mut StdRng, width: usize) -> Result<String, Box<dyn std::error::Error>> {
    for _ in 0..128 {
        let ir = mix_ir(rng, width)?;
        let f = Parser::new(&ir)
            .parse_function_declaration()
            .map_err(|e| e.to_string())?;
        if is_batch_candidate_after_simplification(f)? {
            // Exercise the real optimizer on the original two-input calls.
            return Ok(ir);
        }
    }
    Err(format!("no batchable mix for width {width} after 128 attempts").into())
}

/// Build both waves only once the candidate passes the JIT's cost check.
fn block_ir(
    rng: &mut StdRng,
    lanes: usize,
    width: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    let mix = batchable_mix(rng, width)?;
    let bits = lanes * width;
    let mut ir = format!(
        r#"package batches
{mix}top block dut(clk: clock, x: bits[{bits}], q: bits[{bits}]) {{
  reg saved(bits[{bits}])
  x: bits[{bits}] = input_port(name=x, id=25)
  prev: bits[{bits}] = register_read(register=saved, id=26)"#
    );

    // Emit both calls per lane together. Observe the first wave directly
    // and feed the second back as an operand on the next clock.
    let mut first = Vec::new();
    let mut second = Vec::new();
    for i in 0..lanes {
        let start = i * width;
        let id = 27 + i * 4;
        writeln!(
            ir,
            r#"  x{i}: bits[{width}] = bit_slice(x, start={start}, width={width}, id={id})
  p{i}: bits[{width}] = bit_slice(prev, start={start}, width={width}, id={})
  a{i}: bits[{width}] = invoke(x{i}, p{i}, to_apply=mix, id={})
  b{i}: bits[{width}] = invoke(a{i}, x{i}, to_apply=mix, id={})"#,
            id + 1,
            id + 2,
            id + 3
        )?;
        first.push(format!("a{i}"));
        second.push(format!("b{i}"));
    }
    let id = 27 + lanes * 4;
    writeln!(
        ir,
        r#"  out: bits[{bits}] = concat({}, id={id})
  next: bits[{bits}] = concat({}, id={})
  q: () = output_port(out, name=q, id={})
  w: () = register_write(next, register=saved, id={})
}}"#,
        first.join(", "),
        second.join(", "),
        id + 1,
        id + 2,
        id + 3
    )?;
    Ok(ir)
}
