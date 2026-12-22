// SPDX-License-Identifier: Apache-2.0

//! The binding tests and the fuzzer use the same compiled Rust fixture.
//! Build the reference inputs as logical values, independent of native offsets.

use std::error::Error;

use rand::{SeedableRng, rngs::StdRng};
use xlsynth_bx::{
    ResetBehavior, check_module, emit_rust_bindings, empty_package, lower_module, parse_module,
};
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::random_inputs::generate_mixed_values_with_rng;
use xlsynth_pir_compiler::block::CompiledBlock;
use xlsynth_pir_compiler_runtime::{
    Bool, SignedBitsInU8, SignedBitsInU64, SignedWideBits, UnsignedBitsInU8, UnsignedBitsInU64,
    UnsignedWideBits,
};

include!("../fixtures/exchange.golden.rs");

pub const SOURCE: &str = include_str!("../fixtures/exchange.bx");

/// Check that the Rust compiled into this binary is what the generator emits.
pub fn compile() -> Result<CompiledBlock, Box<dyn Error>> {
    let checked = check_module(&parse_module(SOURCE)?)?;
    let rust = emit_rust_bindings(&checked, "exchange")?;
    assert_eq!(
        format!("// SPDX-License-Identifier: Apache-2.0\n\n{rust}"),
        include_str!("../fixtures/exchange.golden.rs")
    );
    let package = lower_module(&checked, empty_package("packets"), ResetBehavior::default())?;
    Ok(CompiledBlock::compile(&package, "exchange")?)
}

/// Compare the selected request and the entire registered bus on every edge.
pub fn compare_trace(block: &CompiledBlock, seed: u64, holds: u64) -> Result<(), Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(seed);
    let init = RegisterInit::Random { seed };
    let mut sim = Simulation::new(block, init.clone())?;
    let mut reference = block.new_continuation(init)?;
    let mut previous = Vec::new();
    let mut hold_bits = holds;
    for tick in 0..32 {
        let mut inputs =
            generate_mixed_values_with_rng(&mut rng, block.inputs().iter().map(|p| &p.ty));
        // One hold bit per port per edge. Mutating a hold changes the reset
        // or bus timing without changing the rest of the random stimulus.
        for (input, last) in inputs.iter_mut().zip(previous) {
            if hold_bits & 1 != 0 {
                *input = last;
            }
            hold_bits >>= 1;
        }
        sim.inputs.rst = Bool::new(inputs[0].to_bool()?);
        sim.inputs.bus = bus(&inputs[1])?;
        sim.tick()?;
        reference.tick(&inputs)?;
        let expected = BlockOutputs {
            selected: request(&reference.output(0)?)?,
            previous: bus(&reference.output(1)?)?,
        };
        assert_eq!(
            sim.outputs()?,
            &expected,
            "seed {seed}, holds {holds:#x}, tick {tick}"
        );
        previous = inputs;
    }
    Ok(())
}

/// Rebuild both lanes by index rather than assuming a native array stride.
fn bus(value: &IrValue) -> Result<Bus, Box<dyn Error>> {
    let [valid, requests] = value.as_elements()? else {
        return Err("expected a valid mask and request array".into());
    };
    let [lo, hi] = requests.as_elements()? else {
        return Err("expected two request lanes".into());
    };
    Ok(Bus {
        valid: UnsignedBitsInU8::from_raw_bits(valid.to_u64()?),
        requests: [request(lo)?, request(hi)?],
    })
}

/// Decode by BX field order, without using the layout metadata under test.
fn request(value: &IrValue) -> Result<Request, Box<dyn Error>> {
    let [tag, delta, payload, b63, b64, b65, b127, b128, b129, last] = value.as_elements()? else {
        return Err("unexpected request fields".into());
    };
    Ok(Request {
        tag: UnsignedBitsInU8::from_raw_bits(tag.to_u64()?),
        delta: SignedBitsInU8::new(delta.to_i64()?.try_into()?),
        payload: UnsignedWideBits::from_limbs(payload.as_bits()?.limbs().try_into()?)?,
        bits63: SignedBitsInU64::new(b63.to_i64()?),
        bits64: UnsignedBitsInU64::new(b64.to_u64()?),
        bits65: UnsignedWideBits::from_limbs(b65.as_bits()?.limbs().try_into()?)?,
        bits127: SignedWideBits::from_limbs(b127.as_bits()?.limbs().try_into()?)?,
        bits128: UnsignedWideBits::from_limbs(b128.as_bits()?.limbs().try_into()?)?,
        bits129: SignedWideBits::from_limbs(b129.as_bits()?.limbs().try_into()?)?,
        last: Bool::new(last.to_bool()?),
    })
}
