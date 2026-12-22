// SPDX-License-Identifier: Apache-2.0

//! Compile the generated bindings as a client would. Compare both sides
//! of the clock edge against the ordinary IrValue path.

#[path = "support/exchange.rs"]
mod exchange;

use std::error::Error;

use exchange::SOURCE;
use rand::{RngCore, SeedableRng, rngs::StdRng};
use xlsynth_bx::{ResetBehavior, check_module, empty_package, lower_module, parse_module};
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir_compiler::block::CompiledBlock;
use xlsynth_pir_compiler_runtime::{Bool, SignedBitsInU8, UnsignedBitsInU8, UnsignedWideBits};

#[test]
fn generated_bindings_match_ir_values_across_clock_edges() -> Result<(), Box<dyn Error>> {
    let block = exchange::compile()?;
    let mut rng = StdRng::seed_from_u64(0);
    for seed in 0..128 {
        exchange::compare_trace(&block, seed, rng.next_u64())?;
    }
    Ok(())
}

#[test]
fn drive_nested_requests_and_sample_the_selected_record() -> Result<(), Box<dyn Error>> {
    let block = exchange::compile()?;
    let mut sim = exchange::Simulation::new(&block, RegisterInit::AllZeros)?;
    assert!(sim.outputs().is_err());

    // The signed field and the wide payload leave padding in each request.
    let lo = exchange::Request {
        tag: UnsignedBitsInU8::new(5),
        delta: SignedBitsInU8::new(-7),
        payload: UnsignedWideBits::from_limbs([u64::MAX, 7])?,
        ..Default::default()
    };
    let hi = exchange::Request {
        tag: UnsignedBitsInU8::new(2),
        delta: SignedBitsInU8::new(12),
        payload: UnsignedWideBits::from_limbs([3, 0])?,
        ..Default::default()
    };
    sim.inputs.bus.requests[1] = hi;
    sim.inputs.bus.requests[0] = lo;
    sim.inputs.bus.valid.set(0);
    sim.inputs.bus.valid.set(1);
    // The register captures the whole bus, including both padded requests.
    let mut previous = exchange::Bus::default();
    for (reset, mask) in [(false, 3), (false, 3), (false, 3), (true, 3), (false, 1)] {
        sim.inputs.rst = Bool::new(reset);
        if mask == 1 {
            sim.inputs.bus.valid.clear(1);
        }
        sim.tick()?;
        let reply = sim.outputs()?;
        assert_eq!(reply.selected, if mask == 3 { hi } else { lo });
        assert_eq!(reply.previous, previous);
        previous = if reset {
            exchange::Bus::default()
        } else {
            sim.inputs.bus
        };
    }

    // Moving the simulation must not leave the JIT reading stale pointers.
    let mut sim = Box::new(sim);
    sim.inputs.bus.requests[0] = hi;
    sim.tick()?;
    assert_eq!(sim.outputs()?.selected, hi);
    assert_eq!(sim.outputs()?.previous.requests[0], lo);
    sim.tick()?;
    assert_eq!(sim.outputs()?.previous.requests[0], hi);
    Ok(())
}

#[test]
fn reject_stale_bindings_before_the_first_tick() -> Result<(), Box<dyn Error>> {
    for source in [
        SOURCE.replace("tag: u3, delta: s5", "tag: u4, delta: s4"),
        SOURCE.replace("sN[129]", "sN[130]"),
        SOURCE.replace("Request[2]", "Request[3]"),
        SOURCE.replace("previous", "held"),
        SOURCE.replace("bus", "renamed"),
    ] {
        let checked = check_module(&parse_module(&source)?)?;
        let package = lower_module(&checked, empty_package("packets"), ResetBehavior::default())?;
        let block = CompiledBlock::compile(&package, "exchange")?;
        assert!(exchange::Simulation::new(&block, RegisterInit::AllZeros).is_err());
    }
    Ok(())
}
