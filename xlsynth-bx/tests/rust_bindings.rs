// SPDX-License-Identifier: Apache-2.0

//! Compile the generated bindings as a client would. Compare both sides
//! of the clock edge against the ordinary IrValue path.

use std::error::Error;
use xlsynth_bx::{
    ResetBehavior, check_module, emit_rust_bindings, empty_package, lower_module, parse_module,
};
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_pir_compiler::block::CompiledBlock;
use xlsynth_pir_compiler_runtime::{Bool, SignedBitsInU8, UnsignedBitsInU8, UnsignedWideBits};

mod exchange {
    include!("fixtures/exchange.golden.rs");
}

const SOURCE: &str = r#"
pub struct Request { tag: u3, delta: s5, payload: uN[67] }
pub struct Bus { valid: u2, requests: Request[2] }
pub struct Reply { selected: Request, previous: Bus }

impl Bus {
    fn selected(self) -> Request {
        self.requests[self.valid[1+:u1]]
    }
}

pub block exchange(clk, bus: Bus) -> Reply {
    reg previous: Bus = zero!();
    previous := bus;
    Reply { selected: bus.selected(), previous }
}
"#;

#[test]
fn drive_nested_requests_and_sample_the_selected_record() -> Result<(), Box<dyn Error>> {
    let checked = check_module(&parse_module(SOURCE)?)?;
    let rust = emit_rust_bindings(&checked, "exchange")?;
    assert_eq!(
        format!("// SPDX-License-Identifier: Apache-2.0\n\n{rust}"),
        include_str!("fixtures/exchange.golden.rs")
    );

    let package = lower_module(&checked, empty_package("packets"), ResetBehavior::default())?;
    let block = CompiledBlock::compile(&package, "exchange")?;
    let mut sim = exchange::Simulation::new(&block, RegisterInit::AllZeros)?;
    let mut reference = block.new_continuation(RegisterInit::AllZeros)?;
    assert!(sim.outputs().is_err());

    // The signed field and the wide payload leave padding in each request.
    let lo = exchange::Request {
        tag: UnsignedBitsInU8::new(5),
        delta: SignedBitsInU8::new(-7),
        payload: UnsignedWideBits::from_limbs([u64::MAX, 7])?,
    };
    let hi = exchange::Request {
        tag: UnsignedBitsInU8::new(2),
        delta: SignedBitsInU8::new(12),
        payload: UnsignedWideBits::from_limbs([3, 0])?,
    };
    let requests = IrValue::make_array(&[
        IrValue::make_tuple(&[
            IrValue::make_ubits(3, 5)?,
            IrValue::make_sbits(5, -7)?,
            IrValue::from_bits(&IrBits::all_ones(67)),
        ]),
        IrValue::make_tuple(&[
            IrValue::make_ubits(3, 2)?,
            IrValue::make_sbits(5, 12)?,
            IrValue::make_ubits(67, 3)?,
        ]),
    ])?;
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
        reference.tick(&[
            IrValue::bool(reset),
            IrValue::make_tuple(&[IrValue::make_ubits(2, mask)?, requests.clone()]),
        ])?;
        let reply = sim.outputs()?;
        assert_eq!(reply.selected, if mask == 3 { hi } else { lo });
        assert_eq!(
            reference.output(0)?,
            requests.get_element(usize::from(mask == 3))?
        );
        assert_eq!(reply.previous, previous);
        assert_eq!(
            reference.output(1)?.get_element(0)?.to_u64()?,
            previous.valid.raw_bits()
        );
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
