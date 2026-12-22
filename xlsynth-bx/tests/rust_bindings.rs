// SPDX-License-Identifier: Apache-2.0

//! Compile the golden bindings as a client would and compare with BX's own
//! packing and unpacking. A Rust-only round trip could hide a reversed layout.

use std::error::Error;

use xlsynth_bx::{
    ResetBehavior, check_module, emit_rust_struct, empty_package, lower_module, parse_module,
};
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_pir_compiler::block::{CompiledBlock, NativeTuple};
use xlsynth_pir_compiler_runtime::{Bool, SignedBitsInU8, UnsignedBitsInU8, UnsignedWideBits};

include!("fixtures/reply.golden.rs");

const SOURCE: &str = r#"
#[derive(ToBits, FromBits)]
pub struct Reply { valid: bool, tag: u3, delta: s5, payload: uN[67] }

pub block exchange(clk, bus: uN[152], lo: Reply, hi: Reply) -> (Reply, Reply, uN[152]) {
    (Reply::from_bits(bus[0+:uN[76]]), Reply::from_bits(bus[76+:uN[76]]),
     hi.to_bits() ++ lo.to_bits())
}
"#;

#[test]
fn tuple_ports_and_packed_lanes_agree_with_bx() -> Result<(), Box<dyn Error>> {
    let checked = check_module(&parse_module(SOURCE)?)?;
    let rust = emit_rust_struct(&checked.structs()[0])?;
    assert_eq!(
        format!("// SPDX-License-Identifier: Apache-2.0\n\n{rust}"),
        include_str!("fixtures/reply.golden.rs")
    );

    let lo = Reply {
        valid: Bool::new(true),
        tag: UnsignedBitsInU8::new(5),
        delta: SignedBitsInU8::new(-7),
        payload: UnsignedWideBits::from_limbs([u64::MAX, 7])?,
    };
    let hi = Reply {
        tag: UnsignedBitsInU8::new(2),
        delta: SignedBitsInU8::new(12),
        payload: UnsignedWideBits::from_limbs([3, 0])?,
        ..Default::default()
    };
    let package = lower_module(&checked, empty_package("packets"), ResetBehavior::default())?;
    let block = CompiledBlock::compile(&package, "exchange")?;
    let mut sim = block.new_continuation(RegisterInit::AllZeros)?;
    assert!(sim.output_tuple::<Reply>(0).is_err());

    // The two 76-bit lanes share a byte. Drive them in reverse order.
    let bus = sim.input_bits_mut(0)?;
    hi.write_lane(bus, 1)?;
    lo.write_lane(bus, 0)?;
    assert!(hi.write_lane(bus, 2).is_err());
    assert!(Reply::read_lane(&bus[1..], 0).is_err());
    sim.set_input_tuple(1, &lo)?;
    sim.set_input_tuple(2, &hi)?;
    sim.tick_native()?;

    assert_eq!(sim.output_tuple::<Reply>(0)?, &lo);
    assert_eq!(sim.output_tuple::<Reply>(1)?, &hi);
    let packed = sim.output_bits(2)?;
    assert_eq!(packed, sim.input_bits(0)?);
    assert_eq!(Reply::read_lane(packed, 0)?, lo);
    assert_eq!(Reply::read_lane(packed, 1)?, hi);
    // The existing IrValue path must see the same fields, including the
    // sign bit and all 67 bits of payload.
    assert_eq!(
        sim.output(0)?,
        IrValue::make_tuple(&[
            IrValue::bool(true),
            IrValue::make_ubits(3, 5)?,
            IrValue::make_sbits(5, -7)?,
            IrValue::from_bits(&IrBits::all_ones(67)),
        ])
    );

    // A changed tuple must invalidate an idle sample even when all
    // packed inputs are held, and vice versa.
    sim.tick_native()?;
    sim.set_input_tuple(1, &hi)?;
    sim.tick_native()?;
    assert_eq!(Reply::read_lane(sim.output_bits(2)?, 0)?, hi);
    hi.write_lane(sim.input_bits_mut(0)?, 0)?;
    sim.tick_native()?;
    assert_eq!(sim.output_tuple::<Reply>(0)?, &hi);
    Ok(())
}

#[test]
fn reject_mismatched_tuple_layouts() -> Result<(), Box<dyn Error>> {
    // Same native size, offsets and bit count as Reply, different field widths.
    let source = SOURCE.replace("tag: u3, delta: s5", "tag: u4, delta: s4");
    let checked = check_module(&parse_module(&source)?)?;
    let package = lower_module(&checked, empty_package("packets"), ResetBehavior::default())?;
    let block = CompiledBlock::compile(&package, "exchange")?;
    let mut sim = block.new_continuation(RegisterInit::AllZeros)?;
    assert!(sim.set_input_tuple(1, &Reply::default()).is_err());
    assert!(sim.input_bits_mut(1).is_err());
    assert!(sim.input_bits(3).is_err());
    sim.tick_native()?;
    assert!(sim.output_tuple::<Reply>(0).is_err());
    assert!(sim.output_bits(0).is_err());
    assert!(sim.output_bits(3).is_err());
    Ok(())
}

#[test]
fn reject_aggregate_fields_instead_of_erasing_their_shape() -> Result<(), Box<dyn Error>> {
    let checked = check_module(&parse_module("struct Pair { parts: (u4, u4) }")?)?;
    assert!(emit_rust_struct(&checked.structs()[0]).is_err());
    Ok(())
}
