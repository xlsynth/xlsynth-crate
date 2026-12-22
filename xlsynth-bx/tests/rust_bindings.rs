// SPDX-License-Identifier: Apache-2.0

//! Compile the golden bindings as a client would and compare with BX's own
//! packing and unpacking. A Rust-only round trip could hide a reversed layout.

use std::error::Error;

use xlsynth_bx::{
    ResetBehavior, check_module, emit_rust_struct, empty_package, lower_module, parse_module,
};
use xlsynth_pir::block_eval::RegisterInit;
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_pir_compiler::block::CompiledBlock;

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

    let replies = [
        Reply {
            valid: true,
            tag: 5,
            delta: -7,
            payload: IrBits::all_ones(67),
        },
        Reply {
            valid: false,
            tag: 2,
            delta: 12,
            payload: IrBits::make_ubits(67, 3)?,
        },
    ];
    let bus = Reply::pack_lanes(&replies)?;
    let package = lower_module(&checked, empty_package("packets"), ResetBehavior::default())?;
    let block = CompiledBlock::compile(&package, "exchange")?;
    let mut sim = block.new_continuation(RegisterInit::AllZeros)?;
    sim.tick(&[
        IrValue::from_bits(&bus),
        replies[0].to_ir_value()?,
        replies[1].to_ir_value()?,
    ])?;
    let packed = sim.output(2)?.to_bits()?;
    assert_eq!(packed, bus);
    for (lane, reply) in replies.iter().enumerate() {
        assert_eq!(&Reply::from_ir_value(&sim.output(lane)?)?, reply);
        assert_eq!(&Reply::unpack_lane(&packed, lane)?, reply);
    }
    Ok(())
}

#[test]
fn reject_truncation_and_wrong_shapes() -> Result<(), Box<dyn Error>> {
    let mut reply = Reply {
        valid: true,
        tag: 8,
        delta: 0,
        payload: IrBits::zero(67),
    };
    assert!(reply.to_ir_value().is_err());
    reply.tag = 0;
    reply.delta = -17;
    assert!(reply.to_ir_value().is_err());
    reply.delta = 0;
    reply.payload = IrBits::zero(66);
    assert!(reply.to_ir_value().is_err());
    let wrong_width = IrValue::make_tuple(&[
        IrValue::bool(true),
        IrValue::make_ubits(4, 0)?,
        IrValue::make_sbits(5, 0)?,
        IrValue::from_bits(&reply.payload),
    ]);
    assert!(Reply::from_ir_value(&wrong_width).is_err());
    assert!(Reply::unpack_lane(&IrBits::zero(Reply::BIT_COUNT + 1), 0).is_err());
    assert!(Reply::unpack_lane(&IrBits::zero(Reply::BIT_COUNT), 1).is_err());
    Ok(())
}

#[test]
fn reject_aggregate_fields_instead_of_erasing_their_shape() -> Result<(), Box<dyn Error>> {
    let checked = check_module(&parse_module("struct Pair { parts: (u4, u4) }")?)?;
    assert!(emit_rust_struct(&checked.structs()[0]).is_err());
    Ok(())
}
