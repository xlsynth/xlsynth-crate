// SPDX-License-Identifier: Apache-2.0

mod support;

use xlsynth_codegen::{BlockCodegenError, BlockCodegenOptions, emit_system_verilog};
use xlsynth_pir::ir_parser::Parser;

// The seed crosses both instances on the low half, loops back to the
// high half of the left input and crosses both again with one inversion.
const ROUND_TRIP: &str = r#"package round_trip
block relay(d: bits[4], q: bits[4]) {
  d: bits[4] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}
top block parent(seed: bits[2], result: bits[4]) {
  instantiation left(block=relay, kind=block)
  instantiation right(block=relay, kind=block)
  seed: bits[2] = input_port(name=seed, id=3)
  a: bits[4] = instantiation_output(instantiation=left, port_name=q, id=4)
  b: bits[4] = instantiation_output(instantiation=right, port_name=q, id=5)
  feedback: bits[2] = bit_slice(b, start=0, width=2, id=6)
  from_right: bits[4] = concat(feedback, seed, id=7)
  left_drive: () = instantiation_input(from_right, instantiation=left, port_name=d, id=8)
  high: bits[2] = bit_slice(a, start=2, width=2, id=9)
  inverted: bits[2] = not(high, id=10)
  low: bits[2] = bit_slice(a, start=0, width=2, id=11)
  from_left: bits[4] = concat(inverted, low, id=12)
  right_drive: () = instantiation_input(from_left, instantiation=right, port_name=d, id=13)
  result: () = output_port(b, name=result, id=14)
}
"#;

#[test]
fn disjoint_bus_feedback_preserves_the_shared_module_and_both_instances() {
    let package = Parser::new(ROUND_TRIP).parse_and_verify_package().unwrap();
    let rtl = support::TestRtl::emit(&package, &BlockCodegenOptions::default());
    let hierarchy: Vec<_> = rtl
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("module ") || line.starts_with("relay "))
        .collect();
    assert_eq!(
        hierarchy,
        [
            "module relay(",
            "module parent(",
            "relay left (",
            "relay right ("
        ]
    );

    #[cfg(feature = "iverilog-tests")]
    for seed in 0..4 {
        use xlsynth_test_helpers::rtl_sim::{Bindings, LogicValue};

        let inputs = Bindings::from([("seed".into(), LogicValue::from_u64(2, seed))]);
        let outputs = rtl.evaluate(&inputs).unwrap();
        let expected = ((seed ^ 3) << 2) | seed;
        assert_eq!(outputs["result"], LogicValue::from_u64(4, expected));
    }
}

#[test]
fn closing_the_upper_lane_loop_prevents_emission() {
    let ir = ROUND_TRIP.replace("bit_slice(b, start=0", "bit_slice(b, start=2");
    let package = Parser::new(&ir).parse_and_verify_package().unwrap();
    assert!(matches!(
        emit_system_verilog(&package, &BlockCodegenOptions::default()),
        Err(BlockCodegenError::InvalidBlock(message))
            if message.contains("block `parent` contains a combinational cycle")
    ));
}
