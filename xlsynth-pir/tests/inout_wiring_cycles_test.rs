// SPDX-License-Identifier: Apache-2.0

//! Wiring refinement preserves the resolved-net source/sink policy while
//! checking ordinary dataflow in the same hierarchy.

use xlsynth_pir::BuilderError;
use xlsynth_pir::ir_builder::{verify_block_combinational_cycles, verify_block_wiring_cycles};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_verify::verify_package;

#[test]
fn resolved_feedback_is_permitted() {
    let source = r#"package resolved
 top block root() {
  ext_inout_net bus(bits[1])
  read: bits[1] = ext_inout_read(net=bus, id=1)
  one: bits[1] = literal(value=1, id=2)
  drive: () = ext_inout_drive(read, one, net=bus, id=3)
}"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let root = package.get_top_block().unwrap();
    verify_block_combinational_cycles(root, &package).unwrap();
    verify_block_wiring_cycles(root, &package).unwrap();
}

/// Combines selected ordinary feedback with a concatenated passive inout
/// binding so refinement inspects the mixed hierarchy.
fn mixed_feedback(start: usize) -> String {
    format!(
        r#"package mixed
block identity(d: bits[2], q: bits[2]) {{
  d: bits[2] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}}
block passive(io: bits[2]) {{
  ext_inout_net local(bits[2])
  io: () = ext_inout_port(name=io, net=local, id=3)
}}
top block root(seed: bits[1]) {{
  ext_inout_net bus(bits[2])
  instantiation u(block=identity, kind=block)
  instantiation pin(block=passive, kind=block)
  seed: bits[1] = input_port(name=seed, id=4)
  q: bits[2] = instantiation_output(instantiation=u, port_name=q, id=5)
  selected: bits[1] = bit_slice(q, start={start}, width=1, id=6)
  d: bits[2] = concat(selected, seed, id=7)
  bind: () = instantiation_input(d, instantiation=u, port_name=d, id=8)
  io: () = ext_instantiation_inout(instantiation=pin, port_name=io, net={{bus[0], bus[1]}}, id=9)
}}"#
    )
}

#[test]
fn sliced_inout_bindings_do_not_change_ordinary_cycle_refinement() {
    for (start, cyclic) in [(0, false), (1, true)] {
        let source = mixed_feedback(start);
        let package = Parser::new(&source).parse_package().unwrap();
        let root = package.get_top_block().unwrap();
        assert!(matches!(
            verify_block_combinational_cycles(root, &package),
            Err(BuilderError::CombinationalCycle { .. })
        ));
        assert_eq!(verify_block_wiring_cycles(root, &package).is_err(), cyclic);
        assert_eq!(verify_package(&package).is_err(), cyclic);
    }
}
