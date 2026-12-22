// SPDX-License-Identifier: Apache-2.0

//! Evaluate the explicit lowering through a consumer that schedules whole
//! nodes.

use std::collections::BTreeSet;

use xlsynth_pir::block_cycles::{
    block_output_dependencies, legalize_block_wiring, verify_block_combinational_cycles,
};
use xlsynth_pir::block2fn::{Block2FnOptions, block_package_to_fn};
use xlsynth_pir::ir::{NodePayload, Package, Type, Unop};
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_verify::verify_package;
use xlsynth_pir::{BValue, BlockBuilder, BuilderError, IrValue};

/// Connect a pass-through child's output back to its input via `wire`.
fn feedback(
    width: usize,
    seed_width: usize,
    wire: impl FnOnce(&mut BlockBuilder, BValue, BValue) -> BValue,
) -> Package {
    let mut leaf = BlockBuilder::new("leaf");
    let d = leaf.input_port("d", Type::Bits(width)).unwrap();
    leaf.output_port("q", d).unwrap();
    let mut package = leaf.build_package("feedback").unwrap();
    let mut root = BlockBuilder::new("root");
    let seed = root.input_port("seed", Type::Bits(seed_width)).unwrap();
    let instance = root
        .instantiate("u", package.get_block("leaf").unwrap())
        .unwrap();
    let q = root.instantiation_output(instance, "q").unwrap();
    let d = wire(&mut root, q, seed);
    root.instantiation_input(instance, "d", d).unwrap();
    root.output_port("result", q).unwrap();
    root.build_into_package(&mut package).unwrap();
    package.set_top_block("root").unwrap();
    package
}

/// Exercise every input of a small legalized circuit against its truth table.
fn check_outputs(package: &Package, output_width: usize, expected: &[u64]) {
    let f = block_package_to_fn(package, &Block2FnOptions::default()).unwrap();
    for (seed, &output) in expected.iter().enumerate() {
        let input = IrValue::make_ubits(expected.len().ilog2() as usize, seed as u64).unwrap();
        let FnEvalResult::Success(result) = eval_fn(&f, &[input]) else {
            panic!("evaluation failed for seed {seed}");
        };
        assert_eq!(
            result.value,
            IrValue::make_ubits(output_width, output).unwrap()
        );
    }
}

#[test]
fn repeated_overlapping_slices_become_an_explicit_dag_in_a_copy() {
    // q = {q[2:0], seed}, so all four bits are seed.
    let package = feedback(4, 1, |root, q, seed| {
        let low = root.bit_slice(q, 0, 3).unwrap();
        root.concat(&[low, seed]).unwrap()
    });
    let original = package.to_string();
    let root = package.get_top_block().unwrap();
    let cycle = verify_block_combinational_cycles(root, &package).unwrap_err();
    assert!(matches!(cycle, BuilderError::CombinationalCycle { .. }));
    assert_eq!(block_output_dependencies(&package, "root"), Err(cycle));
    assert!(block_package_to_fn(&package, &Block2FnOptions::default()).is_err());
    let flat = legalize_block_wiring(&package, "root").unwrap();
    assert_eq!(package.to_string(), original);
    verify_package(&flat).unwrap();
    assert!(flat.get_top_block().unwrap().instantiations.is_empty());
    verify_block_combinational_cycles(flat.get_top_block().unwrap(), &flat).unwrap();
    let dependencies = block_output_dependencies(&flat, "root").unwrap();
    assert_eq!(
        dependencies["root"]["result"],
        BTreeSet::from(["seed".into()])
    );
    check_outputs(&flat, 4, &[0, 15]);
}

#[test]
fn projection_through_reverse_keeps_the_gate_whole() {
    // q = {~reverse(seed), seed}
    let package = feedback(4, 2, |root, q, seed| {
        let reversed = root.rev(q).unwrap();
        let high = root.bit_slice(reversed, 2, 2).unwrap();
        let inverted = root.not(high).unwrap();
        root.concat(&[inverted, seed]).unwrap()
    });
    let flat = legalize_block_wiring(&package, "root").unwrap();
    let gates: Vec<_> = flat
        .get_top_block()
        .unwrap()
        .nodes
        .iter()
        .filter_map(|node| {
            matches!(node.payload, NodePayload::Unop(Unop::Not, _)).then_some(&node.ty)
        })
        .collect();
    assert_eq!(gates, [&Type::Bits(2)]);
    check_outputs(&flat, 4, &[12, 5, 10, 3]);
}

#[test]
fn projection_across_an_extension_boundary_uses_the_right_fill_bit() {
    for signed in [false, true] {
        let package = feedback(4, 2, |root, q, seed| {
            let extended = if signed {
                root.sign_extend(q, 6).unwrap()
            } else {
                root.zero_extend(q, 6).unwrap()
            };
            let low = root.bit_slice(extended, 3, 2).unwrap();
            root.concat(&[seed, low]).unwrap()
        });
        let flat = legalize_block_wiring(&package, "root").unwrap();
        let expected = if signed {
            [0, 4, 11, 15]
        } else {
            [0, 4, 9, 13]
        };
        check_outputs(&flat, 4, &expected);
    }
}

#[test]
fn projection_crosses_an_invoke_and_a_tuple_field() {
    let source = r#"package feedback
fn pair(x: bits[4] id=1) -> (bits[4], bits[4]) {
  inverse: bits[4] = not(x, id=2)
  ret both: (bits[4], bits[4]) = tuple(inverse, x, id=3)
}
block leaf(d: bits[4], q: (bits[4], bits[4])) {
  d: bits[4] = input_port(name=d, id=4)
  p: (bits[4], bits[4]) = invoke(d, to_apply=pair, id=5)
  q: () = output_port(p, name=q, id=6)
}
top block root(seed: bits[2], result: bits[4]) {
  instantiation u(block=leaf, kind=block)
  seed: bits[2] = input_port(name=seed, id=7)
  p: (bits[4], bits[4]) = instantiation_output(instantiation=u, port_name=q, id=8)
  q: bits[4] = tuple_index(p, index=1, id=9)
  low: bits[2] = bit_slice(q, start=0, width=2, id=10)
  d: bits[4] = concat(low, seed, id=11)
  drive: () = instantiation_input(d, instantiation=u, port_name=d, id=12)
  result: () = output_port(q, name=result, id=13)
}"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let flat = legalize_block_wiring(&package, "root").unwrap();
    check_outputs(&flat, 4, &[0, 5, 10, 15]);

    // Selecting the upper half instead would feed it directly back into itself.
    let cycle = source.replace("start=0", "start=2");
    let package = Parser::new(&cycle).parse_and_verify_package().unwrap();
    assert!(legalize_block_wiring(&package, "root").is_err());
}

#[test]
fn wide_ranges_are_not_split_per_bit() {
    const HALF: usize = 65_536;
    let package = feedback(2 * HALF, HALF, |root, q, seed| {
        let low = root.bit_slice(q, 0, HALF).unwrap();
        root.concat(&[low, seed]).unwrap()
    });
    let flat = legalize_block_wiring(&package, "root").unwrap();
    assert!(flat.get_top_block().unwrap().nodes.len() < 20);
}

#[test]
fn extension_padding_and_empty_slices_need_no_source_data() {
    let package = feedback(4, 2, |root, q, seed| {
        let extended = root.zero_extend(q, 6).unwrap();
        let padding = root.bit_slice(extended, 4, 2).unwrap();
        let empty = root.bit_slice(q, 0, 0).unwrap();
        root.concat(&[padding, empty, seed]).unwrap()
    });
    let flat = legalize_block_wiring(&package, "root").unwrap();
    check_outputs(&flat, 4, &[0, 1, 2, 3]);
}

#[test]
fn pass_through_outputs_can_feed_other_inputs_of_the_same_instance() {
    // The first output is substituted before the second. Keep its reference
    // valid while resolving the second output's driver.
    let mut leaf = BlockBuilder::new("leaf");
    let a = leaf.input_port("a", Type::Bits(4)).unwrap();
    let b = leaf.input_port("b", Type::Bits(4)).unwrap();
    leaf.output_port("x", a).unwrap();
    leaf.output_port("y", b).unwrap();
    let mut package = leaf.build_package("aliases").unwrap();
    let mut root = BlockBuilder::new("root");
    let seed = root.input_port("seed", Type::Bits(2)).unwrap();
    let instance = root
        .instantiate("u", package.get_block("leaf").unwrap())
        .unwrap();
    let x = root.instantiation_output(instance, "x").unwrap();
    let y = root.instantiation_output(instance, "y").unwrap();
    root.instantiation_input(instance, "b", x).unwrap();
    let low = root.bit_slice(y, 0, 2).unwrap();
    let d = root.concat(&[low, seed]).unwrap();
    root.instantiation_input(instance, "a", d).unwrap();
    root.output_port("result", y).unwrap();
    root.build_into_package(&mut package).unwrap();

    let flat = legalize_block_wiring(&package, "root").unwrap();
    check_outputs(&flat, 4, &[0, 5, 10, 15]);
}
