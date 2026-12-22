// SPDX-License-Identifier: Apache-2.0

//! Distinguish feedback on a bus from feedback on one of its wires.

use xlsynth_pir::block_cycles::verify_block_wiring_cycles;
use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_builder::FunctionBatch;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::{BlockBuilder, BuilderError};

/// Check the public verifier independently of the builder.
fn check(ir: &str) -> Result<(), BuilderError> {
    let package = Parser::new(ir).parse_and_verify_package().unwrap();
    verify_block_wiring_cycles(package.get_top_block().unwrap(), &package)
}

#[test]
fn all_three_bit_feedback_maps_agree_with_value_propagation() {
    let mut child = BlockBuilder::new("mirror");
    let input = child.input_port("d", Type::Bits(3)).unwrap();
    let flipped = child.rev(input).unwrap();
    child.output_port("q", flipped).unwrap();
    let package = child.build_package("routing").unwrap();

    // Each input bit can come from any output bit or the independent seed.
    for map in 0usize..64 {
        let drivers = [map & 3, (map >> 2) & 3, map >> 4];
        let mut parent = BlockBuilder::new("parent");
        let instance = parent
            .instantiate("u", package.get_top_block().unwrap())
            .unwrap();
        let q = parent.instantiation_output(instance, "q").unwrap();
        let sources = [
            parent.bit_slice(q, 0, 1).unwrap(),
            parent.bit_slice(q, 1, 1).unwrap(),
            parent.bit_slice(q, 2, 1).unwrap(),
            parent.input_port("seed", Type::Bits(1)).unwrap(),
        ];
        let [lo, mid, hi] = drivers.map(|source| sources[source]);
        let data = parent.concat(&[hi, mid, lo]).unwrap();
        parent.instantiation_input(instance, "d", data).unwrap();

        // Propagate known values from the seed. A bit still unknown after
        // three rounds must depend on a cycle in this three-bit circuit.
        let mut known = [false; 3];
        for _ in 0..3 {
            known = drivers.map(|source| source == 3 || known[2 - source]);
        }
        let result = parent.build_in_package(&package);
        if known == [true; 3] {
            result.unwrap_or_else(|error| panic!("{drivers:?}: {error}"));
        } else {
            assert!(
                matches!(result, Err(BuilderError::CombinationalCycle { .. })),
                "{drivers:?}: {result:?}"
            );
        }
    }
}

#[test]
fn batch_refines_feedback_and_reuses_the_child_summary_after_a_failed_append() {
    let mut relay = BlockBuilder::new("relay");
    let d = relay.input_port("d", Type::Bits(2)).unwrap();
    relay.output_port("q", d).unwrap();
    let mut package = relay.build_package("routing").unwrap();
    let mut batch = FunctionBatch::new(&mut package).unwrap();

    // q = {q[0], seed}. Use a deferred wire so the check runs before sorting.
    let mut child = BlockBuilder::new("child");
    let seed = child.input_port("seed", Type::Bits(1)).unwrap();
    let bus = child.declare_wire(Type::Bits(2)).unwrap();
    let lo = child.bit_slice(bus, 0, 1).unwrap();
    let data = child.concat(&[lo, seed]).unwrap();
    let relay = child
        .instantiate("u", batch.package().get_block("relay").unwrap())
        .unwrap();
    child.instantiation_input(relay, "d", data).unwrap();
    let q = child.instantiation_output(relay, "q").unwrap();
    child.drive_wire(bus, q).unwrap();
    child.output_port("out", bus).unwrap();
    batch.append_block(child).unwrap();

    // Both bits depend on seed. Feeding either back is a real loop.
    let parent = |feedback: bool| {
        let mut parent = BlockBuilder::new("parent");
        let child = parent
            .instantiate("u", batch.package().get_block("child").unwrap())
            .unwrap();
        let out = parent.instantiation_output(child, "out").unwrap();
        let seed = if feedback {
            parent.bit_slice(out, 1, 1).unwrap()
        } else {
            parent.input_port("seed", Type::Bits(1)).unwrap()
        };
        parent.instantiation_input(child, "seed", seed).unwrap();
        parent.output_port("out", out).unwrap();
        parent
    };
    let cyclic = parent(true);
    let independent = parent(false);
    assert!(matches!(
        batch.append_block(cyclic),
        Err(BuilderError::CombinationalCycle { block, .. }) if block == "parent"
    ));
    batch.append_block(independent).unwrap();
}

#[test]
fn disjoint_feedback_cannot_hide_an_unobserved_cycle_on_another_instance() {
    let ir = r#"package separate
block low_bit(d: bits[2], q: bits[1]) {
  d: bits[2] = input_port(name=d, id=1)
  low: bits[1] = bit_slice(d, start=0, width=1, id=2)
  q: () = output_port(low, name=q, id=3)
}
top block parent(seed: bits[1]) {
  instantiation first(block=low_bit, kind=block)
  instantiation second(block=low_bit, kind=block)
  seed: bits[1] = input_port(name=seed, id=4)
  a: bits[1] = instantiation_output(instantiation=first, port_name=q, id=5)
  b: bits[1] = instantiation_output(instantiation=second, port_name=q, id=6)
  x: bits[2] = concat(a, seed, id=7)
  y: bits[2] = concat(seed, b, id=8)
  drive_x: () = instantiation_input(x, instantiation=first, port_name=d, id=9)
  drive_y: () = instantiation_input(y, instantiation=second, port_name=d, id=10)
}
"#;
    check(&ir.replace("concat(seed, b", "concat(b, seed")).unwrap();
    let BuilderError::CombinationalCycle { block, steps } = check(ir).unwrap_err() else {
        panic!("expected a combinational cycle");
    };
    assert_eq!(block, "parent");
    let instances: Vec<_> = steps
        .iter()
        .filter_map(|step| step.connection.as_ref().map(|edge| edge.instance.as_str()))
        .collect();
    assert_eq!(instances, ["second"]);
}

#[test]
fn extension_routes_only_the_sign_bit_but_a_gate_consumes_its_whole_input() {
    let ir = r#"package extension
block extend(d: bits[2], q: bits[4]) {
  d: bits[2] = input_port(name=d, id=1)
  routed: bits[2] = identity(d, id=2)
  wide: bits[4] = sign_ext(routed, new_bit_count=4, id=3)
  q: () = output_port(wide, name=q, id=4)
}
top block parent(seed: bits[1]) {
  instantiation u(block=extend, kind=block)
  seed: bits[1] = input_port(name=seed, id=5)
  value: bits[4] = instantiation_output(instantiation=u, port_name=q, id=6)
  feedback: bits[1] = bit_slice(value, start=3, width=1, id=7)
  data: bits[2] = concat(seed, feedback, id=8)
  drive: () = instantiation_input(data, instantiation=u, port_name=d, id=9)
}
"#;
    check(ir).unwrap();
    let sign_feedback = ir.replace("concat(seed, feedback", "concat(feedback, seed");
    check(&sign_feedback.replace("sign_ext", "zero_ext")).unwrap();
    for cyclic in [
        sign_feedback,
        ir.replace("start=3", "start=0"),
        ir.replace("identity(d", "not(d"),
    ] {
        assert!(
            matches!(check(&cyclic), Err(BuilderError::CombinationalCycle { .. })),
            "{cyclic}"
        );
    }
}

#[test]
fn slice_and_tuple_field_dependencies_compose_across_a_call() {
    let ir = r#"package fields
fn pair(a: bits[2] id=1, b: bits[2] id=2) -> (bits[2], bits[2]) {
  ret both: (bits[2], bits[2]) = tuple(a, b, id=3)
}
block pick(d: bits[2], q: bits[1]) {
  d: bits[2] = input_port(name=d, id=4)
  swapped: bits[2] = reverse(d, id=5)
  both: (bits[2], bits[2]) = invoke(d, swapped, to_apply=pair, id=6)
  selected: bits[2] = tuple_index(both, index=0, id=7)
  low: bits[1] = bit_slice(selected, start=0, width=1, id=8)
  q: () = output_port(low, name=q, id=9)
}
top block parent(seed: bits[1]) {
  instantiation u(block=pick, kind=block)
  seed: bits[1] = input_port(name=seed, id=10)
  feedback: bits[1] = instantiation_output(instantiation=u, port_name=q, id=11)
  data: bits[2] = concat(feedback, seed, id=12)
  drive: () = instantiation_input(data, instantiation=u, port_name=d, id=13)
}
"#;
    check(ir).unwrap();
    assert!(matches!(
        check(&ir.replace("index=0", "index=1")),
        Err(BuilderError::CombinationalCycle { .. })
    ));
}

#[test]
fn registered_and_opaque_paths_stop_feedback_but_a_modeled_extern_is_traced() {
    let ir = r#"package boundaries
block stage(clk: clock, d: bits[2], q: bits[2]) {
  reg state(bits[1])
  d: bits[2] = input_port(name=d, id=1)
  low: bits[1] = bit_slice(d, start=0, width=1, id=2)
  high: bits[1] = bit_slice(d, start=1, width=1, id=3)
  saved: bits[1] = register_read(register=state, id=4)
  update: () = register_write(high, register=state, id=5)
  data: bits[2] = concat(saved, low, id=6)
  q: () = output_port(data, name=q, id=7)
}
top block parent(clk: clock, seed: bits[1]) {
  instantiation u(block=stage, kind=behavioral_extern_block)
  seed: bits[1] = input_port(name=seed, id=8)
  value: bits[2] = instantiation_output(instantiation=u, port_name=q, id=9)
  feedback: bits[1] = bit_slice(value, start=1, width=1, id=10)
  data: bits[2] = concat(feedback, seed, id=11)
  drive: () = instantiation_input(data, instantiation=u, port_name=d, id=12)
}
"#;
    check(ir).unwrap();
    let cyclic = ir.replace("concat(saved, low", "concat(high, low");
    assert!(matches!(
        check(&cyclic),
        Err(BuilderError::CombinationalCycle { .. })
    ));
    let opaque = cyclic.replace(
        "block=stage, kind=behavioral_extern_block",
        "module_name=external, ports={d:input bits[2], q:output bits[2]}, kind=opaque_extern_block",
    );
    check(&opaque).unwrap();
}

#[test]
fn a_wide_contiguous_slice_requires_no_per_bit_expansion() {
    let ir = r#"package wide
block route(d: bits[1000000000], q: bits[500000000]) {
  d: bits[1000000000] = input_port(name=d, id=1)
  low: bits[500000000] = bit_slice(d, start=0, width=500000000, id=2)
  q: () = output_port(low, name=q, id=3)
}
top block parent(seed: bits[500000000]) {
  instantiation u(block=route, kind=block)
  seed: bits[500000000] = input_port(name=seed, id=4)
  feedback: bits[500000000] = instantiation_output(instantiation=u, port_name=q, id=5)
  data: bits[1000000000] = concat(feedback, seed, id=6)
  drive: () = instantiation_input(data, instantiation=u, port_name=d, id=7)
}
"#;
    check(ir).unwrap();
    // Selecting the high half closes a cycle across the entire bus.
    let shifted = ir.replace("start=0", "start=500000000");
    assert!(matches!(
        check(&shifted),
        Err(BuilderError::CombinationalCycle { .. })
    ));
}
