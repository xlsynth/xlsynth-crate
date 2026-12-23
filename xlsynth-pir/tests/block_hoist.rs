// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit, test_fixtures};
use xlsynth_pir::block_hoist::{HoistSpec, LogicDirection, PortBinding, hoist_paths};
use xlsynth_pir::instance_path::ScopedInstancePath;
use xlsynth_pir::ir::{IrFormat, Type};
use xlsynth_pir::ir_parser::Parser;

fn hoist(
    path: &str,
    emit_block: Option<&str>,
    external: &[&str],
    hoisted: &[(&str, &str)],
) -> HoistSpec {
    HoistSpec {
        target: ScopedInstancePath {
            scope: None,
            path: path.split('.').map(str::to_owned).collect(),
        },
        emit_block: emit_block.map(str::to_owned),
        ports: external
            .iter()
            .map(|&pin| (pin.to_owned(), PortBinding::External))
            .chain(
                hoisted
                    .iter()
                    .map(|&(pin, name)| (pin.to_owned(), PortBinding::Hoisted(name.to_owned()))),
            )
            .collect(),
    }
}

#[test]
fn direct_hoist_preserves_feedback_and_fanout() {
    let source = test_fixtures::SIBLING_STATE
        .replace(
            "left(block=leaf,",
            "left(block=leaf, source_name=lane, source_replica_index=[0],",
        )
        .replace(
            "right(block=leaf,",
            "right(block=leaf, source_name=lane, source_replica_index=[1],",
        );
    let package = Parser::new(&source).parse_and_validate_package().unwrap();
    let before = package.to_string();
    let spec = hoist("lane", None, &["d", "out"], &[]);
    let (modules, manifest) = hoist_paths(&package, "pair", "pair_logic", &[spec]).unwrap();
    let logic = &modules["pair_logic"];
    let pair = &manifest.modules["pair_logic"];
    assert_eq!(package.to_string(), before);
    assert_eq!(logic.members.len(), 1);
    assert_eq!(pair.instances.len(), 2);
    let block = logic.get_top_block().unwrap();
    assert!(block.instantiations.is_empty());
    assert!(pair.logic_ports.is_empty());
    assert_eq!(block.ports.len(), 1); // Only the clock remains.
    for (i, original) in ["x", "y"].iter().enumerate() {
        let source = &pair.instances[i].wiring.connections["out"];
        assert_eq!(*source, pair.instances[1 - i].wiring.connections["d"]);
        assert_eq!(*source, pair.output_drivers[*original]);
    }
}

#[test]
fn gathered_inputs_reach_both_original_and_hoisted_outputs() {
    let package = Parser::new(
        r#"package broadcast
block leaf(d: bits[8], q: bits[8]) {
  d: bits[8] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}
block sink(d: bits[8]) {
  d: bits[8] = input_port(name=d, id=12)
}
top block parent(x: bits[8], result: bits[8], first: bits[8]) {
  instantiation tap(block=sink, source_name=tap, kind=block)
  instantiation a(block=leaf, source_name=lane, source_replica_index=[0], kind=block)
  instantiation b(block=leaf, source_name=lane, source_replica_index=[1], kind=block)
  x: bits[8] = input_port(name=x, id=3)
  shared: bits[8] = not(x, id=4)
  send_a: () = instantiation_input(shared, instantiation=a, port_name=d, id=5)
  send_b: () = instantiation_input(shared, instantiation=b, port_name=d, id=6)
  qa: bits[8] = instantiation_output(instantiation=a, port_name=q, id=7)
  qb: bits[8] = instantiation_output(instantiation=b, port_name=q, id=8)
  sum: bits[8] = add(qa, qb, id=9)
  result: () = output_port(sum, name=result, id=10)
  first: () = output_port(qa, name=first, id=11)
  forward: () = instantiation_input(qa, instantiation=tap, port_name=d, id=13)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let pins = &[("d", "broadcast"), ("q", "results")];
    let hoists = [
        hoist("lane", None, &[], pins),
        hoist("tap", None, &[], &[("d", "to_tap")]),
    ];
    let (modules, manifest) = hoist_paths(&package, "parent", "core", &hoists).unwrap();
    let logic = &manifest.modules["core"];
    let tap = &logic.instances[0].wiring.connections;
    let a = &logic.instances[1].wiring.connections;
    let b = &logic.instances[2].wiring.connections;
    assert_eq!(a["d"].port, "broadcast");
    assert_eq!(a["q"].port, "results");
    assert_eq!(a["d"], b["d"]);
    assert!(a["d"].indices.is_empty());
    assert!(logic.output_drivers.is_empty());
    assert_eq!(tap["d"].port, "to_tap");
    assert_eq!(a["q"].indices, [0]);
    assert_eq!(b["q"].indices, [1]);
    assert_eq!(a["q"].port, b["q"].port);
    let top = modules["core"].get_top_block().unwrap();
    let evaluator = BlockEvaluator::prepare(&modules["core"], "core").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let byte = |n| IrValue::make_ubits(8, n).unwrap();
    let results = IrValue::make_array(&[byte(4), byte(5)]).unwrap();
    let outputs = evaluator.step(&state, &[byte(1), results]).unwrap().outputs;
    let values = top
        .output_ports()
        .map(|p| top.port_name(p))
        .zip(outputs)
        .collect::<BTreeMap<_, _>>();
    assert_eq!(values["broadcast"], byte(254));
    assert_eq!(values["result"], byte(9));
    assert_eq!(values["first"], byte(4));
    assert_eq!(values["to_tap"], byte(4));
}

#[test]
fn multiple_sites_can_only_share_a_port_for_the_same_driver() {
    let source = r#"package aliases
block sink(d: bits[8]) {
  d: bits[8] = input_port(name=d, id=1)
}
top block parent() {
  instantiation a(block=sink, source_name=lane, source_replica_index=[0], kind=block)
  instantiation b(block=sink, source_name=lane, source_replica_index=[1], kind=block)
  instantiation c(block=sink, source_name=lane, source_replica_index=[2], kind=block)
  instantiation tap(block=sink, source_name=tap, kind=block)
  one: bits[8] = literal(value=1, id=2)
  two: bits[8] = literal(value=2, id=3)
  da: () = instantiation_input(one, instantiation=a, port_name=d, id=4)
  db: () = instantiation_input(one, instantiation=b, port_name=d, id=5)
  dc: () = instantiation_input(one, instantiation=c, port_name=d, id=6)
  dt: () = instantiation_input(one, instantiation=tap, port_name=d, id=7)
}
"#;
    let run = |text: &str, specs: &[HoistSpec]| {
        let package = Parser::new(text).parse_and_validate_package().unwrap();
        hoist_paths(&package, "parent", "core", specs)
    };
    let shared = &[("d", "shared")];
    let grouped = [
        hoist("lane", None, &[], shared),
        hoist("tap", None, &[], shared),
    ];
    let (_, manifest) = run(source, &grouped).unwrap();
    let logic = &manifest.modules["core"];
    assert_eq!(logic.logic_ports.len(), 1);
    assert!(logic.logic_ports.contains("shared"));
    for instance in &logic.instances {
        assert_eq!(instance.wiring.connections["d"].port, "shared");
        assert!(instance.wiring.connections["d"].indices.is_empty());
    }
    let split = [
        hoist("lane", None, &[], shared),
        hoist("tap", None, &[], &[("d", "other")]),
    ];
    let err = run(source, &split).unwrap_err().to_string();
    assert!(err.contains("conflicting port names"), "{err}");
    for (site, reason) in [("tap", "different drivers"), ("c", "cannot gather")] {
        let source = source.replace(
            &format!("one, instantiation={site},"),
            &format!("two, instantiation={site},"),
        );
        let err = run(&source, &grouped).unwrap_err().to_string();
        assert!(err.contains(reason), "{err}");
    }
}

#[test]
fn forwarded_result_can_feed_both_helper_and_parent_logic() {
    let package = Parser::new(
        r#"package nested
block leaf(d: bits[8], q: bits[8]) {
  d: bits[8] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}
block helper(x: bits[8], y: bits[8], z: bits[8]) {
  instantiation unit(block=leaf, source_name=unit, kind=block)
  x: bits[8] = input_port(name=x, id=3)
  twice: bits[8] = add(x, x, id=4)
  send: () = instantiation_input(twice, instantiation=unit, port_name=d, id=5)
  q: bits[8] = instantiation_output(instantiation=unit, port_name=q, id=6)
  y: () = output_port(q, name=y, id=7)
  sum: bits[8] = add(q, x, id=8)
  z: () = output_port(sum, name=z, id=9)
}
top block parent(x: bits[8], value: bits[8]) {
  instantiation child(block=helper, source_name=child, kind=block)
  x: bits[8] = input_port(name=x, id=10)
  send: () = instantiation_input(x, instantiation=child, port_name=x, id=11)
  a: bits[8] = instantiation_output(instantiation=child, port_name=y, id=12)
  b: bits[8] = instantiation_output(instantiation=child, port_name=z, id=13)
  sum: bits[8] = add(a, b, id=14)
  value: () = output_port(sum, name=value, id=15)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    // The forwarded output also feeds adders in both retained blocks.
    let external = hoist("child.unit", None, &["q"], &[("d", "doubled")]);
    let err = hoist_paths(&package, "parent", "core", &[external]).unwrap_err();
    assert!(err.to_string().contains("external"), "{err}");

    let spec = hoist(
        "child.unit",
        None,
        &[],
        &[("d", "doubled"), ("q", "received")],
    );
    let (modules, manifest) = hoist_paths(&package, "parent", "core", &[spec]).unwrap();
    let logic = &modules["core"];
    assert!(
        logic
            .get_block("core__helper")
            .unwrap()
            .get_output_port("y")
            .is_some()
    );
    assert!(manifest.modules["core"].output_drivers.is_empty());
    let evaluator = BlockEvaluator::prepare(logic, "core").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let value = |v| IrValue::make_ubits(8, v).unwrap();
    // q feeds both adders. The helper still computes the child's input.
    let outputs = evaluator
        .step(&state, &[value(2), value(5)])
        .unwrap()
        .outputs;
    assert_eq!(outputs, [value(12), value(4)]);
}

#[test]
fn direct_reset_still_disables_local_assertions() {
    for check in [
        "",
        r#"tok: token = after_all(id=5)
  check: token = assert(tok, valid, message="invalid", id=6)"#,
    ] {
        let ir = format!(
            r#"package checks
block leaf(clk: clock, rst: bits[1]) {{
  rst: bits[1] = input_port(name=rst, id=1)
}}
top block parent(clk: clock, rst: bits[1], valid: bits[1]) {{
  #![reset(port="rst", asynchronous=true, active_low=true)]
  instantiation child(block=leaf, source_name=child, kind=block)
  instantiation sibling(block=leaf, source_name=sibling, kind=block)
  rst: bits[1] = input_port(name=rst, id=2)
  valid: bits[1] = input_port(name=valid, id=3)
  drive: () = instantiation_input(rst, instantiation=child, port_name=rst, id=4)
  copy: bits[1] = identity(rst, id=7)
  other: () = instantiation_input(copy, instantiation=sibling, port_name=rst, id=8)
  {check}
}}"#
        );
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        let run = |specs: &[HoistSpec]| hoist_paths(&package, "parent", "core", specs);
        let specs = ["child", "sibling"].map(|path| hoist(path, None, &["rst"], &[]));
        let (modules, manifest) = run(&specs).unwrap();
        for child in &manifest.modules["core"].instances {
            assert_eq!(child.wiring.connections["rst"].port, "rst");
        }
        let block = modules["core"].get_top_block().unwrap();
        assert_eq!(block.output_ports().count(), 0);
        assert_eq!(block.get_input_port("rst").is_some(), !check.is_empty());
        if check.is_empty() {
            assert!(block.reset.is_none());
        } else {
            let reset = block.reset.as_ref().unwrap();
            assert!(reset.asynchronous && reset.active_low);
            assert_eq!(block.port_name(reset.port), "rst");
        }

        // Identity leaves both sinks on the same net.
        let mixed = [
            hoist("child", None, &["rst"], &[]),
            hoist("sibling", None, &[], &[("rst", "reset_out")]),
        ];
        let err = run(&mixed).unwrap_err();
        assert!(err.to_string().contains("external"), "{err}");
        let shared =
            ["child", "sibling"].map(|path| hoist(path, None, &[], &[("rst", "reset_out")]));
        let (modules, manifest) = run(&shared).unwrap();
        let block = modules["core"].get_top_block().unwrap();
        assert_eq!(block.output_ports().count(), 1);
        assert!(block.get_output_port("reset_out").is_some());
        for child in &manifest.modules["core"].instances {
            assert_eq!(child.wiring.connections["rst"].port, "reset_out");
        }
    }
}

const ARITHMETIC: &str = r#"package nested

block accumulator(leaf_clk: clock, rst: bits[1], d: bits[8], q: bits[8], unused: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg state(bits[8], reset_value=0)
  rst: bits[1] = input_port(name=rst, id=1)
  d: bits[8] = input_port(name=d, id=2)
  prev: bits[8] = register_read(register=state, id=3)
  sum: bits[8] = add(d, prev, id=4)
  wr: () = register_write(sum, register=state, reset=rst, id=5)
  q: () = output_port(prev, name=q, id=6)
  unused: () = output_port(sum, name=unused, id=7)
}

block stage_unit(ck: clock, rst_n: bits[1], data: bits[8], result: bits[8]) {
  instantiation acc(block=accumulator, source_name=accumulate, kind=block)
  rst_n: bits[1] = input_port(name=rst_n, id=8)
  data: bits[8] = input_port(name=data, id=9)
  reset: bits[1] = not(rst_n, id=10)
  drive_rst: () = instantiation_input(reset, instantiation=acc, port_name=rst, id=11)
  drive_d: () = instantiation_input(data, instantiation=acc, port_name=d, id=12)
  q: bits[8] = instantiation_output(instantiation=acc, port_name=q, id=13)
  spare: bits[8] = instantiation_output(instantiation=acc, port_name=unused, id=14)
  result: () = output_port(q, name=result, id=15)
}

top block pair(clk: clock, rst_n: bits[1], a__acc__q: bits[8], b_in: bits[8], x: bits[8], y: bits[8]) {
  instantiation a(block=stage_unit, source_name=first, kind=block)
  instantiation b(block=stage_unit, source_name=second, kind=block)
  rst_n: bits[1] = input_port(name=rst_n, id=16)
  a__acc__q: bits[8] = input_port(name=a__acc__q, id=17)
  b_in: bits[8] = input_port(name=b_in, id=18)
  r0: () = instantiation_input(rst_n, instantiation=a, port_name=rst_n, id=19)
  r1: () = instantiation_input(rst_n, instantiation=b, port_name=rst_n, id=20)
  d0: () = instantiation_input(a__acc__q, instantiation=a, port_name=data, id=21)
  d1: () = instantiation_input(b_in, instantiation=b, port_name=data, id=22)
  q0: bits[8] = instantiation_output(instantiation=a, port_name=result, id=23)
  q1: bits[8] = instantiation_output(instantiation=b, port_name=result, id=24)
  x: () = output_port(q0, name=x, id=25)
  y: () = output_port(q1, name=y, id=26)
}
"#;

const ACC_PORTS: &[(&str, &str)] = &[("rst", "clear"), ("unused", "next_value")];

fn stage_hoist(path: &str, emit_block: Option<&str>) -> HoistSpec {
    hoist(path, emit_block, &["rst_n", "data", "result"], &[])
}

fn acc_hoist(path: &str, emit_block: Option<&str>) -> HoistSpec {
    hoist(path, emit_block, &["d", "q"], ACC_PORTS)
}

#[test]
fn independent_paths_require_separate_hoists_even_with_all_pins_external() {
    let source = ARITHMETIC.replace("not(rst_n,", "identity(rst_n,");
    let package = Parser::new(&source).parse_and_validate_package().unwrap();
    let external = |path| hoist(path, None, &["rst", "d", "q", "unused"], &[]);
    // An overlapping, narrower request cannot disambiguate the broad one.
    for requests in [
        vec![external("accumulate")],
        vec![external("first.accumulate"), external("accumulate")],
    ] {
        let err = hoist_paths(&package, "pair", "core", &requests)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("first.accumulate")
                && err.contains("second.accumulate")
                && err.contains("separate hoists"),
            "{err}"
        );
    }
    let split = [external("first.accumulate"), external("second.accumulate")];
    let (_, manifest) = hoist_paths(&package, "pair", "core", &split).unwrap();
    assert_eq!(manifest.modules["core"].instances.len(), 2);
}

#[test]
fn repeated_child_forwards_clock_derived_reset_unused_output_and_unique_data() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let hoists = [
        hoist(
            "first.accumulate",
            Some("adder"),
            &["d", "q"],
            &[("rst", "clear_a"), ("unused", "next_a")],
        ),
        hoist(
            "second.accumulate",
            Some("adder"),
            &["d", "q"],
            &[("rst", "clear_b"), ("unused", "next_b")],
        ),
    ];
    let (modules, manifest) = hoist_paths(&package, "pair", "core", &hoists).unwrap();
    let (again, replay) = hoist_paths(&package, "pair", "core", &hoists).unwrap();
    let logic = &modules["core"];
    let text = logic.to_string();
    assert_eq!(again["core"].to_string(), text);
    assert_eq!(manifest, replay);
    assert_eq!(
        Parser::new(&text)
            .parse_and_validate_package()
            .unwrap()
            .to_string(),
        text
    );
    xlsynth::IrPackage::parse_ir(&logic.emit_ir(IrFormat::XLS_COMPATIBLE).unwrap(), None).unwrap();
    assert_eq!(logic.members.len(), 2);
    assert!(
        logic
            .get_block("core__stage_unit")
            .unwrap()
            .instantiations
            .is_empty()
    );
    let ports = &manifest.models["accumulator"].ports;
    assert_eq!(ports["rst"].direction, LogicDirection::Input);
    assert_eq!(ports["rst"].ty, Type::Bits(1));
    assert_eq!(ports["q"].direction, LogicDirection::Output);
    assert_eq!(ports["q"].ty, Type::Bits(8));
    let pair = &manifest.modules["core"];
    let [a, b] = pair.instances.as_slice() else {
        panic!("expected two instances")
    };
    let (a, b) = (&a.wiring, &b.wiring);
    for (record, parent) in [(a, "a"), (b, "b")] {
        assert_eq!(record.path, [parent, "acc"]);
        assert_eq!(
            record.clock,
            BTreeMap::from([("leaf_clk".into(), "clk".into())])
        );
        assert_eq!(record.connections.len(), 4);
    }
    assert_eq!(a.connections["rst"].port, "clear_a");
    assert_eq!(b.connections["rst"].port, "clear_b");
    assert_eq!(a.connections["unused"].port, "next_a");
    assert_eq!(b.connections["unused"].port, "next_b");
    assert_eq!(a.connections["q"].port, "a__acc__q__1");
    assert_eq!(a.connections["d"].port, "a__acc__q");
    assert_eq!(b.connections["d"].port, "b_in");
    assert_eq!(pair.output_drivers["x"], a.connections["q"]);
    assert_eq!(pair.output_drivers["y"], b.connections["q"]);
    for net in [
        "a__acc__q",
        "b_in",
        &a.connections["q"].port,
        &b.connections["q"].port,
    ] {
        assert!(!pair.logic_ports.contains(net));
    }
    let unit = logic.get_block("core__stage_unit").unwrap();
    assert!(unit.get_input_port("data").is_none());
    assert!(unit.get_output_port("result").is_none());
    let block = logic.get_top_block().unwrap();
    let evaluator = BlockEvaluator::prepare(logic, "core").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    assert!(state.values().is_empty());
    for rst_n in [0, 1] {
        let drives = BTreeMap::from([
            ("rst_n", rst_n),
            (&a.connections["unused"].port, 99),
            (&b.connections["unused"].port, 88),
        ]);
        let inputs = block
            .input_ports()
            .map(|p| {
                IrValue::make_ubits(block.port_type(p).bit_count(), drives[block.port_name(p)])
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let outputs = evaluator.step(&state, &inputs).unwrap().outputs;
        let values = block
            .output_ports()
            .map(|p| block.port_name(p))
            .zip(outputs)
            .collect::<BTreeMap<_, _>>();
        assert_eq!(values.len(), 2);
        for record in [a, b] {
            assert_eq!(
                values[record.connections["rst"].port.as_str()],
                IrValue::make_ubits(1, 1 - rst_n).unwrap()
            );
        }
    }
}

#[test]
fn shared_drivers_follow_formals_but_preserve_independent_hardware() {
    let package = Parser::new(
        r#"package sums
block add_three(sample: bits[8], offset: bits[8], previous: bits[8], result: bits[8]) {
  sample: bits[8] = input_port(name=sample, id=1)
  offset: bits[8] = input_port(name=offset, id=2)
  previous: bits[8] = input_port(name=previous, id=3)
  partial: bits[8] = add(sample, offset, id=4)
  total: bits[8] = add(partial, previous, id=5)
  result: () = output_port(total, name=result, id=6)
}
block add_pair(clk: clock, value: bits[8], x: bits[8], y: bits[8], combined: bits[8]) {
  reg r0(bits[8])
  reg r1(bits[8])
  instantiation alpha(block=add_three, source_name=alpha, kind=block)
  instantiation beta(block=add_three, source_name=beta, kind=block)
  value: bits[8] = input_port(name=value, id=7)
  x: bits[8] = input_port(name=x, id=8)
  y: bits[8] = input_port(name=y, id=9)
  w0: () = register_write(value, register=r0, id=10)
  w1: () = register_write(value, register=r1, id=11)
  p0: bits[8] = register_read(register=r0, id=12)
  p1: bits[8] = register_read(register=r1, id=13)
  a0: () = instantiation_input(value, instantiation=alpha, port_name=sample, id=14)
  copied: bits[8] = identity(value, id=15)
  a1: () = instantiation_input(copied, instantiation=beta, port_name=sample, id=16)
  unit: (()) = tuple(a1, id=17)
  b0: () = instantiation_input(x, instantiation=alpha, port_name=offset, id=18)
  b1: () = instantiation_input(y, instantiation=beta, port_name=offset, id=19)
  c0: () = instantiation_input(p0, instantiation=alpha, port_name=previous, id=20)
  c1: () = instantiation_input(p1, instantiation=beta, port_name=previous, id=21)
  t0: bits[8] = instantiation_output(instantiation=alpha, port_name=result, id=22)
  t1: bits[8] = instantiation_output(instantiation=beta, port_name=result, id=23)
  pair_sum: bits[8] = add(t0, t1, id=24)
  combined: () = output_port(pair_sum, name=combined, id=25)
}
top block reduction(clk: clock, p: bits[8], q: bits[8], a: bits[8], b: bits[8], c: bits[8], sum: bits[8]) {
  instantiation start(block=add_pair, source_name=pair, source_replica_index=[0], kind=block)
  instantiation middle(block=add_pair, source_name=pair, source_replica_index=[1], kind=block)
  instantiation finish(block=add_pair, source_name=pair, source_replica_index=[2], kind=block)
  p: bits[8] = input_port(name=p, id=26)
  q: bits[8] = input_port(name=q, id=27)
  a: bits[8] = input_port(name=a, id=28)
  b: bits[8] = input_port(name=b, id=29)
  c: bits[8] = input_port(name=c, id=30)
  v0: () = instantiation_input(p, instantiation=start, port_name=value, id=31)
  v1: () = instantiation_input(q, instantiation=middle, port_name=value, id=32)
  v2: () = instantiation_input(p, instantiation=finish, port_name=value, id=33)
  x0: () = instantiation_input(a, instantiation=start, port_name=x, id=34)
  y0: () = instantiation_input(a, instantiation=start, port_name=y, id=35)
  x1: () = instantiation_input(a, instantiation=middle, port_name=x, id=36)
  y1: () = instantiation_input(b, instantiation=middle, port_name=y, id=37)
  x2: () = instantiation_input(b, instantiation=finish, port_name=x, id=38)
  y2: () = instantiation_input(c, instantiation=finish, port_name=y, id=39)
  s0: bits[8] = instantiation_output(instantiation=start, port_name=combined, id=40)
  s1: bits[8] = instantiation_output(instantiation=middle, port_name=combined, id=41)
  s2: bits[8] = instantiation_output(instantiation=finish, port_name=combined, id=42)
  first_sum: bits[8] = add(s0, s1, id=43)
  total: bits[8] = add(first_sum, s2, id=44)
  sum: () = output_port(total, name=sum, id=45)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let alpha_ports = &[("previous", "prev_a"), ("result", "total_a")];
    let beta_ports = &[("previous", "prev_b"), ("result", "total_b")];
    let (modules, manifest) = hoist_paths(
        &package,
        "add_pair",
        "pair_logic",
        &[
            hoist("alpha", None, &["sample", "offset"], alpha_ports),
            hoist("beta", None, &["sample", "offset"], beta_ports),
        ],
    )
    .unwrap();
    let pair = &modules["pair_logic"];
    let direct = &manifest.modules["pair_logic"];
    let alpha = &direct.instances[0].wiring.connections;
    let beta = &direct.instances[1].wiring.connections;
    assert_eq!(alpha["sample"], beta["sample"]);
    for pin in ["offset", "previous", "result"] {
        assert_ne!(alpha[pin], beta[pin]);
    }
    assert_eq!(pair.get_top_block().unwrap().output_ports().count(), 3);
    assert_eq!(alpha["sample"].port, "value");
    assert!(direct.logic_ports.contains("value"));
    assert!(!direct.logic_ports.contains("x"));
    xlsynth::IrPackage::parse_ir(&pair.to_string(), None).unwrap();

    let (modules, manifest) = hoist_paths(
        &package,
        "reduction",
        "sum_logic",
        &[
            hoist("pair.alpha", None, &["sample", "offset"], alpha_ports),
            hoist("pair.beta", None, &["sample", "offset"], beta_ports),
        ],
    )
    .unwrap();
    let logic = &modules["sum_logic"];
    let top = logic.get_top_block().unwrap();
    let records = &manifest.modules["sum_logic"].instances;
    assert_eq!(records.len(), 6);
    for (i, parent) in ["start", "middle", "finish"].iter().enumerate() {
        for (j, child) in ["alpha", "beta"].iter().enumerate() {
            let record = &records[i * 2 + j];
            assert_eq!(record.instance_path, format!("pair.{child}"));
            assert_eq!(record.wiring.path, [*parent, *child]);
            assert_eq!(record.wiring.replica_shape, [3]);
            assert_eq!(record.wiring.replica_indices, [i]);
        }
    }
    let pin = |i: usize, name: &str| &records[i].wiring.connections[name];
    // Samples also feed registers. Offsets are external at both levels.
    let expected = [
        ("p", "a"),
        ("p", "a"),
        ("q", "a"),
        ("q", "b"),
        ("p", "b"),
        ("p", "c"),
    ];
    for (i, (sample, offset)) in expected.into_iter().enumerate() {
        for (name, port) in [("sample", sample), ("offset", offset)] {
            assert_eq!(pin(i, name).port, port);
            assert!(pin(i, name).indices.is_empty());
        }
    }
    // Each child has an independent register and result at every pair.
    assert_eq!(top.output_ports().count(), 3);
    assert_eq!(top.input_ports().count(), 4);
    for name in ["previous", "result"] {
        assert_ne!(pin(0, name).port, pin(1, name).port);
        for i in 0..6 {
            assert_eq!(pin(i, name).port, pin(i % 2, name).port);
            assert_eq!(pin(i, name).indices, [i / 2]);
        }
    }
    let evaluator = BlockEvaluator::prepare(logic, "sum_logic").unwrap();
    let byte = |n| IrValue::make_ubits(8, n).unwrap();
    let triple = |values: [u64; 3]| IrValue::make_array(&values.map(byte)).unwrap();
    let state = evaluator
        .initial_state(RegisterInit::Supplied((1..=6).map(byte).collect()))
        .unwrap();
    let drives = BTreeMap::from([
        ("p", byte(7)),
        ("q", byte(9)),
        ("total_a", triple([10, 20, 30])),
        ("total_b", triple([11, 21, 31])),
    ]);
    let inputs = top
        .input_ports()
        .map(|p| drives[top.port_name(p)].clone())
        .collect::<Vec<_>>();
    let outputs = evaluator.step(&state, &inputs).unwrap().outputs;
    let values: BTreeMap<_, _> = top
        .output_ports()
        .map(|p| top.port_name(p))
        .zip(outputs)
        .collect();
    assert_eq!(values["sum"], byte(123));
    assert_eq!(values["prev_a"], triple([1, 3, 5]));
    assert_eq!(values["prev_b"], triple([2, 4, 6]));
    xlsynth::IrPackage::parse_ir(&logic.emit_ir(IrFormat::XLS_COMPATIBLE).unwrap(), None).unwrap();
}

#[test]
fn replica_coordinates_order_array_payloads_and_preserve_singleton_dimensions() {
    let package = Parser::new(
        r#"package reversed
block leaf(d: bits[8][2], q: bits[8][2]) {
  d: bits[8][2] = input_port(name=d, id=1)
  q: () = output_port(d, name=q, id=2)
}
top block parent(result: bits[8][2][2]) {
  instantiation a(block=leaf, source_name=lane, source_replica_index=[0, 1], kind=block)
  instantiation z(block=leaf, source_name=lane, source_replica_index=[0, 0], kind=block)
  first: bits[8][2] = literal(value=[1, 2], id=3)
  second: bits[8][2] = literal(value=[3, 4], id=4)
  send_a: () = instantiation_input(second, instantiation=a, port_name=d, id=5)
  send_z: () = instantiation_input(first, instantiation=z, port_name=d, id=6)
  qa: bits[8][2] = instantiation_output(instantiation=a, port_name=q, id=7)
  qz: bits[8][2] = instantiation_output(instantiation=z, port_name=q, id=8)
  rows: bits[8][2][2] = array(qz, qa, id=9)
  result: () = output_port(rows, name=result, id=10)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let spec = hoist("lane", None, &[], &[("d", "samples"), ("q", "replies")]);
    let (modules, manifest) = hoist_paths(&package, "parent", "core", &[spec]).unwrap();
    let logic = &modules["core"];
    let records = &manifest.modules["core"].instances;
    assert_eq!(records.len(), 2);
    for record in records {
        let index = match record.wiring.path[0].as_str() {
            "a" => 1,
            "z" => 0,
            other => panic!("unexpected instance {other}"),
        };
        assert_eq!(record.wiring.replica_shape, [1, 2]);
        assert_eq!(record.wiring.replica_indices, [0, index]);
        for (pin, name) in [("d", "samples"), ("q", "replies")] {
            let connection = &record.wiring.connections[pin];
            assert_eq!(connection.port, name);
            assert_eq!(connection.indices, [0, index]);
        }
    }
    let evaluator = BlockEvaluator::prepare(logic, "core").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let rows = IrValue::parse_typed("[[bits[8]:5, bits[8]:6], [bits[8]:7, bits[8]:8]]").unwrap();
    let input = IrValue::make_array(std::slice::from_ref(&rows)).unwrap();
    let step = evaluator.step(&state, &[input]).unwrap();
    let outputs: BTreeMap<_, _> = evaluator
        .outputs()
        .iter()
        .map(|p| p.name.as_str())
        .zip(step.outputs)
        .collect();
    assert_eq!(outputs["result"], rows);
    assert_eq!(
        outputs["samples"],
        IrValue::parse_typed("[[[bits[8]:1, bits[8]:2], [bits[8]:3, bits[8]:4]]]").unwrap()
    );
    xlsynth::IrPackage::parse_ir(&logic.emit_ir(IrFormat::XLS_COMPATIBLE).unwrap(), None).unwrap();
}

#[test]
fn nested_sites_with_the_same_source_name_infer_independent_replica_shapes() {
    let package = Parser::new(
        r#"package nested
block leaf() {}
block row() {
  instantiation x(block=leaf, source_name=lane, source_replica_index=[0], kind=block)
}
top block grid() {
  instantiation a(block=row, source_name=lane, source_replica_index=[1], kind=block)
  instantiation b(block=row, source_name=lane, source_replica_index=[0], kind=block)
}
"#,
    )
    .parse_and_verify_package()
    .unwrap();
    let spec = hoist("lane.lane", None, &[], &[]);
    let (_, manifest) = hoist_paths(&package, "grid", "core", &[spec]).unwrap();
    let records = &manifest.modules["core"].instances;
    assert_eq!(records.len(), 2);
    for (record, row) in records.iter().zip([1, 0]) {
        assert_eq!(record.wiring.replica_shape, [2, 1]);
        assert_eq!(record.wiring.replica_indices, [row, 0]);
    }
}

#[test]
fn excessive_singleton_axes_fail_before_building_nested_types() {
    let indices = vec![0; 65];
    let source = format!(
        r#"package deep
block leaf(x: bits[1]) {{
  x: bits[1] = input_port(name=x, id=1)
}}
top block parent() {{
  instantiation a(block=leaf, source_name=lane, source_replica_index={indices:?}, kind=block)
  zero: bits[1] = literal(value=0, id=2)
  send: () = instantiation_input(zero, instantiation=a, port_name=x, id=3)
}}
"#
    );
    let package = Parser::new(&source).parse_and_validate_package().unwrap();
    let spec = hoist("lane", None, &[], &[("x", "inputs")]);
    let error = hoist_paths(&package, "parent", "core", &[spec]).unwrap_err();
    assert!(
        error.to_string().contains("64 replica dimensions"),
        "{error}"
    );
}

#[test]
fn rejects_hoisting_through_external_instances() {
    let source = test_fixtures::MODELED_EXTERNAL.replace(
        "block=delay_model,",
        "block=delay_model, source_name=delay,",
    );
    let package = Parser::new(&source).parse_and_validate_package().unwrap();
    let spec = hoist("delay", None, &["rst_n", "d", "q"], &[]);
    let err = hoist_paths(&package, "top", "core", &[spec]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "cannot select external instance 'top.delay'"
    );
}

#[test]
fn direct_child_link_is_either_external_at_both_ends_or_a_feedthrough() {
    let package = Parser::new(
        r#"package pipeline
block inner(a: bits[3]) {
  a: bits[3] = input_port(name=a, id=1)
}
block outer(x: bits[3]) {
  instantiation only(block=inner, kind=block)
  x: bits[3] = input_port(name=x, id=2)
  d: () = instantiation_input(x, instantiation=only, port_name=a, id=3)
}
block source_unit(y: bits[3]) {
  data: bits[3] = literal(value=5, id=4)
  y: () = output_port(data, name=y, id=5)
}
top block connect() {
  instantiation src(block=source_unit, source_name=src, kind=block)
  instantiation dst(block=outer, source_name=dst, kind=block)
  out: bits[3] = instantiation_output(instantiation=src, port_name=y, id=6)
  drive: () = instantiation_input(out, instantiation=dst, port_name=x, id=7)
}
"#,
    )
    .parse_and_validate_package()
    .unwrap();
    let run = |specs: &[HoistSpec]| hoist_paths(&package, "connect", "connect", specs);
    let src = hoist("src", None, &["y"], &[]);
    let dst = hoist("dst", None, &["x"], &[]);
    let (modules, manifest) = run(&[src.clone(), dst.clone()]).unwrap();
    let logic = &modules["connect"];
    assert_eq!(logic.members.len(), 1);
    assert_eq!(manifest.models.len(), 3);
    assert!(!manifest.models.contains_key("inner"));
    let module = &manifest.modules["connect"];
    assert_eq!(module.instances.len(), 2);
    assert!(module.instances.iter().all(|i| i.wiring.clock.is_empty()));
    let block = logic.get_top_block().unwrap();
    assert!(block.ports.is_empty());
    assert!(module.logic_ports.is_empty());
    assert_eq!(
        module.instances[0].wiring.connections["y"],
        module.instances[1].wiring.connections["x"]
    );

    let from_src = hoist("src", None, &[], &[("y", "from_src")]);
    let to_dst = hoist("dst", None, &[], &[("x", "to_dst")]);
    let (modules, manifest) = run(&[from_src.clone(), to_dst.clone()]).unwrap();
    let instances = &manifest.modules["connect"].instances;
    assert_eq!(instances[0].wiring.connections["y"].port, "from_src");
    assert_eq!(instances[1].wiring.connections["x"].port, "to_dst");
    let block = modules["connect"].get_top_block().unwrap();
    assert_eq!(
        block.output_value(block.get_output_port("to_dst").unwrap()),
        block.get_input_port("from_src").unwrap()
    );

    // A missing or misspelled sink binding must not look like a feedthrough.
    for (pins, expected) in [
        (vec![], "missing binding for 'dst.x' in module 'connect'"),
        (
            vec!["typo"],
            "unknown instance port 'dst.typo' in module 'connect'",
        ),
    ] {
        let invalid = hoist("dst", None, &pins, &[]);
        assert_eq!(
            run(&[src.clone(), invalid]).unwrap_err().to_string(),
            expected
        );
    }

    // A retained destination also prevents externalizing the source.
    for specs in [vec![src.clone()], vec![src, to_dst], vec![from_src, dst]] {
        let err = run(&specs).unwrap_err();
        assert!(err.to_string().contains("external"), "{err}");
    }
}

#[test]
fn unsupported_pin_and_clock_errors_include_the_hierarchy_path() {
    let empty = r#"package zero
block model(z: bits[0]) {
  z: bits[0] = input_port(name=z, id=1)
}
top block root() {
  instantiation u(block=model, source_name=unit, kind=block)
  x: bits[0] = literal(value=0, id=2)
  conn: () = instantiation_input(x, instantiation=u, port_name=z, id=3)
}
"#;
    let inout = r#"package pins
block model(io: bits[1]) {
  ext_inout_net pin(bits[1])
  io: () = ext_inout_port(name=io, net=pin, id=1)
}
top block root() {
  ext_inout_net bus(bits[1])
  instantiation u(block=model, source_name=unit, kind=block)
  link: () = ext_instantiation_inout(instantiation=u, port_name=io, net=bus, id=2)
}
"#;
    let no_clock = r#"package clocks
block model(ck: clock) {}
top block root() {
  instantiation u(block=model, source_name=unit, kind=block)
}
"#;
    for (source, expected) in [
        (
            empty,
            "expected a nonempty data pin at 'root.u.z', got bits[0]",
        ),
        (inout, "cannot hoist inout pin 'root.u.io'"),
        (
            no_clock,
            "clocked instance 'root.u' requires a parent clock",
        ),
    ] {
        let package = Parser::new(source).parse_and_validate_package().unwrap();
        let spec = hoist("unit", None, &[], &[]);
        let error = hoist_paths(&package, "root", "core", &[spec]).unwrap_err();
        assert_eq!(error.to_string(), expected);
    }
}

#[test]
fn nested_hoists_share_implementations_and_preserve_original_interfaces() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let before = package.to_string();
    let hoists = [
        stage_hoist("first", Some("unit_logic")),
        stage_hoist("second", Some("unit_logic")),
        acc_hoist("accumulate", None),
    ];
    let (logic, manifest) = hoist_paths(&package, "pair", "core", &hoists).unwrap();
    assert_eq!(package.to_string(), before);
    assert_eq!(logic.len(), 2);
    for (name, design) in &logic {
        assert_eq!(design.get_top_block().unwrap().name, *name);
        assert_eq!(design.members.len(), 1);
        let ir = design.to_string();
        xlsynth::IrPackage::parse_ir(&ir, None).unwrap();
        Parser::new(&ir).parse_and_validate_package().unwrap();
    }
    assert_eq!(manifest.version, 5);
    assert_eq!(manifest.top, "core");
    assert_eq!(manifest.modules.len(), 2);
    assert_eq!(manifest.models["pair"].clock.as_deref(), Some("clk"));
    let core = &manifest.modules["core"];
    assert_eq!(core.model, "pair");
    assert_eq!(core.instances.len(), 2);
    let a = &core.instances[0].wiring.connections;
    let b = &core.instances[1].wiring.connections;
    assert!(core.logic_ports.is_empty());
    assert_eq!(core.output_drivers["x"], a["result"]);
    assert_eq!(core.output_drivers["y"], b["result"]);
    assert_eq!(a["rst_n"].port, "rst_n");
    assert_eq!(a["rst_n"], b["rst_n"]);
    assert_ne!(a["data"], b["data"]);
    assert_ne!(a["result"], b["result"]);
    for (record, (site, name)) in core.instances.iter().zip([("first", "a"), ("second", "b")]) {
        assert_eq!(record.instance_path, site);
        assert_eq!(record.wiring.path, [name]);
        assert_eq!(record.wiring.model, "stage_unit");
        assert_eq!(record.wiring.clock["ck"], "clk");
        assert_eq!(record.emitted_block.as_deref(), Some("unit_logic"));
        // Only the original stage interface crosses this boundary.
        assert_eq!(record.wiring.connections.len(), 3);
    }
    let unit = &manifest.modules["unit_logic"];
    let [inner] = &unit.instances[..] else {
        panic!("expected a single inner cut")
    };
    assert_eq!(inner.instance_path, "accumulate");
    assert_eq!(unit.output_drivers["result"], inner.wiring.connections["q"]);
    assert_eq!(inner.wiring.connections["d"].port, "data");
    assert!(unit.logic_ports.contains("rst_n"));
    assert!(unit.logic_ports.contains("clear"));
    assert_eq!(inner.wiring.connections["rst"].port, "clear");
    assert_eq!(inner.wiring.connections["unused"].port, "next_value");
    assert_eq!(inner.emitted_block, None);
    assert_eq!(inner.wiring.model, "accumulator");
    assert_eq!(inner.wiring.path, ["acc"]);
    assert_eq!(inner.wiring.clock["leaf_clk"], "ck");
    let register = &manifest.models["accumulator"];
    assert_eq!(register.ports["rst"].direction, LogicDirection::Input);
    assert_eq!(register.ports["q"].direction, LogicDirection::Output);
    assert_eq!(register.ports["q"].width, 8);
}

#[test]
fn one_specialization_can_be_emitted_with_independent_port_names() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let hoists = [
        stage_hoist("first", Some("unit_a")),
        stage_hoist("second", Some("unit_b")),
        acc_hoist("first.accumulate", None),
        hoist(
            "second.accumulate",
            None,
            &["d", "q"],
            &[("rst", "reset_b"), ("unused", "value_b")],
        ),
    ];
    let (modules, manifest) = hoist_paths(&package, "pair", "core", &hoists).unwrap();
    for (name, reset, value) in [
        ("unit_a", "clear", "next_value"),
        ("unit_b", "reset_b", "value_b"),
    ] {
        let unit = &manifest.modules[name];
        let pins = &unit.instances[0].wiring.connections;
        assert_eq!(pins["rst"].port, reset);
        assert_eq!(pins["unused"].port, value);
        assert_eq!(pins["d"].port, "data");
        assert_eq!(unit.output_drivers["result"], pins["q"]);
        let block = modules[name].get_top_block().unwrap();
        assert!(block.get_output_port(reset).is_some());
        assert!(block.get_input_port(value).is_some());
    }
}

#[test]
fn siblings_of_the_same_model_can_be_cut_or_retained_independently() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    for hoist_accumulators in [false, true] {
        let mut hoists = vec![stage_hoist("first", Some("unit"))];
        if hoist_accumulators {
            hoists.push(acc_hoist("accumulate", None));
        }
        let (logic, manifest) = hoist_paths(&package, "pair", "core", &hoists).unwrap();
        let core = &logic["core"];
        let [b] = &core.get_top_block().unwrap().instantiations[..] else {
            panic!("only b should remain")
        };
        assert_eq!(b.name, "b");
        let helpers = &core.get_block(&b.block).unwrap().instantiations;
        let records = &manifest.modules["core"].instances;
        assert_eq!(records[0].wiring.path, ["a"]);
        if !hoist_accumulators {
            assert_eq!(records.len(), 1);
            // Both emitted SV packages need a helper accumulator.
            assert_ne!(
                helpers[0].block,
                logic["unit"].get_top_block().unwrap().instantiations[0].block
            );
            assert!(manifest.modules["unit"].instances.is_empty());
        } else {
            assert_eq!(records.len(), 2);
            assert_eq!(records[1].wiring.path, ["b", "acc"]);
            assert_eq!(records[1].instance_path, "second.accumulate");
            assert_eq!(records[1].wiring.clock["leaf_clk"], "clk");
            assert!(helpers.is_empty());
            assert_eq!(manifest.modules["unit"].instances[0].wiring.path, ["acc"]);
        }
    }
}

#[test]
fn aggregate_port_keeps_its_type_and_reports_packed_width() {
    let source =
        test_fixtures::CHILD_BOUNDS.replace("block=lookup,", "block=lookup, source_name=entry,");
    let package = Parser::new(&source).parse_and_validate_package().unwrap();
    let (logic, manifest) = hoist_paths(
        &package,
        "parent",
        "core",
        &[hoist(
            "entry",
            Some("lookup_logic"),
            &["vals", "idx", "out"],
            &[],
        )],
    )
    .unwrap();
    let pin = &manifest.models["lookup"].ports["vals"];
    assert_eq!(pin.ty.to_string(), "bits[8][2]");
    assert_eq!(pin.width, 16);
    let link = &manifest.modules["core"].instances[0].wiring.connections["vals"];
    let core = logic["core"].get_top_block().unwrap();
    assert_eq!(link.port, "data");
    assert!(link.indices.is_empty());
    assert_eq!(
        manifest.modules["core"].output_drivers["result"].port,
        "child__out"
    );
    assert_eq!(core.input_ports().count(), 0);
    assert_eq!(core.output_ports().count(), 0);
}

#[test]
fn hoist_order_and_repeated_paths_do_not_change_module_wiring() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let run = |hoists: &[HoistSpec]| {
        let (modules, manifest) = hoist_paths(&package, "pair", "core", hoists).unwrap();
        assert_eq!(modules.len(), 3);
        let [record] = &manifest.modules["unit"].instances[..] else {
            panic!("expected a single accumulator")
        };
        assert_eq!(record.instance_path, "accumulate");
        assert_eq!(record.wiring.path, ["acc"]);
        assert_eq!(record.emitted_block.as_deref(), Some("sum_logic"));
        (
            modules["sum_logic"].to_string(),
            modules["unit"].to_string(),
            modules["core"].to_string(),
            manifest,
        )
    };
    assert_eq!(
        run(&[
            stage_hoist("first", Some("unit")),
            stage_hoist("second", Some("unit")),
            acc_hoist("accumulate", Some("sum_logic")),
        ]),
        run(&[
            acc_hoist("second.accumulate", Some("sum_logic")),
            acc_hoist("first.accumulate", Some("sum_logic")),
            stage_hoist("second", Some("unit")),
            stage_hoist("first", Some("unit")),
            acc_hoist("first.accumulate", Some("sum_logic")),
        ])
    );
}

#[test]
fn nested_hoists_leave_other_uses_of_the_same_model_intact() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    // The first occurrence is retained and the second uses a specialized root.
    let (modules, manifest) = hoist_paths(
        &package,
        "pair",
        "core",
        &[
            stage_hoist("second", Some("unit")),
            acc_hoist("second.accumulate", None),
        ],
    )
    .unwrap();
    assert_eq!(manifest.modules["unit"].model, "stage_unit");
    assert_eq!(manifest.modules["core"].instances.len(), 1);
    let retained = &modules["core"].get_top_block().unwrap().instantiations[0];
    assert_eq!(retained.name, "a");
    assert_eq!(
        modules["core"]
            .get_block(&retained.block)
            .unwrap()
            .instantiations
            .len(),
        1
    );
    assert!(
        modules["unit"]
            .get_top_block()
            .unwrap()
            .instantiations
            .is_empty()
    );
}

#[test]
fn specialization_preserves_unique_provenance_and_other_attributes() {
    let source = r#"package pair
block delay() {}
block lane() {
  #![provenance(name="earlier", kind="function")]
  #![initiation_interval(1)]
  #![provenance(name="underlying", kind="function")]
  instantiation delay(block=delay, source_name=delay, kind=block)
}
top block pair() {
  instantiation left(block=lane, source_name=left, kind=block)
  instantiation right(block=lane, source_name=right, kind=block)
}
"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let spec = hoist("left.delay", None, &[], &[]);
    let (modules, _) = hoist_paths(&package, "pair", "core", &[spec]).unwrap();
    let core = &modules["core"];
    let lanes = &core.get_top_block().unwrap().instantiations;
    let specialized = core.get_block(&lanes[0].block).unwrap();
    let original = core.get_block(&lanes[1].block).unwrap();
    assert_eq!(
        original.inner_attrs,
        package.get_block("lane").unwrap().inner_attrs
    );
    assert_eq!(specialized.inner_attrs, ["#![initiation_interval(1)]"]);
}

#[test]
fn mixed_replica_models_are_unsupported_only_on_selected_paths() {
    let source = r#"package mixed
block leaf() {}
block wrapper() {
  instantiation tap(block=leaf, source_name=tap, kind=block)
}
top block pair() {
  instantiation unit_0(block=leaf, source_name=unit, source_replica_index=[0], kind=block)
  instantiation unit_1(block=wrapper, source_name=unit, source_replica_index=[1], kind=block)
  instantiation other(block=leaf, source_name=other, kind=block)
}
"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let run = |path| hoist_paths(&package, "pair", "core", &[hoist(path, None, &[], &[])]);
    for path in ["unit", "unit.tap"] {
        assert_eq!(
            run(path).unwrap_err().to_string(),
            "unimplemented: 'pair.unit' refers to different blocks 'leaf' and 'wrapper'"
        );
    }
    let (modules, _) = run("other").unwrap();
    let top = modules["core"].get_top_block().unwrap();
    assert_eq!(top.instantiations.len(), 2);
}

#[test]
fn nested_siblings_choose_independent_feedthroughs_and_can_leave_outputs_unused() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let specs = [
        hoist(
            "first.accumulate",
            None,
            &["d", "q", "unused"],
            &[("rst", "clear_a")],
        ),
        hoist(
            "second.accumulate",
            None,
            &["unused"],
            &[("rst", "clear_b"), ("d", "to_acc"), ("q", "from_acc")],
        ),
    ];
    let (modules, manifest) = hoist_paths(&package, "pair", "core", &specs).unwrap();
    let core = &manifest.modules["core"];
    let a = &core.instances[0].wiring.connections;
    let b = &core.instances[1].wiring.connections;
    assert_eq!(a["d"].port, "a__acc__q");
    assert_eq!(core.output_drivers["x"], a["q"]);
    assert_eq!(b["d"].port, "to_acc");
    assert_eq!(b["q"].port, "from_acc");
    assert!(!core.output_drivers.contains_key("y"));
    for pins in [a, b] {
        assert!(!core.logic_ports.contains(&pins["unused"].port));
    }

    // The second stage forwards its original input and result through core.
    let evaluator = BlockEvaluator::prepare(&modules["core"], "core").unwrap();
    let state = evaluator.initial_state(RegisterInit::AllZeros).unwrap();
    let byte = |n| IrValue::make_ubits(8, n).unwrap();
    let outputs = evaluator
        .step(
            &state,
            &[IrValue::make_ubits(1, 1).unwrap(), byte(5), byte(7)],
        )
        .unwrap()
        .outputs;
    let values = evaluator
        .outputs()
        .iter()
        .map(|p| p.name.as_str())
        .zip(outputs)
        .collect::<BTreeMap<_, _>>();
    assert_eq!(values["to_acc"], byte(5));
    assert_eq!(values["y"], byte(7));
}

#[test]
fn nested_feedthroughs_preserve_driver_identity_across_helpers() {
    let source = ARITHMETIC
        .replace(
            "instantiation_input(b_in,",
            "instantiation_input(a__acc__q,",
        )
        .replace(
            "x: () = output_port(q0,",
            "dangling: bits[8] = identity(q0, id=27)\n  x: () = output_port(q1,",
        );
    let package = Parser::new(&source).parse_and_validate_package().unwrap();
    let first = hoist(
        "first.accumulate",
        None,
        &["q", "unused"],
        &[("rst", "clear_a"), ("d", "payload")],
    );
    let mut second = hoist(
        "second.accumulate",
        None,
        &["d", "q", "unused"],
        &[("rst", "clear_b")],
    );
    let err = hoist_paths(&package, "pair", "core", &[first.clone(), second.clone()]).unwrap_err();
    assert!(err.to_string().contains("disagree on external"), "{err}");
    second
        .ports
        .insert("d".into(), PortBinding::Hoisted("payload".into()));
    let (_, manifest) = hoist_paths(&package, "pair", "core", &[first, second]).unwrap();
    let core = &manifest.modules["core"];
    let a = &core.instances[0].wiring.connections;
    let b = &core.instances[1].wiring.connections;
    assert_eq!(a["d"], b["d"]);
    assert_eq!(a["d"].port, "payload");
    assert!(!core.logic_ports.contains(&a["q"].port));
    assert_eq!(core.output_drivers["x"], b["q"]);
    assert_eq!(core.output_drivers["y"], b["q"]);
}

#[test]
fn validates_all_bindings_before_wiring_nested_instances() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    // The first reset is driven by a NOT gate and cannot be external.
    let first = hoist("first.accumulate", None, &["rst", "d", "q", "unused"], &[]);
    let second = hoist("second.accumulate", None, &["d", "q"], &[("rst", "clear")]);
    let err = hoist_paths(&package, "pair", "core", &[first, second]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "missing binding for 'second.accumulate.unused' in module 'core'"
    );
}

#[test]
fn instance_port_bindings_must_match_the_wiring() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let check = |external: &[&str], hoisted: &[(&str, &str)], reason: &str| {
        let spec = hoist("accumulate", None, external, hoisted);
        let err = hoist_paths(&package, "stage_unit", "unit", &[spec])
            .unwrap_err()
            .to_string();
        assert!(err.contains(reason), "{err}");
    };
    check(&["q"], ACC_PORTS, "missing binding");
    check(&["d", "q"], &[("rst", "clear")], "missing binding");
    check(
        &["d", "q", "rst"],
        &[("unused", "next_value")],
        "requires a hoisted port",
    );
    for pin in ["typo", "leaf_clk"] {
        check(&["d", "q", pin], ACC_PORTS, "unknown instance port");
    }
    for (name, reason) in [
        ("bad.name", "invalid port name"),
        ("wire", "invalid port name"),
        ("rst_n", "collides with"),
        ("data", "collides with"),
        ("ck", "collides with"),
    ] {
        check(
            &["d", "q"],
            &[("rst", name), ("unused", "next_value")],
            reason,
        );
    }
}

#[test]
fn rejects_system_verilog_keywords_as_module_names() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    for (logic_top, emit_block) in [("logic", None), ("core", Some("wire"))] {
        let spec = stage_hoist("first", emit_block);
        let err = hoist_paths(&package, "pair", logic_top, &[spec]).unwrap_err();
        let invalid = emit_block.unwrap_or(logic_top);
        assert_eq!(
            err.to_string(),
            format!("invalid logic module name '{invalid}'")
        );
    }
}

#[test]
fn rejects_invalid_conflicting_and_unreachable_hoists() {
    let package = Parser::new(ARITHMETIC)
        .parse_and_validate_package()
        .unwrap();
    let check = |hoists: &[HoistSpec], expected: &str| {
        let err = hoist_paths(&package, "pair", "core", hoists)
            .unwrap_err()
            .to_string();
        assert!(err.contains(expected), "{err}");
    };
    check(&[], "at least one");
    let mut empty = stage_hoist("first", None);
    empty.target.path.clear();
    check(&[empty], "invalid path");
    check(
        &[hoist("first..accumulate", None, &[], &[])],
        "invalid path",
    );
    check(
        &[stage_hoist("first", None), stage_hoist("typo", None)],
        "matches no reachable",
    );
    check(
        &[
            stage_hoist("first", Some("unit")),
            stage_hoist("second", Some("unit")),
            acc_hoist("first.accumulate", None),
        ],
        "different nested hoists",
    );
    check(
        &[
            stage_hoist("first", Some("unit")),
            stage_hoist("second", Some("unit")),
            acc_hoist("first.accumulate", Some("sum_logic")),
            acc_hoist("second.accumulate", Some("other_logic")),
        ],
        "different nested hoists",
    );
    check(
        &[
            stage_hoist("first", Some("unit")),
            stage_hoist("second", Some("unit")),
            acc_hoist("first.accumulate", None),
            hoist(
                "second.accumulate",
                None,
                &["d", "q"],
                &[("rst", "different"), ("unused", "next_value")],
            ),
        ],
        "conflicting port bindings",
    );
    for emit_block in [None, Some("other")] {
        check(
            &[
                stage_hoist("first", Some("unit")),
                stage_hoist("second", Some("unit")),
                stage_hoist("first", emit_block),
            ],
            "conflicting hoists",
        );
    }
    check(
        &[
            stage_hoist("first", None),
            acc_hoist("first.accumulate", None),
        ],
        "first.accumulate",
    );
    check(
        &[
            stage_hoist("first", Some("unit")),
            acc_hoist("first.accumulate", Some("unit")),
        ],
        "would emit both",
    );
    check(&[stage_hoist("first", Some("core"))], "would emit both");
    check(
        &[stage_hoist("first", Some("../unit"))],
        "invalid logic module name",
    );
}

#[test]
fn scoped_hoist_starts_below_unnamed_ancestors_and_requires_every_specialization() {
    let source = r#"package design
block leaf() {}
#[source_block("other.bx:Lane")]
block unused() {}
#[source_block("lib.bx:Lane")]
block lane_a() {
  instantiation first(block=leaf, source_name=tap, kind=block)
}
#[source_block("lib.bx:Lane")]
block lane_b() {
  instantiation second(block=leaf, source_name=tap, kind=block)
}
top block design() {
  instantiation a(block=lane_a, kind=block)
  instantiation b(block=lane_b, kind=block)
}
"#;
    let mut spec = hoist("tap", None, &[], &[]);
    spec.target.scope = Some(xlsynth_pir::instance_path::BlockReference {
        block_name: "Lane".to_string(),
        source_file: None,
    });
    let run = |text: &str| {
        let package = Parser::new(text).parse_and_verify_package().unwrap();
        hoist_paths(&package, "design", "core", std::slice::from_ref(&spec))
    };
    let single = source.replace("  instantiation b(block=lane_b, kind=block)", "");
    let (_, manifest) = run(&single).unwrap();
    let instances = &manifest.modules["core"].instances;
    assert_eq!(instances.len(), 1);
    assert_eq!(instances[0].instance_path, "a.tap");
    assert_eq!(instances[0].wiring.path, ["a", "first"]);

    let error = run(source).unwrap_err().to_string();
    assert!(
        error.contains("a.tap") && error.contains("b.tap") && error.contains("separate hoists"),
        "{error}"
    );

    let missing = source.replace("second(block=leaf, source_name=tap,", "second(block=leaf,");
    let error = run(&missing).unwrap_err().to_string();
    assert!(
        error.contains("Lane/tap") && error.contains("lane_b"),
        "{error}"
    );

    let collision = source.replace("a(block=lane_a,", "a(block=lane_a, source_name=b,");
    let error = run(&collision).unwrap_err().to_string();
    assert!(
        error.contains("ambiguous manifest path 'design.b'"),
        "{error}"
    );

    // A scoped path can cross a heterogeneous group even though its
    // first explicit step is below the group. Its pins cannot form one array.
    let mixed = source
        .replace(
            "a(block=lane_a,",
            "a(block=lane_a, source_name=lane, source_replica_index=[0],",
        )
        .replace(
            "b(block=lane_b,",
            "b(block=lane_b, source_name=lane, source_replica_index=[1],",
        );
    let error = run(&mixed).unwrap_err().to_string();
    assert!(
        error.contains("design.lane") && error.contains("different blocks"),
        "{error}"
    );
}
