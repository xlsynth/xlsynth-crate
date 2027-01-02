// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::{BlockEvaluator, RegisterInit};
use xlsynth_pir::block_inline::{
    definition_paths, inline_all_blocks_in_package, inline_all_for_evaluation,
    inline_for_evaluation, instance_bindings, instance_dependencies,
};
use xlsynth_pir::ir::{NodePayload, PackageMember, Unop};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::get_sccs;
use xlsynth_pir::ir_verify::verify_package;

const PIPELINE: &str = r#"package pipeline

block stage(clk: clock, d: bits[1], q: bits[1]) {
  reg value(bits[1])
  d: bits[1] = input_port(name=d, id=1)
  old: bits[1] = register_read(register=value, id=2)
  save: () = register_write(d, register=value, id=3)
  q: () = output_port(old, name=q, id=4)
  hit: () = cover(d, label="hit", id=5)
}

block wrapper(clk: clock, x: bits[1], y: bits[1]) {
  instantiation left(block=stage, kind=block)
  instantiation right(block=stage, kind=block)
  x: bits[1] = input_port(name=x, id=6)
  a: bits[1] = instantiation_output(instantiation=left, port_name=q, id=7)
  b: bits[1] = instantiation_output(instantiation=right, port_name=q, id=8)
  drive_b: () = instantiation_input(a, instantiation=right, port_name=d, id=9)
  drive_a: () = instantiation_input(x, instantiation=left, port_name=d, id=10)
  y: () = output_port(b, name=y, id=11)
}

block hold(clk: clock) {
  reg idle(bits[1])
  v: bits[1] = register_read(register=idle, id=12)
  w: () = register_write(v, register=idle, id=13)
}

top block top(clk: clock, i: bits[1], o: bits[1]) {
  reg pipe__left(bits[1])
  instantiation pipe(block=wrapper, kind=block)
  instantiation tail(block=hold, kind=block)
  i: bits[1] = input_port(name=i, id=14)
  v: bits[1] = register_read(register=pipe__left, id=15)
  w: () = register_write(i, register=pipe__left, id=16)
  drive: () = instantiation_input(v, instantiation=pipe, port_name=x, id=17)
  result: bits[1] = instantiation_output(instantiation=pipe, port_name=y, id=18)
  o: () = output_port(result, name=o, id=19)
}
"#;

#[test]
fn lifts_both_retained_grandchildren_with_distinct_state_and_wiring() {
    let package = Parser::new(PIPELINE).parse_and_verify_package().unwrap();
    let program = inline_for_evaluation(&package, "top", |hierarchy| {
        assert_eq!(definition_paths(hierarchy)["stage"], "pipe.left");
        Ok(HashSet::from(["stage"]))
    })
    .unwrap()
    .blocks;
    let [stage, top] = program.as_slice() else {
        panic!("expected stage and top")
    };
    assert_eq!(stage.block.name, "stage");
    assert_eq!(stage.register_indices, [0]);
    assert_eq!(top.block.name, "top");
    assert_eq!(top.register_indices, [0, 3]);
    assert_eq!(
        top.instances
            .iter()
            .map(|instance| (instance.path.as_str(), instance.registers.clone()))
            .collect::<Vec<_>>(),
        [("pipe.left", 1..2), ("pipe.right", 2..3)]
    );
    assert_eq!(
        top.block
            .instantiations
            .iter()
            .map(|instance| instance.name.as_str())
            .collect::<Vec<_>>(),
        ["pipe__left__1", "pipe__right"]
    );
    assert_eq!(
        top.registers
            .iter()
            .map(|register| register.name.as_str())
            .collect::<Vec<_>>(),
        [
            "pipe__left",
            "pipe.left.value",
            "pipe.right.value",
            "tail.idle"
        ]
    );
    let bindings = instance_bindings(&top.block, |name| package.get_block(name)).unwrap();
    assert_eq!(bindings[0].outputs, bindings[1].inputs);
    let source = top.node_origins[bindings[0].inputs[0].index]
        .as_ref()
        .unwrap();
    assert_eq!((source.instance_path.as_ref(), source.text_id), ("pipe", 6));

    let mut transformed = package.clone();
    transformed.members = program
        .into_iter()
        .map(|result| PackageMember::Block(result.block))
        .collect();
    verify_package(&transformed).unwrap();
}

#[test]
fn full_inlining_keeps_original_observer_coordinates_and_labels() {
    let mut package = Parser::new(PIPELINE).parse_and_verify_package().unwrap();
    let top = package.get_block_mut("top").unwrap();
    top.nodes.last_mut().unwrap().text_id = usize::MAX;
    top.instantiations[1].name = "pipe.$".into();
    let result = inline_all_for_evaluation(&package, "top").unwrap();
    assert!(result.instances.is_empty());
    assert!(result.block.instantiations.is_empty());
    assert_eq!(result.register_indices, [0, 1, 2, 3]);
    assert_eq!(result.registers[3].name, "pipe$d$$.idle");
    assert_eq!(result.node_origins.len(), result.block.nodes.len());
    let mut observed = HashSet::new();
    for (node, origin) in result.block.nodes.iter().zip(&result.node_origins).skip(1) {
        let origin = origin.as_ref().unwrap();
        let path = origin.instance_path.as_ref();
        let block = match path {
            "" => "top",
            "pipe" => "wrapper",
            "pipe.left" | "pipe.right" => "stage",
            "pipe$d$$" => "hold",
            _ => panic!("unexpected instance {path}"),
        };
        let source = package.get_block(block).unwrap().get_node(origin.node);
        assert_eq!(origin.text_id, source.text_id);
        assert!(observed.insert((path, origin.text_id)));
        match &source.payload {
            NodePayload::InputPort { .. } if !path.is_empty() => {
                assert!(matches!(node.payload, NodePayload::Unop(Unop::Identity, _)));
            }
            NodePayload::Cover { .. } => {
                assert!(
                    matches!(&node.payload, NodePayload::Cover { label, .. } if label == "hit")
                );
            }
            _ => { /* The source identity checks above cover ordinary nodes. */ }
        }
    }
    assert_eq!(observed.len(), 24);
    package.members = vec![PackageMember::Block(result.block)];
    verify_package(&package).unwrap();
}

#[test]
fn feedback_expands_only_the_implicated_call_and_rejects_a_real_loop() {
    let source = PIPELINE.replace("instantiation_input(x,", "instantiation_input(a,");
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    let program = inline_for_evaluation(&package, "top", |_| Ok(HashSet::from(["stage"])))
        .unwrap()
        .blocks;
    let top = program.last().unwrap();
    assert_eq!(top.register_indices, [0, 1, 3]);
    assert_eq!(top.instances.len(), 1);
    assert_eq!(top.instances[0].path, "pipe.right");
    assert_eq!(top.instances[0].registers, 2..3);

    let cyclic = source.replace("output_port(old,", "output_port(d,");
    let package = Parser::new(&cyclic).parse_and_verify_package().unwrap();
    let error =
        inline_for_evaluation(&package, "top", |_| Ok(HashSet::from(["stage"]))).unwrap_err();
    assert!(error.contains("cycle detected"), "{error}");
}

#[test]
fn tuple_feedback_is_resolved_before_expanding_a_retained_call() {
    let source = PIPELINE.replace(
        "  drive_a: () = instantiation_input(x,",
        r#"  pair: (bits[1], bits[1]) = tuple(x, a, id=20)
  data: bits[1] = tuple_index(pair, index=0, id=21)
  drive_a: () = instantiation_input(data,"#,
    );
    let package = Parser::new(&source).parse_and_verify_package().unwrap();
    let program = inline_for_evaluation(&package, "top", |_| Ok(HashSet::from(["stage"])))
        .unwrap()
        .blocks;
    let top = program.last().unwrap();
    assert_eq!(top.instances.len(), 2);
    let dependencies = instance_dependencies(&top.block);
    let components = get_sccs(&top.block, |node| {
        dependencies.get(&node).into_iter().flatten().copied()
    })
    .unwrap();
    assert!(components.iter().all(|component| !component.cyclic));
    assert!(top.node_origins.iter().skip(1).any(Option::is_none));
}

const RESET_TREE: &str = r#"package reset_tree
block leaf(clk: clock, clear: bits[1]) {
  #![reset(port="clear", asynchronous=false, active_low=true)]
  clear: bits[1] = input_port(name=clear, id=1)
}
block wrapper(clk: clock, rst: bits[1]) {
  instantiation child(block=leaf, kind=block)
  rst: bits[1] = input_port(name=rst, id=2)
  computed: bits[1] = not(rst, id=3)
  link: () = instantiation_input(rst, instantiation=child, port_name=clear, id=4)
}
top block dut(clk: clock, reset_n: bits[1], other: bits[1]) {
  instantiation a(block=wrapper, kind=block)
  instantiation b(block=leaf, kind=block)
  reset_n: bits[1] = input_port(name=reset_n, id=5)
  other: bits[1] = input_port(name=other, id=6)
  first: () = instantiation_input(reset_n, instantiation=a, port_name=rst, id=7)
  second: () = instantiation_input(reset_n, instantiation=b, port_name=clear, id=8)
}
"#;

#[test]
fn inferred_reset_propagates_through_retained_outputless_instances() {
    let package = Parser::new(RESET_TREE).parse_and_verify_package().unwrap();
    let program =
        inline_for_evaluation(&package, "dut", |_| Ok(HashSet::from(["wrapper", "leaf"])))
            .unwrap()
            .blocks;
    assert_eq!(program.len(), 3);
    for (result, expected) in program.iter().zip(["clear", "rst", "reset_n"]) {
        let reset = result.block.reset.as_ref().unwrap();
        assert!(reset.active_low);
        assert_eq!(result.block.port_name(reset.port), expected);
    }
    let top = program.last().unwrap();
    assert_eq!(top.instances.len(), 2);
    assert!(package.get_top_block().unwrap().reset.is_none());
}

#[test]
fn invalid_reset_wiring_fails_before_call_selection() {
    for (source, expected) in [
        (
            RESET_TREE.replace("instantiation_input(rst,", "instantiation_input(computed,"),
            "block_inline: instantiation 'a.child' reset must connect directly to a parent input port (found 'computed')",
        ),
        (
            RESET_TREE.replace(
                "instantiation_input(reset_n, instantiation=b",
                "instantiation_input(other, instantiation=b",
            ),
            "block_inline: instantiation 'b' has an incompatible reset port, polarity, or timing (expected 'reset_n' with active_low=true, found 'other' with active_low=true)",
        ),
    ] {
        let package = Parser::new(&source).parse_and_verify_package().unwrap();
        let error =
            inline_for_evaluation(&package, "dut", |_| panic!("policy ran before validation"))
                .unwrap_err();
        assert_eq!(error, expected);
    }
}

#[test]
fn expanding_one_replica_keeps_the_remaining_block_valid() {
    let source = PIPELINE.replace("instantiation_input(x,", "instantiation_input(a,");
    let mut package = Parser::new(&source).parse_and_verify_package().unwrap();
    let wrapper = package.get_block_mut("wrapper").unwrap();
    for (index, site) in wrapper.instantiations.iter_mut().enumerate() {
        site.source_name = Some("cell".to_owned());
        site.source_replica_index = Some(vec![index]);
    }
    let program = inline_for_evaluation(&package, "wrapper", |_| Ok(HashSet::from(["stage"])))
        .unwrap()
        .blocks;
    assert_eq!(program.last().unwrap().instances[0].path, "right");
    package.members = program
        .into_iter()
        .map(|result| PackageMember::Block(result.block))
        .collect();
    package.set_top_block("wrapper").unwrap();
    verify_package(&package).unwrap();
}

#[test]
fn call_bindings_follow_declared_ports_and_share_input_dependencies() {
    let source = r#"package ports
block pair(a: bits[1], b: bits[1], left: bits[1], right: bits[1]) {
  b: bits[1] = input_port(name=b, id=1)
  a: bits[1] = input_port(name=a, id=2)
  right: () = output_port(b, name=right, id=3)
  left: () = output_port(a, name=left, id=4)
}
top block caller(x: bits[1], y: bits[1]) {
  instantiation child(block=pair, kind=block)
  x: bits[1] = input_port(name=x, id=5)
  y: bits[1] = input_port(name=y, id=6)
  r: bits[1] = instantiation_output(instantiation=child, port_name=right, id=7)
  l: bits[1] = instantiation_output(instantiation=child, port_name=left, id=8)
  drive_b: () = instantiation_input(y, instantiation=child, port_name=b, id=9)
  drive_a: () = instantiation_input(x, instantiation=child, port_name=a, id=10)
}
"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    let caller = package.get_top_block().unwrap();
    let bindings = instance_bindings(caller, |name| package.get_block(name)).unwrap();
    let [call] = bindings.as_slice() else {
        panic!("expected one call")
    };
    assert_eq!(call.inputs, caller.input_ports().collect::<Vec<_>>());
    let [left, right] = call.outputs.as_slice() else {
        panic!("expected two outputs")
    };
    assert_eq!(
        [
            caller.get_node(*left).text_id,
            caller.get_node(*right).text_id
        ],
        [8, 7]
    );
    let dependencies = instance_dependencies(caller);
    assert_eq!(dependencies[left], [*right]);
    let mut inputs = dependencies[right].clone();
    inputs.sort_by_key(|node| node.index);
    assert_eq!(inputs, call.inputs);
}

/// The child forwards its first output through another input. Both the
/// internal output sink and the parent's input sink have ordinary unit users.
#[test]
fn forwarding_preserves_data_and_unit_users() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package forwarding
block leaf(a: bits[1], b: bits[1], first: bits[1], pass: bits[1], tap: ((), bits[1])) {
  a: bits[1] = input_port(name=a, id=1)
  b: bits[1] = input_port(name=b, id=2)
  inverted: bits[1] = not(a, id=3)
  first: () = output_port(inverted, name=first, id=4)
  pass: () = output_port(b, name=pass, id=5)
  pair: ((), bits[1]) = tuple(pass, a, id=6)
  tap: () = output_port(pair, name=tap, id=7)
}
top block top(x: bits[1], y: ((), ((), bits[1]), bits[1])) {
  instantiation u(block=leaf, kind=block)
  x: bits[1] = input_port(name=x, id=8)
  first: bits[1] = instantiation_output(instantiation=u, port_name=first, id=9)
  forwarded: bits[1] = instantiation_output(instantiation=u, port_name=pass, id=10)
  tap: ((), bits[1]) = instantiation_output(instantiation=u, port_name=tap, id=11)
  connect: () = instantiation_input(first, instantiation=u, port_name=b, id=12)
  drive: () = instantiation_input(x, instantiation=u, port_name=a, id=13)
  value: ((), ((), bits[1]), bits[1]) = tuple(connect, tap, forwarded, id=14)
  y: () = output_port(value, name=y, id=15)
}"#;
    let original = Parser::new(ir).parse_and_verify_package()?;
    let mut flat = original.clone();
    inline_all_blocks_in_package(&mut flat)?;
    verify_package(&flat)?;
    for package in [&original, &flat] {
        let evaluator = BlockEvaluator::prepare(package, "top")?;
        let state = evaluator.initial_state(RegisterInit::AllZeros)?;
        for x in [false, true] {
            let cycle = evaluator.step(&state, &[IrValue::bool(x)])?;
            let unit = IrValue::make_tuple(&[]);
            let tap = IrValue::make_tuple(&[unit.clone(), IrValue::bool(x)]);
            let expected = IrValue::make_tuple(&[unit, tap, IrValue::bool(!x)]);
            assert_eq!(cycle.outputs, [expected]);
        }
    }
    Ok(())
}

/// General flattening resolves chains of wires before propagating reset.
/// Evaluation still checks the original wiring before it chooses any calls.
#[test]
fn sibling_forwarding_resolves_reset_after_flattening() -> Result<(), Box<dyn std::error::Error>> {
    let ir = r#"package forwarding
block wire(x: bits[1], y: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  y: () = output_port(x, name=y, id=2)
}
block leaf(clk: clock, clear: bits[1]) {
  #![reset(port="clear", asynchronous=false, active_low=true)]
  clear: bits[1] = input_port(name=clear, id=3)
}
top block main(clk: clock, rst_n: bits[1]) {
  instantiation u(block=leaf, kind=block)
  instantiation w(block=wire, kind=block)
  rst_n: bits[1] = input_port(name=rst_n, id=4)
  signal: bits[1] = instantiation_output(instantiation=w, port_name=y, id=5)
  a: () = instantiation_input(rst_n, instantiation=w, port_name=x, id=6)
  b: () = instantiation_input(signal, instantiation=u, port_name=clear, id=7)
}"#;
    let mut package = Parser::new(ir).parse_and_verify_package()?;
    assert!(BlockEvaluator::prepare(&package, "main").is_err());
    inline_all_blocks_in_package(&mut package)?;
    verify_package(&package)?;
    let block = package.get_top_block().ok_or("missing top")?;
    let reset = block.reset.as_ref().ok_or("missing reset")?;
    assert_eq!(block.port_name(reset.port), "rst_n");
    assert!(reset.active_low);
    Ok(())
}
