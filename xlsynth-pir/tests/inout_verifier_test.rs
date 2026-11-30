// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::ir::{BlockPort, InoutNet, NodePayload, NodeRef, Type};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_verify::{VerifyError, verify_package};

/// Runs the package verifier on a syntactically valid test fixture.
fn verify(source: &str) -> Result<(), VerifyError> {
    let package = Parser::new(source).parse_package().expect("valid test IR");
    verify_package(&package)
}

#[test]
fn private_inout_cuts_feedback_between_ordinary_ports() {
    let source = r#"package private_wrapper
block wrapper(x: bits[1], y: bits[1]) {
  ext_inout_net bus(bits[1])
  x: bits[1] = input_port(name=x, id=1)
  one: bits[1] = literal(value=1, id=2)
  drive_bus: () = ext_inout_drive(x, one, net=bus, id=3)
  read_bus: bits[1] = ext_inout_read(net=bus, id=4)
  y: () = output_port(read_bus, name=y, id=5)
}
top block grandparent(x: bits[1]) {
  instantiation wrapped(block=wrapper, kind=block)
  x: bits[1] = input_port(name=x, id=6)
  feedback: bits[1] = instantiation_output(instantiation=wrapped, port_name=y, id=7)
  connect: () = instantiation_input(x, instantiation=wrapped, port_name=x, id=8)
}
"#;
    verify(source).unwrap();
    let cyclic = source.replace("instantiation_input(x,", "instantiation_input(feedback,");
    verify(&cyclic).unwrap();
    // Connecting the ordinary output directly to the input closes an SSA path.
    let ordinary = cyclic.replace("output_port(read_bus,", "output_port(x,");
    assert!(matches!(
        verify(&ordinary),
        Err(VerifyError::BlockInvariantViolation { block, reason })
            if block == "grandparent" && reason.contains("combinational cycle")
    ));
}

#[test]
fn child_public_aliases_allow_feedback_through_drive_data_and_enable() {
    let source = r#"package aliases
block tie(x: bits[1], y: bits[1]) {
  ext_inout_net shorted(bits[1])
  y: () = ext_inout_port(name=y, net=shorted, id=11)
  x: () = ext_inout_port(name=x, net=shorted, id=12)
}
block relay(a: bits[1], b: bits[1]) {
  ext_inout_net left(bits[1])
  ext_inout_net right(bits[1])
  a: () = ext_inout_port(name=a, net=left, id=13)
  b: () = ext_inout_port(name=b, net=right, id=14)
  instantiation wire(block=tie, kind=block)
  x: () = ext_instantiation_inout(instantiation=wire, port_name=x, net=left, id=1)
  y: () = ext_instantiation_inout(instantiation=wire, port_name=y, net=right, id=2)
}
top block top(clk: clock, data: bits[1]) {
  reg state(bits[1])
  ext_inout_net p(bits[1])
  ext_inout_net q(bits[1])
  instantiation wrapped(block=relay, kind=block)
  a: () = ext_instantiation_inout(instantiation=wrapped, port_name=a, net=p, id=3)
  b: () = ext_instantiation_inout(instantiation=wrapped, port_name=b, net=q, id=4)
  data: bits[1] = input_port(name=data, id=5)
  sampled: bits[1] = ext_inout_read(net=p, id=6)
  written: () = register_write(sampled, register=state, id=7)
  delayed: bits[1] = register_read(register=state, id=8)
  drive: () = ext_inout_drive(delayed, data, net=q, id=9)
}
"#;
    verify(source).unwrap();
    // Both declarations may have local drivers even when a child joins them.
    let two_drivers = source.replace(
        "net=q, id=9)",
        "net=q, id=9)\n  drive_p: () = ext_inout_drive(data, data, net=p, id=10)",
    );
    verify(&two_drivers).unwrap();
    for operands in ["sampled, data", "data, sampled"] {
        let cyclic = source.replace("drive(delayed, data", &format!("drive({operands}"));
        verify(&cyclic).unwrap();
        // Distinct nets inside the child keep the two parent pins independent.
        let independent = cyclic
            .replace(
                "ext_inout_net shorted(bits[1])",
                "ext_inout_net x_pin(bits[1])\n  ext_inout_net y_pin(bits[1])",
            )
            .replace("name=x, net=shorted", "name=x, net=x_pin")
            .replace("name=y, net=shorted", "name=y, net=y_pin");
        verify(&independent).unwrap();
    }
}

#[test]
fn shared_private_net_allows_feedback_between_siblings() {
    let source = r#"package sibling_drivers
block cell(io: bits[1], data: bits[1], sense: bits[1]) {
  ext_inout_net pad(bits[1])
  io: () = ext_inout_port(name=io, net=pad, id=13)
  data: bits[1] = input_port(name=data, id=1)
  one: bits[1] = literal(value=1, id=2)
  drive: () = ext_inout_drive(data, one, net=pad, id=3)
  read: bits[1] = ext_inout_read(net=pad, id=4)
  sense: () = output_port(read, name=sense, id=5)
}
top block container(x: bits[1]) {
  ext_inout_net shared(bits[1])
  instantiation a(block=cell, kind=block)
  instantiation b(block=cell, kind=block)
  x: bits[1] = input_port(name=x, id=6)
  a_pin: () = ext_instantiation_inout(instantiation=a, port_name=io, net=shared, id=7)
  b_pin: () = ext_instantiation_inout(instantiation=b, port_name=io, net=shared, id=8)
  a_data: () = instantiation_input(x, instantiation=a, port_name=data, id=9)
  a_sense: bits[1] = instantiation_output(instantiation=a, port_name=sense, id=10)
  b_sense: bits[1] = instantiation_output(instantiation=b, port_name=sense, id=11)
  b_data: () = instantiation_input(x, instantiation=b, port_name=data, id=12)
}
"#;
    verify(source).unwrap();
    let cyclic = source.replace(
        "instantiation_input(x, instantiation=b",
        "instantiation_input(a_sense, instantiation=b",
    );
    verify(&cyclic).unwrap();
    let isolated = cyclic
        .replace(
            "ext_inout_net shared(bits[1])",
            "ext_inout_net shared(bits[1])\n  ext_inout_net isolated(bits[1])",
        )
        .replace("net=shared, id=8", "net=isolated, id=8");
    verify(&isolated).unwrap();
}

#[test]
fn child_inouts_can_share_a_net_that_feeds_its_own_enable() {
    let source = r#"package local_short
block bridge(a: bits[1], b: bits[1]) {
  ext_inout_net input_wire(bits[1])
  ext_inout_net output_wire(bits[1])
  a: () = ext_inout_port(name=a, net=input_wire, id=6)
  b: () = ext_inout_port(name=b, net=output_wire, id=7)
  read_a: bits[1] = ext_inout_read(net=input_wire, id=1)
  one: bits[1] = literal(value=1, id=2)
  drive_b: () = ext_inout_drive(one, read_a, net=output_wire, id=3)
}
top block parent() {
  ext_inout_net p(bits[1])
  ext_inout_net q(bits[1])
  instantiation c(block=bridge, kind=block)
  bind_a: () = ext_instantiation_inout(instantiation=c, port_name=a, net=p, id=4)
  bind_b: () = ext_instantiation_inout(instantiation=c, port_name=b, net=q, id=5)
}
"#;
    verify(source).unwrap();
    let shorted = source
        .replace("net=q, id=5", "net=p, id=5")
        .replace("ext_inout_net q(bits[1])", "");
    verify(&shorted).unwrap();
}

#[test]
fn bindings_require_each_child_alias_once_with_exact_aggregate_type() {
    let source = r#"package types
block cell(io: bits[2][2], other: bits[2][2]) {
  ext_inout_net tied(bits[2][2])
  io: () = ext_inout_port(name=io, net=tied, id=3)
  other: () = ext_inout_port(name=other, net=tied, id=4)
}
top block parent() {
  ext_inout_net bus(bits[2][2])
  instantiation a(block=cell, kind=block)
  first: () = ext_instantiation_inout(instantiation=a, port_name=io, net=bus, id=1)
  second: () = ext_instantiation_inout(instantiation=a, port_name=other, net=bus, id=2)
}
"#;
    verify(source).unwrap();
    for (from, to, expected) in [
        ("bus(bits[2][2])", "bus(bits[4])", "type bits[4]"),
        (
            "port_name=other",
            "port_name=io",
            "duplicate inout binding a.io",
        ),
        (
            "port_name=other",
            "port_name=unknown",
            "no block instance inout named a.unknown",
        ),
        ("net=bus, id=2", "net=io, id=2", "undeclared inout net 'io'"),
        (
            "second: () = ext_instantiation_inout(instantiation=a, port_name=other, net=bus, id=2)",
            "",
            "missing inout binding a.other",
        ),
    ] {
        let error = verify(&source.replace(from, to)).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn open_child_inout_requires_one_binding_with_the_public_port_type() {
    let source = r#"package open_child
block child(pad: bits[4]) {
  ext_inout_net pin(bits[4])
  terminal: () = ext_inout_port(name=pad, net=pin, id=1)
}
top block parent() {
  ext_inout_net bus(bits[4])
  instantiation u(block=child, kind=block)
  pin: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=2)
}
"#;
    verify(source).unwrap();
    for (from, to, expected) in [
        ("bus(bits[4])", "bus(bits[1])", "type bits[1], got bits[4]"),
        (
            "  pin: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=2)",
            "",
            "missing inout binding u.pad",
        ),
        (
            "id=2)",
            "id=2)\n  again: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=3)",
            "duplicate inout binding u.pad",
        ),
    ] {
        let error = verify(&source.replace(from, to)).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
}

#[test]
fn an_extern_parameter_cannot_be_bound_as_an_inout() {
    let source = r#"package foreign_port
fn foreign(pad: bits[1] id=1) -> bits[1] {
  ret pad: bits[1] = param(name=pad, id=1)
}
top block parent() {
  ext_inout_net bus(bits[1])
  instantiation u(foreign_function=foreign, kind=extern)
  pin: () = ext_instantiation_inout(instantiation=u, port_name=pad, net=bus, id=2)
}
"#;
    assert_eq!(
        verify(source),
        Err(VerifyError::BlockInvariantViolation {
            block: "parent".into(),
            reason: "no block instance inout named u.pad".into()
        })
    );
}

#[test]
fn public_inout_node_shape_and_header_membership_are_verified() {
    let source = r#"package open
top block boundary(io: bits[3]) {
  ext_inout_net pin(bits[3])
  terminal: () = ext_inout_port(name=io, net=pin, id=1)
}
"#;
    let original = Parser::new(source).parse_and_verify_package().unwrap();
    let pin = original
        .get_block("boundary")
        .unwrap()
        .get_inout_port("io")
        .unwrap();
    for (ports, expected) in [
        (vec![], "port node is missing from the block interface"),
        (
            vec![BlockPort::Inout(pin), BlockPort::Inout(pin)],
            "block port is listed more than once",
        ),
        (
            vec![BlockPort::Input(pin)],
            "block port direction does not match its node",
        ),
    ] {
        let mut package = original.clone();
        package.get_block_mut("boundary").unwrap().ports = ports;
        let error = verify_package(&package).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
    let mut package = original.clone();
    package
        .get_block_mut("boundary")
        .unwrap()
        .get_node_mut(pin)
        .ty = Type::Bits(3);
    let error = verify_package(&package).unwrap_err();
    assert!(
        error.to_string().contains("ext_inout_port result"),
        "{error}"
    );
    for ty in [Type::Bits(0), Type::Token] {
        let mut package = original.clone();
        let NodePayload::ExtInoutPort { port_type, .. } = &mut package
            .get_block_mut("boundary")
            .unwrap()
            .get_node_mut(pin)
            .payload
        else {
            unreachable!()
        };
        *port_type = ty;
        let error = verify_package(&package).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("inout port 'io' requires a nonempty, token-free type"),
            "{error}"
        );
    }
    let foreign_net = source.replace("net=pin,", "net=remote,").replace(
        "top block",
        r#"block other() {
  ext_inout_net remote(bits[3])
  read: bits[3] = ext_inout_read(net=remote, id=2)
}
top block"#,
    );
    assert_eq!(
        verify(&foreign_net),
        Err(VerifyError::BlockInvariantViolation {
            block: "boundary".into(),
            reason: "ext_inout_port node 1 undeclared inout net 'remote'".into(),
        })
    );
}

#[test]
fn malformed_net_declarations_are_rejected_even_without_accesses() {
    let source = r#"package declarations
top block top(io: bits[4], pad: bits[4]) {
  ext_inout_net bus(bits[4])
  io: () = ext_inout_port(name=io, net=bus, id=1)
  pad: () = ext_inout_port(name=pad, net=bus, id=2)
}
"#;
    let original = Parser::new(source).parse_and_verify_package().unwrap();
    for (name, ty) in [
        ("bus", Type::Bits(4)),
        ("", Type::Bits(4)),
        ("empty", Type::Bits(0)),
        (
            "tokens",
            Type::Tuple(vec![Box::new(Type::Bits(4)), Box::new(Type::Token)]),
        ),
    ] {
        let mut package = original.clone();
        package
            .get_block_mut("top")
            .unwrap()
            .inout_nets
            .push(InoutNet {
                name: name.into(),
                ty,
            });
        assert!(verify_package(&package).is_err(), "{name:?}");
    }
    // Header and net types have the same flat width, but different shapes.
    let mismatched_port = source.replace("io: bits[4]", "io: bits[2][2]");
    let error = verify(&mismatched_port).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("references net 'bus' of type bits[4], got bits[2][2]"),
        "{error}"
    );
    let mut package = original.clone();
    let block = package.get_block_mut("top").unwrap();
    let pad = block.get_inout_port("pad").unwrap();
    let NodePayload::ExtInoutPort { name, .. } = &mut block.get_node_mut(pad).payload else {
        unreachable!()
    };
    *name = "io".into();
    let error = verify_package(&package).unwrap_err();
    assert!(
        error.to_string().contains("duplicate block port name 'io'"),
        "{error}"
    );
    let mut package = original;
    package
        .get_block_mut("top")
        .unwrap()
        .ports
        .push(BlockPort::Inout(NodeRef { index: usize::MAX }));
    assert!(verify_package(&package).is_err());
}

#[test]
fn local_reads_and_driver_match_the_declared_net_type() {
    let source = r#"package local
top block pads(io: bits[4], data: bits[4], oe: bits[1]) {
  ext_inout_net bus(bits[4])
  io: () = ext_inout_port(name=io, net=bus, id=6)
  data: bits[4] = input_port(name=data, id=1)
  oe: bits[1] = input_port(name=oe, id=2)
  read_a: bits[4] = ext_inout_read(net=bus, id=3)
  read_b: bits[4] = ext_inout_read(net=bus, id=4)
  drive: () = ext_inout_drive(data, oe, net=bus, id=5)
}
"#;
    verify(source).unwrap();
    // Ordinary inputs and net declarations have independent namespaces.
    verify(
        &source
            .replace("bus(", "data(")
            .replace("net=bus", "net=data"),
    )
    .unwrap();
    verify(&source.replace("drive(data, oe", "drive(read_a, oe")).unwrap();
    for (from, to) in [
        ("net=bus, id=4", "net=data, id=4"),
        ("net=bus, id=4", "net=io, id=4"),
        ("read_a: bits[4]", "read_a: bits[1]"),
        ("drive(data, oe", "drive(oe, oe"),
        ("drive(data, oe", "drive(data, data"),
        ("drive: ()", "drive: bits[4]"),
        (
            "read_b: bits[4] = ext_inout_read(",
            "read_b: () = ext_inout_drive(data, oe, ",
        ),
    ] {
        let invalid = source.replace(from, to);
        assert!(verify(&invalid).is_err(), "unexpectedly accepted {invalid}");
    }
}

#[test]
fn package_verification_rejects_malformed_child_inout_bindings() {
    let source = r#"package precheck
block child(a: bits[1], b: bits[1], sensed: bits[1]) {
  ext_inout_net wire(bits[1])
  a: () = ext_inout_port(name=a, net=wire, id=6)
  b: () = ext_inout_port(name=b, net=wire, id=7)
  read: bits[1] = ext_inout_read(net=wire, id=1)
  sensed: () = output_port(read, name=sensed, id=2)
}
top block parent() {
  ext_inout_net local(bits[1])
  instantiation c(block=child, kind=block)
  first: () = ext_instantiation_inout(instantiation=c, port_name=a, net=local, id=3)
  second: () = ext_instantiation_inout(instantiation=c, port_name=b, net=local, id=4)
  sense: bits[1] = instantiation_output(instantiation=c, port_name=sensed, id=5)
}
"#;
    for (from, to) in [
        ("net=local, id=3", "net=absent, id=3"),
        (
            "instantiation=c, port_name=b",
            "instantiation=absent, port_name=b",
        ),
        ("port_name=b, net=", "port_name=absent, net="),
        (
            "first: () = ext_instantiation_inout(instantiation=c, port_name=a, net=local, id=3)",
            "",
        ),
    ] {
        let malformed = source.replace(from, to);
        assert!(verify(&malformed).is_err(), "{malformed}");
    }
}
