// SPDX-License-Identifier: Apache-2.0

use xlsynth_g8r::aig_serdes::sequential2ir::sequential_gate_fn_to_pir_block_package;
use xlsynth_g8r::aig_sim::gate_sim::{self, Collect};
use xlsynth_g8r::aig_sim::sequential::{self, SequentialState};
use xlsynth_g8r::block2sequential::{
    block_ir_to_sequential_gate_fn, block_ir_to_sequential_gate_fn_with_controls,
    block_package_to_sequential_gate_fn, optimize_and_lower_bx_block,
};
use xlsynth_g8r::gatify::ir2gate::GatifyOptions;
use xlsynth_pir::IrBits;
use xlsynth_pir::ir_parser::{Parser, parse_xls_ir_package};

fn lower(block_ir: &str) -> xlsynth_g8r::aig::SequentialGateFn {
    block_ir_to_sequential_gate_fn(block_ir, GatifyOptions::all_opts_disabled())
        .expect("block lowering should succeed")
}

#[test]
fn gate_lowering_rejects_open_ports_and_single_child_connections() {
    let source = r#"package pads
block cell(io: bits[1]) {
  ext_inout_net isolated(bits[1])
  contact: () = ext_inout_port(name=io, net=isolated, id=2)
}
block wrapper() {
  ext_inout_net bus(bits[1])
  instantiation u(block=cell, kind=block)
  bind: () = ext_instantiation_inout(instantiation=u, port_name=io, net=bus, id=1)
}
"#;
    let mut package = Parser::new(source).parse_and_validate_package().unwrap();
    for (name, resource) in [
        ("cell", "ext_inout_net 'isolated'"),
        ("wrapper", "ext_inout_net 'bus'"),
    ] {
        package.set_top_block(name).unwrap();
        let error =
            block_package_to_sequential_gate_fn(&package, GatifyOptions::all_opts_disabled())
                .unwrap_err();
        assert_eq!(
            error,
            format!(
                "block2sequential: block inlining failed: block inlining: {resource} in '{name}' requires block-to-Verilog codegen"
            )
        );
    }
}

#[test]
fn bx_mapping_ignores_assertions_without_constraining_inputs_or_changing_the_source() {
    let source = r#"package example

top block monitor(x: bits[1], y: bits[1]) {
  x: bits[1] = input_port(name=x, id=1)
  t: token = after_all(id=2)
  assert.3: token = assert(t, x, message="check x", id=3)
  y: () = output_port(x, name=y, id=4)
}
"#;
    let package = parse_xls_ir_package(source).unwrap();
    let original = package.to_string();
    let design = optimize_and_lower_bx_block(&package, GatifyOptions::all_opts_disabled()).unwrap();
    assert_eq!(package.to_string(), original);
    for x in [false, true] {
        let result = gate_sim::eval(&design.transition, &[IrBits::bool(x)], Collect::None);
        assert_eq!(result.outputs, vec![IrBits::bool(x)]);
    }
}

#[test]
fn optimized_block_preserves_quoted_source_filenames() {
    let source = r#"package example

file_number 0 """quoted"directory\design.x"""

top block capture(clk: clock, x: bits[1], out: bits[1]) {
  reg q(bits[1])
  x: bits[1] = input_port(name=x, id=1)
  value: bits[1] = not(x, id=2, pos=[(0,1,2)])
  register_write.3: () = register_write(value, register=q, id=3)
  saved: bits[1] = register_read(register=q, id=4)
  out: () = output_port(saved, name=out, id=5)
}
"#;
    let package = parse_xls_ir_package(source).unwrap();
    let optimized = xlsynth::optimize_ir_text(&package.to_string(), "capture").unwrap();
    let optimized = Parser::new(&optimized).parse_xls_package().unwrap();
    assert_eq!(
        optimized.file_table.id_to_path,
        package.file_table.id_to_path
    );

    let design = optimize_and_lower_bx_block(&package, GatifyOptions::all_opts_disabled()).unwrap();
    assert_eq!(design.name, "capture");
    assert_eq!(design.registers[0].name, "q");
}

#[test]
fn lowers_combinational_block_without_registers_or_clock() {
    let block_ir = r#"package combinational

top block top(a: bits[1], b: bits[1], y: bits[1], z: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  b: bits[1] = input_port(name=b, id=2)
  and.3: bits[1] = and(a, b, id=3)
  not.4: bits[1] = not(and.3, id=4)
  y: () = output_port(and.3, name=y, id=5)
  z: () = output_port(not.4, name=z, id=6)
}
"#;

    let sequential = lower(block_ir);

    assert!(sequential.registers.is_empty());
    assert!(sequential.clock.is_none());
    assert_eq!(
        sequential
            .transition
            .inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>(),
        vec!["a", "b"]
    );
    assert_eq!(
        sequential
            .transition
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        vec!["y", "z"]
    );

    let result = gate_sim::eval(
        &sequential.transition,
        &[IrBits::bool(true), IrBits::bool(true)],
        Collect::None,
    );
    assert_eq!(
        result.outputs,
        vec![IrBits::bool(true), IrBits::bool(false)]
    );
}

#[test]
fn lowers_block_without_outputs_or_registers() {
    let block_ir = r#"package empty

top block top(a: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  not.2: bits[1] = not(a, id=2)
}
"#;

    let sequential = lower(block_ir);

    assert!(sequential.registers.is_empty());
    assert!(sequential.outputs.is_empty());
    assert!(sequential.clock.is_none());
    assert_eq!(
        sequential
            .transition
            .inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>(),
        vec!["a"]
    );
    assert!(sequential.transition.outputs.is_empty());

    let initial_state = SequentialState::from_register_values(&sequential, vec![]).unwrap();
    let trace = sequential::simulate(
        &sequential,
        &[vec![IrBits::bool(false)], vec![IrBits::bool(true)]],
        initial_state,
    )
    .unwrap();
    assert_eq!(trace.external_outputs(), &[vec![], vec![]]);
    assert!(trace.final_state().values().is_empty());
}

#[test]
fn lowers_interleaved_input_nodes_and_a_single_tuple_output_port() {
    let block_ir = r#"package aggregate

top block top(a: bits[2], out: (bits[2], bits[3]), b: bits[3]) {
  a: bits[2] = input_port(name=a, id=11)
  unused: bits[1] = literal(value=0, id=12)
  b: bits[3] = input_port(name=b, id=21)
  pair: (bits[2], bits[3]) = tuple(a, b, id=31)
  out: () = output_port(pair, name=out, id=41)
}
"#;
    let design = lower(block_ir);
    assert_eq!(design.inputs.len(), 2);
    assert_eq!(design.outputs.len(), 1);
    assert_eq!(design.transition.outputs[0].name, "out");
    for a in 0..4 {
        for b in 0..8 {
            let result = gate_sim::eval(
                &design.transition,
                &[
                    IrBits::make_ubits(2, a).unwrap(),
                    IrBits::make_ubits(3, b).unwrap(),
                ],
                Collect::None,
            );
            assert_eq!(
                result.outputs,
                vec![IrBits::make_ubits(5, (a << 3) | b).unwrap()]
            );
        }
    }
}

#[test]
fn preserves_aggregate_reset_bit_order() {
    let block_ir = r#"package array_reset
top block top(clk: clock, rst: bits[1], data: bits[8][2][2], out: bits[8][2][2]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg state(bits[8][2][2], reset_value=[[17, 34], [51, 68]])
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[8][2][2] = input_port(name=data, id=2)
  q: bits[8][2][2] = register_read(register=state, id=3)
  d: () = register_write(data, register=state, reset=rst, id=4)
  out: () = output_port(q, name=out, id=5)
}
"#;
    let logical =
        block_ir_to_sequential_gate_fn_with_controls(block_ir, GatifyOptions::all_opts_disabled())
            .unwrap();
    // Arrays put element zero in the least-significant packed slice.
    let expected = IrBits::make_ubits(32, 0x44332211).unwrap();
    assert_eq!(logical.registers[0].reset.as_ref().unwrap().value, expected);
    let legalized = logical.legalize_register_controls().unwrap();
    let result = gate_sim::eval(
        &legalized.transition,
        &[
            IrBits::bool(true),
            IrBits::make_ubits(32, 0).unwrap(),
            IrBits::make_ubits(32, 0xaabbccdd).unwrap(),
        ],
        Collect::None,
    );
    assert_eq!(
        result.outputs,
        vec![IrBits::make_ubits(32, 0xaabbccdd).unwrap(), expected]
    );
}

#[test]
fn output_port_unit_values_remain_usable_by_graph_nodes() {
    let block_ir = r#"package output_unit

top block top(x: bits[1], probe: bits[1], out: ((), bits[1])) {
  x: bits[1] = input_port(name=x, id=1)
  probe: () = output_port(x, name=probe, id=2)
  pair: ((), bits[1]) = tuple(probe, x, id=3)
  out: () = output_port(pair, name=out, id=4)
}
"#;
    let design = lower(block_ir);
    for value in [false, true] {
        let result = gate_sim::eval(&design.transition, &[IrBits::bool(value)], Collect::None);
        assert_eq!(
            result.outputs,
            vec![IrBits::bool(value), IrBits::bool(value)]
        );
    }
}

#[test]
fn lowers_register_load_enable_and_synchronous_reset_into_effective_d() {
    let block_ir = r#"package pipeline

top block pipe(clk: clock, rst: bits[1], data: bits[8], le: bits[1], out: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  reg state(bits[8], reset_value=3)
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[8] = input_port(name=data, id=2)
  le: bits[1] = input_port(name=le, id=3)
  state_q: bits[8] = register_read(register=state, id=4)
  add.5: bits[8] = add(state_q, data, id=5)
  state_d: () = register_write(add.5, register=state, load_enable=le, reset=rst, id=6)
  out: () = output_port(state_q, name=out, id=7)
}
"#;

    let logical =
        block_ir_to_sequential_gate_fn_with_controls(block_ir, GatifyOptions::all_opts_disabled())
            .unwrap();
    let register = &logical.registers[0];
    assert!(!register.enable.unwrap().active_low);
    assert!(register.reset.as_ref().unwrap().control.active_low);
    assert_eq!(
        register.reset.as_ref().unwrap().value,
        IrBits::make_ubits(8, 3).unwrap()
    );
    let raw = gate_sim::eval(
        &logical.transition,
        &[
            IrBits::bool(false),
            IrBits::make_ubits(8, 2).unwrap(),
            IrBits::bool(false),
            IrBits::make_ubits(8, 5).unwrap(),
        ],
        Collect::None,
    );
    // The disabled enable and asserted reset have not been applied to data.
    assert_eq!(
        raw.outputs[register.d.index()],
        IrBits::make_ubits(8, 7).unwrap()
    );

    let sequential = lower(block_ir);

    let clock = sequential.clock.as_ref().expect("clock");
    assert_eq!(clock.name, "clk");
    assert_eq!(
        sequential
            .transition
            .inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect::<Vec<_>>(),
        vec!["rst", "data", "le", "state__q"]
    );
    assert_eq!(
        sequential
            .transition
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        vec!["out", "state__d"]
    );

    let register = &sequential.registers[0];
    assert_eq!(register.name, "state");
    assert_eq!(register.q.index(), 3);
    assert_eq!(register.d.index(), 1);

    let reset_result = gate_sim::eval(
        &sequential.transition,
        &[
            IrBits::bool(false),
            IrBits::make_ubits(8, 2).unwrap(),
            IrBits::bool(true),
            IrBits::make_ubits(8, 5).unwrap(),
        ],
        Collect::None,
    );
    assert_eq!(
        reset_result.outputs,
        vec![
            IrBits::make_ubits(8, 5).unwrap(),
            IrBits::make_ubits(8, 3).unwrap(),
        ]
    );

    let held_result = gate_sim::eval(
        &sequential.transition,
        &[
            IrBits::bool(true),
            IrBits::make_ubits(8, 2).unwrap(),
            IrBits::bool(false),
            IrBits::make_ubits(8, 5).unwrap(),
        ],
        Collect::None,
    );
    assert_eq!(
        held_result.outputs,
        vec![
            IrBits::make_ubits(8, 5).unwrap(),
            IrBits::make_ubits(8, 5).unwrap(),
        ]
    );

    let enabled_result = gate_sim::eval(
        &sequential.transition,
        &[
            IrBits::bool(true),
            IrBits::make_ubits(8, 2).unwrap(),
            IrBits::bool(true),
            IrBits::make_ubits(8, 5).unwrap(),
        ],
        Collect::None,
    );
    assert_eq!(
        enabled_result.outputs,
        vec![
            IrBits::make_ubits(8, 5).unwrap(),
            IrBits::make_ubits(8, 7).unwrap(),
        ]
    );
}

#[test]
fn lowers_registers_after_inlining_block_instantiations() {
    let block_ir = r#"package hierarchical

block stage(clk: clock, data: bits[1], out: bits[1]) {
  reg state(bits[1])
  data: bits[1] = input_port(name=data, id=1)
  state_q: bits[1] = register_read(register=state, id=2)
  state_d: () = register_write(data, register=state, id=3)
  out: () = output_port(state_q, name=out, id=4)
}

top block top(clk: clock, data: bits[1], out: bits[1]) {
  instantiation s0(block=stage, kind=block)
  data: bits[1] = input_port(name=data, id=11)
  s0_out: bits[1] = instantiation_output(instantiation=s0, port_name=out, id=12)
  s0_in: () = instantiation_input(data, instantiation=s0, port_name=data, id=13)
  out: () = output_port(s0_out, name=out, id=14)
}
"#;

    let sequential = lower(block_ir);

    assert_eq!(sequential.registers.len(), 1);
    assert_eq!(sequential.registers[0].name, "s0__state");
    assert_eq!(sequential.clock.as_ref().expect("clock").name, "clk");
    assert_eq!(
        sequential.transition.outputs[1].name,
        "s0__state__d".to_string()
    );
}

#[test]
fn simulates_the_behavioral_model_for_an_external_block() {
    let block_ir = r#"package external_delay

block delay_model(clk: clock, rst: bits[1], data: bits[8], out: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  reg state(bits[8], reset_value=42)
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[8] = input_port(name=data, id=2)
  q: bits[8] = register_read(register=state, id=3)
  d: () = register_write(data, register=state, reset=rst, id=4)
  out: () = output_port(q, name=out, id=5)
}

top block top(clk: clock, rst: bits[1], data: bits[8], out: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  instantiation delay(block=delay_model, module_name=external_delay_cell, kind=behavioral_extern_block)
  rst: bits[1] = input_port(name=rst, id=11)
  data: bits[8] = input_port(name=data, id=12)
  delay_rst: () = instantiation_input(rst, instantiation=delay, port_name=rst, id=13)
  delay_data: () = instantiation_input(data, instantiation=delay, port_name=data, id=14)
  delay_out: bits[8] = instantiation_output(instantiation=delay, port_name=out, id=15)
  out: () = output_port(delay_out, name=out, id=16)
}
"#;

    let design =
        block_ir_to_sequential_gate_fn_with_controls(block_ir, GatifyOptions::all_opts_disabled())
            .unwrap();
    let byte = |value| IrBits::make_ubits(8, value).unwrap();
    let inputs = [
        vec![IrBits::bool(true), byte(2)],
        vec![IrBits::bool(false), byte(3)],
        vec![IrBits::bool(true), byte(5)],
    ];
    let state = SequentialState::from_register_values(&design, vec![byte(255)]).unwrap();
    let trace = sequential::simulate(&design, &inputs, state).unwrap();

    assert_eq!(
        trace.external_outputs(),
        &[vec![byte(255)], vec![byte(2)], vec![byte(42)]]
    );
    assert_eq!(trace.final_state().values(), &[byte(5)]);
}

#[test]
fn sequential_lowering_rejects_only_reachable_opaque_instances() {
    let source = r#"package opaque_lowering

block opaque_child() {
  instantiation leaf(module_name=vendor_cell, ports={}, kind=opaque_extern_block)
}

block wrapper() {
  instantiation child(block=opaque_child, kind=block)
}

top block independent(data: bits[1], out: bits[1]) {
  data: bits[1] = input_port(name=data, id=1)
  out: () = output_port(data, name=out, id=2)
}
"#;
    let mut package = Parser::new(source).parse_and_validate_package().unwrap();
    let options = GatifyOptions::all_opts_disabled();
    block_package_to_sequential_gate_fn(&package, options.clone()).unwrap();
    optimize_and_lower_bx_block(&package, options.clone()).unwrap();

    package.set_top_block("wrapper").unwrap();
    let expected = "opaque external block instance 'wrapper.child.leaf' of module 'vendor_cell' has no behavioral model";
    assert_eq!(
        block_package_to_sequential_gate_fn(&package, options.clone()).unwrap_err(),
        format!("block2sequential: {expected}")
    );
    assert_eq!(
        optimize_and_lower_bx_block(&package, options).unwrap_err(),
        expected
    );
}

#[test]
fn lowers_inlined_register_reset_with_compatible_explicit_metadata() {
    let block_ir = r#"package hierarchical_reset

block stage(clk: clock, local_rst: bits[1], data: bits[1], out: bits[1]) {
  #![reset(port="local_rst", asynchronous=false, active_low=true)]
  reg state(bits[1], reset_value=0)
  local_rst: bits[1] = input_port(name=local_rst, id=1)
  data: bits[1] = input_port(name=data, id=2)
  state_q: bits[1] = register_read(register=state, id=3)
  state_d: () = register_write(data, register=state, reset=local_rst, id=4)
  out: () = output_port(state_q, name=out, id=5)
}

top block top(clk: clock, rst: bits[1], data: bits[1], out: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  instantiation s0(block=stage, kind=block)
  rst: bits[1] = input_port(name=rst, id=11)
  data: bits[1] = input_port(name=data, id=12)
  s0_out: bits[1] = instantiation_output(instantiation=s0, port_name=out, id=13)
  s0_rst: () = instantiation_input(rst, instantiation=s0, port_name=local_rst, id=14)
  s0_data: () = instantiation_input(data, instantiation=s0, port_name=data, id=15)
  out: () = output_port(s0_out, name=out, id=16)
}
"#;

    let sequential = lower(block_ir);

    assert_eq!(sequential.registers[0].d.index(), 1);
    assert_eq!(
        sequential
            .transition
            .outputs
            .iter()
            .map(|output| output.name.as_str())
            .collect::<Vec<_>>(),
        vec!["out", "s0__state__d"]
    );
}

#[test]
fn rejects_inlined_registered_block_with_incompatible_explicit_clock() {
    let block_ir = r#"package hierarchical_clock

block stage(child_clk: clock, data: bits[1], out: bits[1]) {
  reg state(bits[1])
  data: bits[1] = input_port(name=data, id=1)
  state_q: bits[1] = register_read(register=state, id=2)
  state_d: () = register_write(data, register=state, id=3)
  out: () = output_port(state_q, name=out, id=4)
}

top block top(clk: clock, data: bits[1], out: bits[1]) {
  instantiation s0(block=stage, kind=block)
  data: bits[1] = input_port(name=data, id=11)
  s0_out: bits[1] = instantiation_output(instantiation=s0, port_name=out, id=12)
  s0_data: () = instantiation_input(data, instantiation=s0, port_name=data, id=13)
  out: () = output_port(s0_out, name=out, id=14)
}
"#;

    let error =
        block_ir_to_sequential_gate_fn(block_ir, GatifyOptions::all_opts_disabled()).unwrap_err();
    assert_eq!(
        error,
        "block2sequential: registered instantiated block 'stage' at 'top.s0' declares clock 'child_clk' incompatible with top clock 'clk'"
    );
}

#[test]
fn rejects_inlined_reset_block_with_incompatible_reset_behavior() {
    let block_ir = r#"package hierarchical_reset_mismatch

block stage(clk: clock, local_rst: bits[1], data: bits[1], out: bits[1]) {
  #![reset(port="local_rst", asynchronous=false, active_low=false)]
  reg state(bits[1], reset_value=0)
  local_rst: bits[1] = input_port(name=local_rst, id=1)
  data: bits[1] = input_port(name=data, id=2)
  state_q: bits[1] = register_read(register=state, id=3)
  state_d: () = register_write(data, register=state, reset=local_rst, id=4)
  out: () = output_port(state_q, name=out, id=5)
}

top block top(clk: clock, rst: bits[1], data: bits[1], out: bits[1]) {
  #![reset(port="rst", asynchronous=false, active_low=true)]
  instantiation s0(block=stage, kind=block)
  rst: bits[1] = input_port(name=rst, id=11)
  data: bits[1] = input_port(name=data, id=12)
  s0_out: bits[1] = instantiation_output(instantiation=s0, port_name=out, id=13)
  s0_rst: () = instantiation_input(rst, instantiation=s0, port_name=local_rst, id=14)
  s0_data: () = instantiation_input(data, instantiation=s0, port_name=data, id=15)
  out: () = output_port(s0_out, name=out, id=16)
}
"#;

    let error =
        block_ir_to_sequential_gate_fn(block_ir, GatifyOptions::all_opts_disabled()).unwrap_err();
    assert_eq!(
        error,
        "block2sequential: reset-bearing instantiated block 'stage' at 'top.s0' declares reset behavior (asynchronous=false, active_low=false) incompatible with top reset behavior (asynchronous=false, active_low=true)"
    );
}

#[test]
fn rejects_asynchronous_register_reset() {
    let block_ir = r#"package asynchronous_reset

top block top(clk: clock, rst: bits[1], data: bits[1], out: bits[1]) {
  #![reset(port="rst", asynchronous=true, active_low=false)]
  reg state(bits[1], reset_value=0)
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[1] = input_port(name=data, id=2)
  state_q: bits[1] = register_read(register=state, id=3)
  state_d: () = register_write(data, register=state, reset=rst, id=4)
  out: () = output_port(state_q, name=out, id=5)
}
"#;

    let error =
        block_ir_to_sequential_gate_fn(block_ir, GatifyOptions::all_opts_disabled()).unwrap_err();
    assert_eq!(
        error,
        "block2sequential: asynchronous reset is not supported for register 'state'"
    );
}

#[test]
fn rejects_register_reset_without_block_reset_metadata() {
    let block_ir = r#"package invalid_reset

top block top(clk: clock, rst: bits[1], data: bits[1], out: bits[1]) {
  reg state(bits[1], reset_value=0)
  rst: bits[1] = input_port(name=rst, id=1)
  data: bits[1] = input_port(name=data, id=2)
  state_q: bits[1] = register_read(register=state, id=3)
  state_d: () = register_write(data, register=state, reset=rst, id=4)
  out: () = output_port(state_q, name=out, id=5)
}
"#;

    let error =
        block_ir_to_sequential_gate_fn(block_ir, GatifyOptions::all_opts_disabled()).unwrap_err();
    assert_eq!(
        error,
        "parse block IR: ValidationError: block 'top' violates a resource invariant: register 'state' has a reset value but the block has no reset port"
    );
}

#[test]
fn sequential_to_block_roundtrip_preserves_folded_load_enable_logic() {
    let block_ir = r#"package pipeline

top block pipe(clk: clock, data: bits[1], le: bits[1], out: bits[1]) {
  reg state(bits[1])
  data: bits[1] = input_port(name=data, id=1)
  le: bits[1] = input_port(name=le, id=2)
  state_q: bits[1] = register_read(register=state, id=3)
  state_d: () = register_write(data, register=state, load_enable=le, id=4)
  out: () = output_port(state_q, name=out, id=5)
}
"#;
    let original = lower(block_ir);
    let emitted = sequential_gate_fn_to_pir_block_package(&original, "roundtrip")
        .unwrap()
        .to_string();
    assert!(emitted.contains("top block pipe(clk: clock"));
    assert!(emitted.contains("register_write("));
    assert!(!emitted.contains("load_enable="));
    let restored = lower(&emitted);

    for input_values in [
        [false, false, false],
        [true, false, false],
        [false, true, true],
        [true, true, false],
    ] {
        let inputs = input_values
            .into_iter()
            .map(IrBits::bool)
            .collect::<Vec<IrBits>>();
        let original_result = gate_sim::eval(&original.transition, &inputs, Collect::None);
        let restored_result = gate_sim::eval(&restored.transition, &inputs, Collect::None);
        assert_eq!(restored_result.outputs, original_result.outputs);
    }
}
