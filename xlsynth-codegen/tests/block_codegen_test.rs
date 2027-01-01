// SPDX-License-Identifier: Apache-2.0

use pretty_assertions::assert_eq;
#[allow(dead_code)]
#[path = "support/cases.rs"]
mod cases;
mod support;
use cases::*;
use std::collections::{BTreeMap, BTreeSet};
use xlsynth_codegen::{
    BlockCodegenError, BlockCodegenOptions, DEFAULT_MAX_RTL_EXPANSION_NODES, Layout,
    ModuleSimulationSignals, emit_system_verilog, emit_system_verilog_for_simulation,
    emit_system_verilog_with_register_names, inline_invokes_for_codegen,
    prepare_block_for_simulation,
};
use xlsynth_pir::block_inline::extract_modeled_block_hierarchy;
use xlsynth_pir::ir::{BlockReset, PackageMember};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_test_helpers::assert_valid_sv;
use xlsynth_vastly::LogicBit::{One, X, Zero};
use xlsynth_vastly::{
    FixtureRunner, LogicBit, Signedness, Value4, compile_combo_module, compile_pipeline_module,
    compile_pipeline_module_with_top, eval_combo, plan_combo_eval,
};

const SHARED_INOUT: &str = include_str!("goldens/block2sv/hierarchy/shared_inout.golden.ir");

#[test]
fn invalid_inout_bindings_fail_before_emission() {
    let source = SHARED_INOUT.split("// OPTIONS").next().unwrap();
    let link = "  left_link: () = ext_instantiation_inout(instantiation=left, port_name=io, net=bus, id=18)";
    let wrong_bindings = [
        (link, ""),
        (
            "instantiation=right, port_name=io",
            "instantiation=left, port_name=io",
        ),
        (
            "ext_instantiation_inout(instantiation=left",
            "ext_instantiation_inout(instantiation=absent",
        ),
        ("port_name=io, net=bus", "port_name=drive, net=bus"),
        ("port_name=io, net=bus", "port_name=io, net=left_data"),
        ("port_name=io, net=bus", "port_name=io, net=seen"),
        ("port_name=io, net=bus", "port_name=io, net=sample"),
        (
            "instantiation_input(left_data, instantiation=left, port_name=drive",
            "instantiation_input(left_data, instantiation=left, port_name=io",
        ),
        ("ext_inout_drive(drive, oe", "ext_inout_drive(drive, drive"),
    ];
    for (from, to) in wrong_bindings {
        let ir = source.replacen(from, to, 1);
        assert!(
            Parser::new(&ir).parse_and_validate_package().is_err(),
            "accepted {from} -> {to}"
        );
    }
}

#[test]
fn flat_codegen_accepts_sibling_inout_data_and_enable_feedback() {
    let source = SHARED_INOUT.split("// OPTIONS").next().unwrap();
    // The listener's ordinary output feeds a sibling's local driver on the same
    // net.
    let original = "  left_drive: () = instantiation_input(left_data, instantiation=left, port_name=drive, id=14)";
    let ir = source.replace(original, "").replace(
        "  seen: ()",
        &format!(
            "{}\n  seen: ()",
            original.replace("input(left_data", "input(sample")
        ),
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    emit_system_verilog(&package, &BlockCodegenOptions::default()).unwrap();

    let enable =
        "  left_enable: () = instantiation_input(left_oe, instantiation=left, port_name=oe, id=16)";
    let ir = source.replace(enable, "").replace(
        "  seen: ()",
        &format!(
            "  bit: bits[1] = bit_slice(sample, start=0, width=1, id=25)\n{}\n  seen: ()",
            enable.replace("input(left_oe", "input(bit")
        ),
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    emit_system_verilog(&package, &BlockCodegenOptions::default()).unwrap();
}

#[test]
fn register_breaks_an_inout_feedback_path() {
    let source = include_str!("goldens/block2sv/registers/registered_inout.golden.ir");
    let ir = source.replace(
        "register_write(data, register=data_reg",
        "register_write(pin, register=data_reg",
    );
    let package = Parser::new(&ir).parse_and_validate_package().unwrap();
    emit_system_verilog(&package, &BlockCodegenOptions::default()).unwrap();
    let pipeline = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..Default::default()
    };
    assert_eq!(
        emit_system_verilog(&package, &pipeline).unwrap_err(),
        BlockCodegenError::NotPipeline(
            "block `registered_pad` cannot use layout=pipeline with inout net `pin`; use layout=none"
                .into()
        )
    );
}

#[test]
fn pipeline_layout_rejects_a_wiring_only_child() {
    let ir = include_str!("goldens/block2sv/hierarchy/private_pin_modes.golden.ir");
    let package = Parser::new(ir).parse_and_validate_package().unwrap();
    let error = emit_system_verilog(
        &package,
        &BlockCodegenOptions {
            layout: Layout::Pipeline,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert_eq!(
        error,
        BlockCodegenError::NotPipeline(
            "block `contact` cannot use layout=pipeline with inout net `io`; use layout=none"
                .into()
        )
    );
}

#[test]
fn a_port_only_net_requires_flat_layout() {
    let ir = r#"package pins
top block probe(io: bits[1]) {
  ext_inout_net pin(bits[1])
  io: () = ext_inout_port(name=io, net=pin, id=1)
}"#;
    let package = Parser::new(ir).parse_and_validate_package().unwrap();
    let options = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..Default::default()
    };
    assert_eq!(
        emit_system_verilog(&package, &options).unwrap_err(),
        BlockCodegenError::NotPipeline(
            "block `probe` cannot use layout=pipeline with inout net `pin`; use layout=none".into()
        ),
    );
}

#[test]
fn flat_codegen_rejects_an_unused_net_even_when_a_port_has_the_same_name() {
    let ir = r#"package pins
top block unused(floating: bits[3]) {
  ext_inout_net floating(bits[3])
  ext_inout_net pin(bits[3])
  p: () = ext_inout_port(name=floating, net=pin, id=1)
}"#;
    let package = Parser::new(ir).parse_package().unwrap();
    assert_eq!(
        emit_system_verilog(&package, &BlockCodegenOptions::default()).unwrap_err(),
        BlockCodegenError::InvalidBlock(
            "block 'unused' violates a resource invariant: inout net 'floating' has no connections"
                .into()
        ),
    );
}

#[test]
fn inout_data_types_and_enables_are_checked() {
    let single = r#"package pads
top block cell_io(data: bits[4], oe: bits[1], io: bits[4]) {
  ext_inout_net pin(bits[4])
  pad: () = ext_inout_port(name=io, net=pin, id=4)
  data: bits[4] = input_port(name=data, id=1)
  oe: bits[1] = input_port(name=oe, id=2)
  drive: () = ext_inout_drive(data, oe, net=pin, id=3)
}"#;
    Parser::new(single).parse_and_validate_package().unwrap();
    for (old, new) in [
        ("ext_inout_drive(data, oe,", "ext_inout_drive(data,"),
        ("ext_inout_drive(data, oe,", "ext_inout_drive(data, oe, oe,"),
        ("ext_inout_drive(data, oe,", "ext_inout_drive(oe, oe,"),
        ("oe: bits[1]", "oe: bits[2]"),
        ("io: bits[4]", "io: bits[2][2]"),
        ("bits[4]", "bits[0]"),
        ("bits[4]", "(token, bits[4])"),
    ] {
        let ir = single.replace(old, new);
        assert!(
            Parser::new(&ir).parse_and_validate_package().is_err(),
            "accepted {ir}"
        );
    }
    // Equal flattened widths are insufficient when binding physical ports.
    let ir = include_str!("goldens/block2sv/hierarchy/private_pin_modes.golden.ir");
    let (contact, rest) = ir.split_once("\nblock forward").unwrap();
    let child_scalar = format!(
        "{}\nblock forward{rest}",
        contact.replace("bits[2][2]", "bits[4]")
    );
    let error = Parser::new(&child_scalar)
        .parse_and_validate_package()
        .unwrap_err();
    assert!(error.to_string().contains("references net"), "{error}");
}

#[test]
fn inout_projection_checks_only_the_selected_hierarchy() {
    let mut package = Parser::new(SHARED_INOUT)
        .parse_and_validate_package()
        .unwrap();
    let options = xlsynth_pir::block2fn::Block2FnOptions::default();
    assert!(
        xlsynth_pir::block2fn::block_package_to_fn(&package, &options)
            .unwrap_err()
            .contains("ext_inout_net")
    );
    let evaluation_error = xlsynth_pir::block_eval::BlockEvaluator::prepare(&package, "pads")
        .err()
        .expect("an inout pin cannot be evaluated");
    assert!(evaluation_error.to_string().contains("ext_inout_net"));
    assert!(xlsynth_pir::block_eval::BlockEvaluator::prepare(&package, "listener").is_ok());
    assert!(
        xlsynth_pir::block_transition::lower_block_transition(&package, "pad_cell")
            .err()
            .expect("an inout pin cannot be projected to a transition")
            .contains("ext_inout_net")
    );
    package.set_top_block("listener").unwrap();
    let function = xlsynth_pir::block2fn::block_package_to_fn(&package, &options).unwrap();
    assert_eq!(function.params.len(), 1);
}

#[test]
fn simple_passthrough_has_stable_exact_systemverilog() {
    assert_eq!(
        emit(PASSTHROUGH, &BlockCodegenOptions::default()),
        r#"module passthrough(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn top_selection_uses_the_marked_block() {
    let ir = r#"package public_top

block unused(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block selected(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=3)
  result: () = output_port(value, name=result, id=4)
}
"#;
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module selected(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn explicit_top_selection_overrides_the_package_top() {
    let ir = r#"package public_top

block alternate(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block marked(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=3)
  result: () = output_port(value, name=result, id=4)
}
"#;
    let options = BlockCodegenOptions {
        top: Some("alternate".to_owned()),
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit(ir, &options),
        r#"module alternate(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn sole_unmarked_block_is_selected_automatically() {
    let ir = PASSTHROUGH.replace("top block", "block");
    assert_eq!(
        emit(&ir, &BlockCodegenOptions::default()),
        emit(PASSTHROUGH, &BlockCodegenOptions::default())
    );
}

#[test]
fn missing_requested_top_has_actionable_error() {
    let options = BlockCodegenOptions {
        top: Some("missing".to_owned()),
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit_system_verilog(&package(PASSTHROUGH), &options),
        Err(BlockCodegenError::TopSelection(
            "requested top block `missing` does not exist".to_owned()
        ))
    );
}

#[test]
fn ambiguous_unmarked_top_has_actionable_error() {
    let ir = r#"package public_top

block first(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

block second(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=3)
  result: () = output_port(value, name=result, id=4)
}
"#;
    assert_eq!(
        emit_system_verilog(&package(ir), &BlockCodegenOptions::default()),
        Err(BlockCodegenError::TopSelection(
            "package contains multiple blocks (first, second) without a block top; specify --top"
                .to_owned()
        ))
    );
}

#[test]
fn function_only_package_reports_missing_block() {
    let ir = r#"package public_functions

top fn identity(value: bits[8] id=1) -> bits[8] {
  ret value: bits[8] = param(name=value, id=1)
}
"#;
    assert_eq!(
        emit_system_verilog(&package(ir), &BlockCodegenOptions::default()),
        Err(BlockCodegenError::TopSelection(
            "package contains no block suitable for SystemVerilog generation".to_owned()
        ))
    );
}

#[test]
fn top_module_name_can_be_overridden_without_changing_behavior() {
    let options = BlockCodegenOptions {
        module_name: Some("renamed_block".to_owned()),
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit(PASSTHROUGH, &options),
        r#"module renamed_block(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn top_module_name_override_cannot_collide_with_a_transitive_child() {
    let options = BlockCodegenOptions {
        module_name: Some("child".to_owned()),
        ..BlockCodegenOptions::default()
    };
    match emit_system_verilog(&package(HIERARCHY), &options) {
        Err(BlockCodegenError::InvalidBlock(message)) => {
            assert!(
                message.contains("child") && message.contains("module"),
                "collision error must identify the conflicting module: {message}"
            );
        }
        other => panic!("module-name collision must produce an actionable error: {other:?}"),
    }
}

#[test]
fn top_module_name_override_cannot_begin_with_a_dollar() {
    let options = BlockCodegenOptions {
        module_name: Some("$bad".to_owned()),
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit_system_verilog(&package(PASSTHROUGH), &options),
        Err(BlockCodegenError::InvalidBlock(
            "invalid SystemVerilog module identifier `$bad`: identifier is reserved, malformed, or requires escaping"
                .to_owned()
        ))
    );
}

#[test]
fn top_module_name_override_can_contain_an_embedded_dollar() {
    let options = BlockCodegenOptions {
        module_name: Some("public$block".to_owned()),
        ..BlockCodegenOptions::default()
    };
    let generated = emit(PASSTHROUGH, &options);
    assert!(generated.starts_with("module public$block(\n"));
}

#[test]
fn repeated_emission_is_byte_for_byte_deterministic() {
    let parsed = package(ADD);
    let options = BlockCodegenOptions::default();
    let reference = emit_system_verilog(&parsed, &options).unwrap();
    for _ in 0..32 {
        assert_eq!(emit_system_verilog(&parsed, &options).unwrap(), reference);
    }
    let reparsed = package(&parsed.to_string());
    assert_eq!(emit_system_verilog(&reparsed, &options).unwrap(), reference);
}

#[test]
fn interleaved_clock_and_port_order_are_preserved() {
    let ir = r#"package public_ports

top block ordered(data: bits[8], result: bits[8], clk: clock, enable: bits[1]) {
  reg state(bits[8])
  data: bits[8] = input_port(name=data, id=1)
  enable: bits[1] = input_port(name=enable, id=2)
  write_state: () = register_write(data, register=state, load_enable=enable, id=3)
  read_state: bits[8] = register_read(register=state, id=4)
  result: () = output_port(read_state, name=result, id=5)
}
"#;
    let generated = emit(ir, &BlockCodegenOptions::default());
    assert_eq!(
        generated.lines().take(6).collect::<Vec<_>>(),
        [
            "module ordered(",
            "  input logic [7:0] data,",
            "  output logic [7:0] result,",
            "  input logic clk,",
            "  input logic enable",
            ");",
        ]
    );
}

#[test]
fn optional_systemverilog_port_types_can_be_preserved_or_flattened() {
    let ir = r#"package public_types

top block typed(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, sv_type="types::input_t", id=1)
  result: () = output_port(value, name=result, sv_type="types::output_t", id=2)
}
"#;
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module typed(
  input types::input_t value,
  output types::output_t result
);
  logic [7:0] value__1;
  assign value__1 = value;
  assign result = types::output_t'(value__1);
endmodule
"#
    );
    let flattened = BlockCodegenOptions {
        emit_sv_types: false,
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit(ir, &flattened),
        r#"module typed(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn reserved_systemverilog_port_names_are_rejected_clearly() {
    let ir = r#"package public_names

top block public_block(initial: bits[8], result: bits[8]) {
  initial: bits[8] = input_port(name=initial, id=1)
  result: () = output_port(initial, name=result, id=2)
}
"#;
    assert_stock_xls_accepts(ir);
    let block = package(ir);
    let options = BlockCodegenOptions::default();
    let error = emit_system_verilog(&block, &options).unwrap_err();
    assert_eq!(
        emit_system_verilog_for_simulation(&block, &options).unwrap_err(),
        error
    );
    assert_eq!(
        error,
        BlockCodegenError::InvalidBlock(
            "invalid SystemVerilog port identifier `initial`: identifier is reserved, malformed, or requires escaping"
                .to_owned()
        )
    );
}

#[test]
fn invoked_function_names_can_be_systemverilog_keywords() {
    let ir = r#"package public_names

fn initial(value: bits[8] id=1) -> bits[8] {
  ret value: bits[8] = param(name=value, id=1)
}

top block caller(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=2)
  called: bits[8] = invoke(value, to_apply=initial, id=3)
  result: () = output_port(called, name=result, id=4)
}
"#;
    check_invoke_result(ir, &[("value", 8, 0x69)], 0x69);
}

#[test]
fn invoked_parameter_names_can_be_systemverilog_keywords() {
    let ir = r#"package public_names

fn helper(initial: bits[8] id=1) -> bits[8] {
  ret initial: bits[8] = param(name=initial, id=1)
}

top block caller(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=2)
  called: bits[8] = invoke(value, to_apply=helper, id=3)
  result: () = output_port(called, name=result, id=4)
}
"#;
    check_invoke_result(ir, &[("value", 8, 0xb7)], 0xb7);
}

#[test]
fn production_and_simulation_emit_identical_rtl_for_private_instance_names() {
    let ir = r#"package public_names

block child(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block parent(value: bits[8], output_: bits[0], result: bits[8]) {
  instantiation initial(block=child, kind=block)
  value: bits[8] = input_port(name=value, id=3)
  output_: bits[0] = input_port(name=output_, id=4)
  connected: () = instantiation_input(value, instantiation=initial, port_name=value, id=5)
  received: bits[8] = instantiation_output(instantiation=initial, port_name=result, id=6)
  result: () = output_port(received, name=result, id=7)
}
"#;
    assert_stock_xls_accepts(ir);
    // A keyword needs a legal spelling, a port takes precedence, and an
    // omitted port output_ leaves both direct and generated names available.
    for (name, expected) in [
        ("initial", "initial_"),
        ("output", "output_"),
        ("value", "value__1"),
        ("output_", "output_"),
    ] {
        let design = package(&ir.replace("initial", name));
        let legal = package(&ir.replace("initial", expected));
        for layout in [Layout::None, Layout::Pipeline] {
            let options = BlockCodegenOptions {
                layout,
                ..Default::default()
            };
            let production = emit_system_verilog(&design, &options).unwrap();
            let simulation = emit_system_verilog_for_simulation(&design, &options).unwrap();
            assert_eq!(production.system_verilog, simulation.system_verilog);
            assert_eq!(simulation.modules["parent"].instance_names[name], expected);
            assert_eq!(production, emit_system_verilog(&legal, &options).unwrap());
        }
    }
}

#[test]
fn instance_aliases_avoid_emitted_types_and_assertion_labels() {
    let ir = r#"package aliases
block child(arg: bits[1], result: bits[1]) {
  arg: bits[1] = input_port(name=arg, sv_type="data__1", id=1)
  result: () = output_port(arg, name=result, id=2)
}
top block parent(data: bits[1], result: bits[1]) {
  instantiation INSTANCE(block=child, kind=block)
  data: bits[1] = input_port(name=data, id=3)
  connected: () = instantiation_input(data, instantiation=INSTANCE, port_name=arg, id=4)
  received: bits[1] = instantiation_output(instantiation=INSTANCE, port_name=result, id=5)
  tok: token = after_all(id=6)
  check: token = assert(tok, data, message="check", label="data__2", id=7)
  result: () = output_port(received, name=result, id=8)
}
"#;
    // The port owns data, the child's input cast uses data__1, and the
    // assertion owns data__2 only when the statement is emitted.
    let design = package(&ir.replace("INSTANCE", "data"));
    for (emit_sv_types, emit_asserts, expected) in [
        (false, true, "data__1"),
        (true, false, "data__2"),
        (true, true, "data__3"),
    ] {
        let options = BlockCodegenOptions {
            emit_sv_types,
            emit_asserts,
            ..Default::default()
        };
        let legal = package(&ir.replace("INSTANCE", expected));
        assert_eq!(
            emit_system_verilog(&design, &options).unwrap(),
            emit_system_verilog(&legal, &options).unwrap(),
        );
        let simulation = emit_system_verilog_for_simulation(&design, &options).unwrap();
        assert_eq!(
            simulation.modules["parent"].instance_names["data"],
            expected
        );
    }
}

#[test]
fn zero_width_interface_ports_are_omitted() {
    let ir = r#"package public_empty

top block empty_ports(empty: bits[0], value: bits[8], empty_result: bits[0], result: bits[8]) {
  empty: bits[0] = input_port(name=empty, id=1)
  value: bits[8] = input_port(name=value, id=2)
  empty_result: () = output_port(empty, name=empty_result, id=3)
  result: () = output_port(value, name=result, id=4)
}
"#;
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module empty_ports(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn zero_width_sign_extension_agrees_with_upstream_validity() {
    let ir = r#"package public_empty

top block sign_extend_empty(empty: bits[0], result: bits[8]) {
  empty: bits[0] = input_port(name=empty, id=1)
  expanded: bits[8] = sign_ext(empty, new_bit_count=8, id=2)
  result: () = output_port(expanded, name=result, id=3)
}
"#;
    let upstream = xlsynth::IrPackage::parse_ir(ir, None);
    assert!(
        upstream.is_err(),
        "upstream XLS unexpectedly accepts sign extension without a sign bit"
    );
    assert!(
        Parser::new(ir).parse_and_verify_package().is_err(),
        "PIR accepted a zero-width sign extension that upstream XLS rejects"
    );
}

#[test]
fn arrays_of_empty_elements_disappear_without_affecting_live_values() {
    let ir = r#"package public_empty

top block empty_array(empty: bits[0][3], value: bits[8], ignored: bits[0][3], result: bits[8]) {
  empty: bits[0][3] = input_port(name=empty, id=1)
  value: bits[8] = input_port(name=value, id=2)
  ignored: () = output_port(empty, name=ignored, id=3)
  result: () = output_port(value, name=result, id=4)
}
"#;
    assert_stock_xls_accepts(ir);
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module empty_array(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn fully_empty_nested_aggregates_disappear_from_the_interface() {
    let ir = r#"package public_empty

top block empty_nested(empty: (bits[0], ((), bits[0][3])), value: bits[8], ignored: (bits[0], ((), bits[0][3])), result: bits[8]) {
  empty: (bits[0], ((), bits[0][3])) = input_port(name=empty, id=1)
  value: bits[8] = input_port(name=value, id=2)
  ignored: () = output_port(empty, name=ignored, id=3)
  result: () = output_port(value, name=result, id=4)
}
"#;
    assert_stock_xls_accepts(ir);
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module empty_nested(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn zero_width_register_with_reset_and_enable_is_omitted() {
    let ir = r#"package public_empty

top block empty_register(clk: clock, rst: bits[1], enable: bits[1], empty: bits[0], value: bits[8], result: bits[8]) {
  #![reset(port="rst", asynchronous=true, active_low=false)]
  reg state(bits[0], reset_value=0)
  rst: bits[1] = input_port(name=rst, id=1)
  enable: bits[1] = input_port(name=enable, id=2)
  empty: bits[0] = input_port(name=empty, id=3)
  value: bits[8] = input_port(name=value, id=4)
  current: bits[0] = register_read(register=state, id=5)
  state_write: () = register_write(empty, register=state, load_enable=enable, reset=rst, id=6)
  result: () = output_port(value, name=result, id=7)
}
"#;
    assert_stock_xls_accepts(ir);
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module empty_register(
  input logic clk,
  input logic rst,
  input logic enable,
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
"#
    );
}

#[test]
fn empty_block_emits_valid_module() {
    let ir = "package public_empty\n\ntop block empty() {\n}\n";
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        "module empty;\n\nendmodule\n"
    );
}

#[test]
fn wide_array_slices_keep_generated_source_compact() {
    let ir = r#"package public_arrays

top block wide_slice(values: bits[8][4], start: bits[3], result: bits[8][64]) {
  values: bits[8][4] = input_port(name=values, id=1)
  start: bits[3] = input_port(name=start, id=2)
  selected: bits[8][64] = array_slice(values, start, width=64, id=3)
  result: () = output_port(selected, name=result, id=4)
}
"#;
    assert_stock_xls_accepts(ir);
    let generated = emit(ir, &BlockCodegenOptions::default());
    assert_eq!(generated.matches("for (genvar ").count(), 1);
    assert!(
        generated.len() < 1_200,
        "wide slices should use one generated element loop, not expanded assignments: {} bytes\n{generated}",
        generated.len()
    );
}

#[test]
fn wide_array_updates_keep_generated_source_compact() {
    let make_ir = |count: usize| {
        format!(
            r#"package public_arrays

top block update(values: bits[8][{count}], index: bits[9], replacement: bits[8], result: bits[8][{count}]) {{
  values: bits[8][{count}] = input_port(name=values, id=1)
  index: bits[9] = input_port(name=index, id=2)
  replacement: bits[8] = input_port(name=replacement, id=3)
  updated: bits[8][{count}] = array_update(values, replacement, indices=[index], id=4)
  result: () = output_port(updated, name=result, id=5)
}}
"#
        )
    };
    let small = emit(&make_ir(4), &BlockCodegenOptions::default());
    let large = emit(&make_ir(256), &BlockCodegenOptions::default());
    assert_eq!(large.matches("for (genvar ").count(), 1);
    assert!(
        large.len() < small.len() + 100,
        "generated updates should grow only with printed widths and bounds: small={} bytes, large={} bytes",
        small.len(),
        large.len()
    );
}

#[test]
fn multiple_register_writes_are_rejected_for_every_layout() {
    let ir = multiwrite_register_ir(None);
    assert_stock_xls_accepts(&ir);
    let parsed = Parser::new(&ir)
        .parse_and_verify_package()
        .expect("PIR permits multiple load-enabled writes to one register");
    for layout in [Layout::None, Layout::Pipeline] {
        let error = emit_system_verilog(
            &parsed,
            &BlockCodegenOptions {
                layout,
                ..BlockCodegenOptions::default()
            },
        )
        .expect_err("multiple register writes must not emit ambiguous SystemVerilog");
        assert_eq!(
            error.to_string(),
            "register `state` in block `multiwrite` requires exactly one write, found 2",
            "layout={layout:?}"
        );
    }
}

#[test]
fn multiple_register_writes_are_rejected_with_every_reset_configuration() {
    for asynchronous in [false, true] {
        for active_low in [false, true] {
            let ir = multiwrite_register_ir(Some((asynchronous, active_low)));
            assert_stock_xls_accepts(&ir);
            let parsed = Parser::new(&ir)
                .parse_and_verify_package()
                .expect("PIR permits multiple load-enabled writes with matching resets");
            for layout in [Layout::None, Layout::Pipeline] {
                let error = emit_system_verilog(
                    &parsed,
                    &BlockCodegenOptions {
                        layout,
                        ..BlockCodegenOptions::default()
                    },
                )
                .expect_err("reset metadata cannot make multiple register writes unambiguous");
                assert_eq!(
                    error.to_string(),
                    "register `state` in block `multiwrite` requires exactly one write, found 2",
                    "layout={layout:?}, asynchronous={asynchronous}, active_low={active_low}"
                );
            }
        }
    }
}

#[test]
fn asynchronous_resets_use_the_correct_reset_edge_and_priority() {
    for active_low in [false, true] {
        let ir = register_ir(true, active_low, false);
        let generated = emit(&ir, &BlockCodegenOptions::default());
        let edge = generated
            .lines()
            .find(|line| line.trim_start().starts_with("always_ff"))
            .expect("asynchronous register must have a clocked process");
        let expected_edge = if active_low {
            "  always_ff @ (posedge clk or negedge rst_n) begin"
        } else {
            "  always_ff @ (posedge clk or posedge rst) begin"
        };
        assert_eq!(edge, expected_edge);
        let condition = generated
            .lines()
            .find(|line| line.trim_start().starts_with("if ("))
            .expect("resettable register must check reset before enable");
        let expected_condition = if active_low {
            "    if (!rst_n) begin"
        } else {
            "    if (rst) begin"
        };
        assert_eq!(condition, expected_condition);
    }
}

#[test]
fn register_writes_keep_their_own_reset_operands() {
    let ir = r#"package public_derived_reset

top block derived_reset(clk: clock, rst: bits[1], gate: bits[1], data: bits[8], direct_out: bits[8], gated_out: bits[8]) {
  #![reset(port="rst", asynchronous=false, active_low=false)]
  reg direct(bits[8], reset_value=0)
  reg gated(bits[8], reset_value=1)
  rst: bits[1] = input_port(name=rst, id=1)
  gate: bits[1] = input_port(name=gate, id=2)
  data: bits[8] = input_port(name=data, id=3)
  direct_q: bits[8] = register_read(register=direct, id=4)
  gated_q: bits[8] = register_read(register=gated, id=5)
  gated_reset: bits[1] = and(rst, gate, id=6)
  direct_d: () = register_write(data, register=direct, reset=rst, id=7)
  gated_d: () = register_write(data, register=gated, reset=gated_reset, id=8)
  direct_out: () = output_port(direct_q, name=direct_out, id=9)
  gated_out: () = output_port(gated_q, name=gated_out, id=10)
}
"#;
    assert_stock_xls_accepts(ir);
    let generated = emit(ir, &BlockCodegenOptions::default());
    assert_eq!(generated.matches("always_ff @ (posedge clk)").count(), 2);
    assert!(generated.contains("if (rst) begin"));
    assert!(generated.contains("assign gated_reset = rst & gate;"));
    assert!(generated.contains("if (gated_reset) begin"));
    assert_eq!(generated.matches("if (rst) begin").count(), 1);
}

#[test]
fn backend_rejects_a_declared_register_without_a_read() {
    let ir = r#"package public_invalid_register

top block missing_read(clk: clock, value: bits[8], result: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  written: () = register_write(value, register=state, id=2)
    result: () = output_port(value, name=result, id=3)
}
"#;
    assert!(xlsynth::IrPackage::parse_ir(ir, None).is_err());
    let package = Parser::new(ir).parse_package().unwrap();
    match emit_system_verilog(&package, &BlockCodegenOptions::default()) {
        Err(BlockCodegenError::InvalidBlock(message)) => {
            assert!(
                message.contains("state") && message.contains("read"),
                "missing-read diagnostic must identify the register: {message}"
            );
        }
        other => panic!("missing register_read must be rejected: {other:?}"),
    }
}

#[test]
fn backend_rejects_a_declared_register_without_a_write() {
    let ir = r#"package public_invalid_register

top block missing_write(clk: clock, value: bits[8], result: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  current: bits[8] = register_read(register=state, id=2)
  result: () = output_port(current, name=result, id=3)
}
"#;
    assert!(xlsynth::IrPackage::parse_ir(ir, None).is_err());
    let parsed = Parser::new(ir).parse_package().unwrap();
    match emit_system_verilog(&parsed, &BlockCodegenOptions::default()) {
        Err(BlockCodegenError::InvalidBlock(message)) => {
            assert!(
                message.contains("state") && message.contains("write"),
                "missing-write diagnostic must identify the register: {message}"
            );
        }
        other => panic!("missing register_write must be rejected: {other:?}"),
    }
}

#[test]
fn backend_rejects_reset_metadata_that_does_not_reference_an_input_port() {
    let ir = r#"package public_invalid_reset

top block missing_reset(clk: clock, value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}
"#;
    let mut parsed = package(ir);
    let PackageMember::Block(block) = &mut parsed.members[0] else {
        panic!("expected block");
    };
    block.reset = Some(BlockReset {
        port: block.get_output_port("result").unwrap(),
        asynchronous: false,
        active_low: false,
    });
    match emit_system_verilog(&parsed, &BlockCodegenOptions::default()) {
        Err(BlockCodegenError::InvalidBlock(message)) => {
            assert!(
                message.contains("reset") && message.contains("result"),
                "missing-reset diagnostic must identify the port: {message}"
            );
        }
        other => panic!("missing reset input must be rejected: {other:?}"),
    }
}

#[test]
fn backend_rejects_resettable_register_without_block_reset_metadata() {
    let ir = register_ir(false, false, false).replace(
        "  #![reset(port=\"rst\", asynchronous=false, active_low=false)]\n",
        "",
    );
    assert!(xlsynth::IrPackage::parse_ir(&ir, None).is_err());
    let parsed = Parser::new(&ir).parse_package().unwrap();
    match emit_system_verilog(&parsed, &BlockCodegenOptions::default()) {
        Err(BlockCodegenError::InvalidBlock(message)) => {
            assert!(
                message.contains("state") && message.contains("reset"),
                "missing block reset must identify its state register: {message}"
            );
        }
        other => panic!("resettable register without block reset must be rejected: {other:?}"),
    }
}

#[test]
fn pipeline_layout_exposes_every_reconstructed_stage() {
    let options = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..BlockCodegenOptions::default()
    };
    let generated = emit(PIPELINE, &options);
    let stages = generated
        .lines()
        .filter(|line| line.trim_start().starts_with("// ===== Pipe stage"))
        .collect::<Vec<_>>();
    assert_eq!(
        stages,
        ["  // ===== Pipe stage 0:", "  // ===== Pipe stage 1:",]
    );
    let register_sections = generated
        .lines()
        .filter(|line| line.trim_start().starts_with("// Registers for pipe stage"))
        .collect::<Vec<_>>();
    assert_eq!(
        register_sections,
        [
            "  // Registers for pipe stage 0:",
            "  // Registers for pipe stage 1:",
        ]
    );
}

#[test]
fn constant_data_does_not_hide_register_enable_feedback_or_dynamic_bypasses() {
    let constant =
        pipeline_with_shared_data_ir("  shared: bits[8] = literal(value=90, id=5)", "dead");
    let feedback = constant.replace("bit_slice(r0_q,", "bit_slice(r1_q,");
    let bypass = pipeline_with_shared_data_ir("  shared: bits[8] = identity(data, id=5)", "dead");
    let options = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..Default::default()
    };
    for ir in [feedback, bypass] {
        assert_stock_xls_accepts(&ir);
        emit(&ir, &BlockCodegenOptions::default());
        assert!(matches!(
            emit_system_verilog(&package(&ir), &options),
            Err(BlockCodegenError::NotPipeline(_))
        ));
    }
}

#[test]
fn combinational_child_remains_between_its_parent_register_stages() {
    let ir = child_pipeline_ir(false);
    assert_stock_xls_accepts(&ir);
    let generated = emit(
        &ir,
        &BlockCodegenOptions {
            layout: Layout::Pipeline,
            ..BlockCodegenOptions::default()
        },
    );
    assert_eq!(
        pipeline_stage_comments(&generated, "parent"),
        ["  // ===== Pipe stage 0:", "  // ===== Pipe stage 1:"]
    );
}

#[test]
fn registered_child_adds_its_latency_between_parent_register_stages() {
    let ir = child_pipeline_ir(true);
    assert_stock_xls_accepts(&ir);
    let generated = emit(
        &ir,
        &BlockCodegenOptions {
            layout: Layout::Pipeline,
            ..BlockCodegenOptions::default()
        },
    );
    assert_eq!(
        pipeline_stage_comments(&generated, "child"),
        ["  // ===== Pipe stage 0:"]
    );
    assert_eq!(
        pipeline_stage_comments(&generated, "parent"),
        [
            "  // ===== Pipe stage 0:",
            "  // ===== Pipe stage 1:",
            "  // ===== Pipe stage 2:",
        ],
        "generated heterogeneous hierarchy:\n{generated}"
    );
}

#[test]
fn heterogeneous_child_outputs_keep_their_individual_pipeline_latencies() {
    // The parent's faststate and the child's delayed register capture the same
    // cycle. Both reach slowstate at stage 2 when the callee uses both inputs.
    let ir = r#"package public_hierarchy

fn sum(lhs: bits[8] id=18, rhs: bits[8] id=19) -> bits[8] {
  ret total: bits[8] = add(lhs, rhs, id=20)
}

block child(clk: clock, value: bits[8], bias: bits[8], fast: bits[8], slow: bits[8]) {
  reg delayed(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  bias: bits[8] = input_port(name=bias, id=21)
  delayed_write: () = register_write(value, register=delayed, id=2)
  delayed_read: bits[8] = register_read(register=delayed, id=3)
  fast: () = output_port(value, name=fast, id=4)
  combined: bits[8] = invoke(delayed_read, bias, to_apply=sum, id=22)
  slow: () = output_port(combined, name=slow, id=5)
}

top block parent(clk: clock, value: bits[8], fast: bits[8], slow: bits[8]) {
  reg incoming(bits[8])
  reg faststate(bits[8])
  reg slowstate(bits[8])
  instantiation component(block=child, kind=block)
  value: bits[8] = input_port(name=value, id=6)
  incoming_write: () = register_write(value, register=incoming, id=7)
  incoming_read: bits[8] = register_read(register=incoming, id=8)
  connected: () = instantiation_input(incoming_read, instantiation=component, port_name=value, id=9)
  fast_value: bits[8] = instantiation_output(instantiation=component, port_name=fast, id=10)
  slow_value: bits[8] = instantiation_output(instantiation=component, port_name=slow, id=11)
  fast_write: () = register_write(fast_value, register=faststate, id=12)
  fast_read: bits[8] = register_read(register=faststate, id=13)
  bias_input: () = instantiation_input(fast_read, instantiation=component, port_name=bias, id=23)
  slow_write: () = register_write(slow_value, register=slowstate, id=14)
  slow_read: bits[8] = register_read(register=slowstate, id=15)
  fast: () = output_port(fast_read, name=fast, id=16)
  slow: () = output_port(slow_read, name=slow, id=17)
}
"#;
    // Ignoring bias leaves one live input for two distinct output values.
    for expression in ["add(lhs, rhs, id=20)", "identity(lhs, id=20)"] {
        let source = ir.replace("add(lhs, rhs, id=20)", expression);
        assert_stock_xls_accepts(&source);
        let expanded = inline_invokes_for_codegen(package(&source), None).unwrap();
        let generated = support::TestRtl::emit(
            &expanded,
            &BlockCodegenOptions {
                layout: Layout::Pipeline,
                ..BlockCodegenOptions::default()
            },
        );
        let (_, parent) = generated.split_once("module parent(").unwrap();
        let register_layout: Vec<_> = parent
            .lines()
            .map(str::trim)
            .filter(|line| {
                line.starts_with("// ===== Pipe stage")
                    || matches!(*line, "logic [7:0] faststate;" | "logic [7:0] slowstate;")
            })
            .collect();
        assert_eq!(
            register_layout,
            [
                "// ===== Pipe stage 0:",
                "// ===== Pipe stage 1:",
                "logic [7:0] faststate;",
                "// ===== Pipe stage 2:",
                "logic [7:0] slowstate;",
            ],
            "{expression}"
        );
    }
}

#[test]
fn opaque_child_feedback_remains_between_parent_register_stages() {
    let ir = r#"package public_external

#[ffi_proto("""code_template: "external_cell {fn} (.value({value}), .feedback({feedback}), .result({return}));"
""")]
fn external_identity(value: bits[8] id=1, feedback: bits[8] id=10) -> bits[8] {
  ret value: bits[8] = param(name=value, id=1)
}

block child(value: bits[8], result: bits[8]) {
  instantiation foreign_cell(foreign_function=external_identity, kind=extern)
  value: bits[8] = input_port(name=value, id=11)
  driven: () = instantiation_input(value, instantiation=foreign_cell, port_name=value, id=12)
  returned: bits[8] = instantiation_output(instantiation=foreign_cell, port_name=return, id=13)
  feedback: () = instantiation_input(returned, instantiation=foreign_cell, port_name=feedback, id=14)
  result: () = output_port(returned, name=result, id=15)
}

top block parent(clk: clock, value: bits[8], result: bits[8]) {
  reg before(bits[8])
  reg after(bits[8])
  instantiation component(block=child, kind=block)
  value: bits[8] = input_port(name=value, id=2)
  before_write: () = register_write(value, register=before, id=3)
  before_read: bits[8] = register_read(register=before, id=4)
  connected: () = instantiation_input(before_read, instantiation=component, port_name=value, id=5)
  received: bits[8] = instantiation_output(instantiation=component, port_name=result, id=6)
  after_write: () = register_write(received, register=after, id=7)
  after_read: bits[8] = register_read(register=after, id=8)
  result: () = output_port(after_read, name=result, id=9)
}
"#;
    // A foreign output may feed one of its own inputs. Its zero-delay cycle
    // must still propagate the child input's stage to the parent capture.
    let generated = emit(
        ir,
        &BlockCodegenOptions {
            layout: Layout::Pipeline,
            ..BlockCodegenOptions::default()
        },
    );
    assert_eq!(
        pipeline_stage_comments(&generated, "parent"),
        ["  // ===== Pipe stage 0:", "  // ===== Pipe stage 1:"]
    );
    let instances = generated
        .lines()
        .filter(|line| line.trim_start().starts_with("external_cell "))
        .collect::<Vec<_>>();
    assert_eq!(
        instances,
        ["  external_cell foreign_cell (.value(value), .feedback(returned), .result(returned));"]
    );
}

#[test]
fn feedback_registers_are_supported_flat_but_rejected_as_pipelines() {
    let ir = register_ir(false, false, true);
    emit(&ir, &BlockCodegenOptions::default());
    let options = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit_system_verilog(&package(&ir), &options),
        Err(BlockCodegenError::NotPipeline(
            "block `register_block` cannot use layout=pipeline: register feedback or uneven register layering prevents feed-forward stage reconstruction; use layout=none".to_owned()
        ))
    );
}

#[test]
fn hierarchy_emits_each_child_once_before_its_parent() {
    let generated = emit(HIERARCHY, &BlockCodegenOptions::default());
    let modules = generated
        .lines()
        .filter(|line| line.starts_with("module "))
        .collect::<Vec<_>>();
    assert_eq!(modules, ["module child(", "module parent("]);
    let instances = generated
        .lines()
        .filter(|line| line.starts_with("  child "))
        .collect::<Vec<_>>();
    assert_eq!(instances, ["  child left (", "  child right ("]);
}

#[test]
fn direct_emission_requires_inlined_calls_only_in_reachable_blocks() {
    let ir = r#"package selected_calls
fn passthrough(x: bits[1] id=1) -> bits[1] {
  ret x: bits[1] = param(name=x, id=1)
}
block caller() {
  zero: bits[1] = literal(value=0, id=2)
  unused: bits[1] = invoke(zero, to_apply=passthrough, id=3)
}
top block parent() {
  instantiation child(block=caller, kind=block)
}
block independent() {
}
"#;
    let parsed = package(ir);
    for layout in [Layout::None, Layout::Pipeline] {
        for top in ["parent", "caller", "independent"] {
            let options = BlockCodegenOptions {
                layout,
                top: Some(top.to_owned()),
                ..Default::default()
            };
            let result = emit_system_verilog(&parsed, &options);
            if top == "independent" {
                assert!(result.is_ok(), "{result:?}");
            } else {
                assert_eq!(
                    result.unwrap_err(),
                    BlockCodegenError::Unsupported(
                        "block `caller` contains an invoke of `passthrough`. Inline function calls before SystemVerilog emission.".into()
                    )
                );
            }
        }
    }
}

#[test]
fn child_function_dependencies_determine_whether_feedback_is_combinational() {
    let ir = r#"package invoked_child

fn invert(value: bits[8] id=1, ignored: bits[8] id=10) -> bits[8] {
  ret inverted: bits[8] = not(value, id=2)
}

block child(value: bits[8], feedback: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=3)
  feedback: bits[8] = input_port(name=feedback, id=11)
  negated: bits[8] = invoke(value, feedback, to_apply=invert, id=4)
  result: () = output_port(negated, name=result, id=5)
}

top block parent(value: bits[8], result: bits[8]) {
  instantiation leaf(block=child, kind=block)
  value: bits[8] = input_port(name=value, id=6)
  connected: () = instantiation_input(value, instantiation=leaf, port_name=value, id=7)
  received: bits[8] = instantiation_output(instantiation=leaf, port_name=result, id=8)
  returned: () = instantiation_input(received, instantiation=leaf, port_name=feedback, id=12)
  result: () = output_port(received, name=result, id=9)
}
"#;
    let parsed = inline_invokes_for_codegen(package(ir), None).unwrap();
    for layout in [Layout::None, Layout::Pipeline] {
        for top in ["parent", "child"] {
            let options = BlockCodegenOptions {
                layout,
                top: Some(top.to_owned()),
                ..BlockCodegenOptions::default()
            };
            let rtl = support::TestRtl::emit(&parsed, &options);
            let hierarchy: Vec<_> = rtl
                .lines()
                .filter(|line| {
                    line.starts_with("module ") || line.trim_start().starts_with("child leaf (")
                })
                .collect();
            if top == "parent" {
                assert_eq!(
                    hierarchy,
                    ["module child(", "module parent(", "  child leaf ("]
                );
            } else {
                assert_eq!(hierarchy, ["module child("]);
                check_combinational_output(&rtl, &[("value", 8, 0x6c), ("feedback", 8, 0)], 0x93);
            }
        }
    }
    // The same wiring becomes a real combinational loop when the callee
    // uses the argument driven by its own output.
    let cyclic =
        inline_invokes_for_codegen(package(&ir.replace("not(value,", "not(ignored,")), None)
            .unwrap();
    assert!(matches!(
        emit_system_verilog(&cyclic, &BlockCodegenOptions::default()),
        Err(BlockCodegenError::InvalidBlock(message))
            if message.contains("block `parent` contains a combinational cycle")
    ));
}

#[test]
fn registered_child_invokes_place_only_live_inputs_on_the_pipeline_path() {
    let ir = r#"package registered_child

fn compute(value: bits[8] id=1, feedback: bits[8] id=2) -> bits[8] {
  ret computed: bits[8] = not(value, id=3)
}

block child(clk: clock, value: bits[8], feedback: bits[8], result: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=4)
  feedback: bits[8] = input_port(name=feedback, id=5)
  computed: bits[8] = invoke(value, feedback, to_apply=compute, id=6)
  written: () = register_write(computed, register=state, id=7)
  current: bits[8] = register_read(register=state, id=8)
  result: () = output_port(current, name=result, id=9)
}

top block parent(clk: clock, value: bits[8], result: bits[8]) {
  reg before_child(bits[8])
  reg after_child(bits[8])
  instantiation leaf(block=child, kind=block)
  value: bits[8] = input_port(name=value, id=10)
  before_write: () = register_write(value, register=before_child, id=11)
  before_read: bits[8] = register_read(register=before_child, id=12)
  connected: () = instantiation_input(before_read, instantiation=leaf, port_name=value, id=13)
  received: bits[8] = instantiation_output(instantiation=leaf, port_name=result, id=14)
  returned: () = instantiation_input(received, instantiation=leaf, port_name=feedback, id=15)
  after_write: () = register_write(received, register=after_child, id=16)
  after_read: bits[8] = register_read(register=after_child, id=17)
  result: () = output_port(after_read, name=result, id=18)
}
"#;
    let pipeline = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..Default::default()
    };
    for (expression, expected, capture_stage) in [
        ("not(value, id=3)", [0x00, 0xcb], Some(2)),
        ("literal(value=90, id=3)", [0x5a, 0x5a], Some(1)),
        ("or(value, feedback, id=3)", [0xff, 0xff], None),
    ] {
        let source = ir.replace("not(value, id=3)", expression);
        assert_stock_xls_accepts(&source);
        let parsed = inline_invokes_for_codegen(package(&source), None).unwrap();
        let flat = support::TestRtl::emit(&parsed, &BlockCodegenOptions::default());
        // Vastly executes one module. Drive the emitted child's feedback port
        // from its last registered output, as it is wired in the parent.
        let child_rtl = flat.split_inclusive("endmodule").next().unwrap();
        let child = compile_pipeline_module(child_rtl).unwrap();
        let mut runner = FixtureRunner::new(&child).unwrap();
        let ports = runner.port_bindings();
        let value = ports.input_with_width("value", 8).unwrap();
        let feedback = ports.input_with_width("feedback", 8).unwrap();
        let mut previous = Value4::new(8, Signedness::Unsigned, vec![LogicBit::X; 8]);
        for (input, expected) in [0xff, 0x34].into_iter().zip(expected) {
            let cycle = runner
                .step_cycle_with_drive(&mut [], |drive| {
                    drive.set_u64(&value, input)?;
                    drive.set(&feedback, previous.clone())
                })
                .unwrap();
            assert_eq!(cycle.pre_outputs["result"], previous);
            previous = cycle.outputs["result"].clone();
            assert_eq!(previous.to_u64_if_known(), Some(expected), "{expression}");
        }

        let generated = emit_system_verilog(&parsed, &pipeline);
        if let Some(capture_stage) = capture_stage {
            let rtl = generated.unwrap().system_verilog;
            let (_, parent) = rtl.split_once("module parent(").unwrap();
            let register_stages: Vec<_> = parent
                .lines()
                .map(str::trim)
                .filter(|line| line.starts_with("// Registers for pipe stage"))
                .collect();
            assert_eq!(
                register_stages,
                [
                    "// Registers for pipe stage 0:",
                    &format!("// Registers for pipe stage {capture_stage}:")
                ],
                "{expression}"
            );
        } else {
            assert!(
                matches!(generated, Err(BlockCodegenError::NotPipeline(message)) if message.contains("block `parent`"))
            );
        }
    }
}

#[test]
fn nested_hierarchy_automatically_connects_parent_clocks() {
    let ir = r#"package public_hierarchy

block leaf(clk: clock, value: bits[8], result: bits[8]) {
  reg state(bits[8])
  value: bits[8] = input_port(name=value, id=1)
  written: () = register_write(value, register=state, id=2)
  current: bits[8] = register_read(register=state, id=3)
  result: () = output_port(current, name=result, id=4)
}

block middle(clk: clock, value: bits[8], result: bits[8]) {
  instantiation first(block=leaf, kind=block)
  instantiation second(block=leaf, kind=block)
  value: bits[8] = input_port(name=value, id=5)
  first_input: () = instantiation_input(value, instantiation=first, port_name=value, id=6)
  first_value: bits[8] = instantiation_output(instantiation=first, port_name=result, id=7)
  second_input: () = instantiation_input(first_value, instantiation=second, port_name=value, id=8)
  second_value: bits[8] = instantiation_output(instantiation=second, port_name=result, id=9)
  result: () = output_port(second_value, name=result, id=10)
}

top block parent(clk: clock, value: bits[8], result: bits[8]) {
  instantiation nested(block=middle, kind=block)
  value: bits[8] = input_port(name=value, id=11)
  connected: () = instantiation_input(value, instantiation=nested, port_name=value, id=12)
  received: bits[8] = instantiation_output(instantiation=nested, port_name=result, id=13)
  result: () = output_port(received, name=result, id=14)
}
"#;
    assert_stock_xls_accepts(ir);
    let generated = emit(ir, &BlockCodegenOptions::default());
    let modules = generated
        .lines()
        .filter(|line| line.starts_with("module "))
        .collect::<Vec<_>>();
    assert_eq!(
        modules,
        ["module leaf(", "module middle(", "module parent("]
    );
    let clocks = generated
        .lines()
        .filter(|line| line.trim() == ".clk(clk),")
        .count();
    assert_eq!(clocks, 3);
}

const MODEL_BACKED_EXTERN: &str =
    include_str!("goldens/block2sv/extern/model_backed_extern.golden.ir");

#[test]
fn pipeline_layout_rejects_reachable_external_blocks() {
    let child_source = MODEL_BACKED_EXTERN.replacen("top block wrapper", "block wrapper", 1);
    let nested_source = format!(
        r#"{child_source}
top block nested(clk: clock, reset: bits[1], data: bits[8], out: bits[8]) {{
  instantiation u(block=wrapper, kind=block)
  reset: bits[1] = input_port(name=reset, id=22)
  data: bits[8] = input_port(name=data, id=23)
  connected_reset: () = instantiation_input(reset, instantiation=u, port_name=parent_reset, id=24)
  connected_data: () = instantiation_input(data, instantiation=u, port_name=data, id=25)
  received: bits[8] = instantiation_output(instantiation=u, port_name=out, id=26)
  out: () = output_port(received, name=out, id=27)
}}
"#
    );
    let options = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..Default::default()
    };
    for source in [MODEL_BACKED_EXTERN, nested_source.as_str()] {
        assert_eq!(
            emit_system_verilog(&package(source), &options).unwrap_err(),
            BlockCodegenError::NotPipeline(
                "block `wrapper` cannot use layout=pipeline with external block instance `u_ext`; \
                 use layout=none"
                    .into()
            )
        );
    }
    let select_delay = BlockCodegenOptions {
        top: Some("delay".to_owned()),
        ..options
    };
    emit_system_verilog(&package(&nested_source), &select_delay).unwrap();
}

#[test]
fn external_block_module_name_cannot_shadow_generated_top() {
    let options = BlockCodegenOptions {
        module_name: Some("external_rtl".to_string()),
        ..BlockCodegenOptions::default()
    };
    let package = package(MODEL_BACKED_EXTERN);
    assert_eq!(
        emit_system_verilog(&package, &options),
        Err(BlockCodegenError::InvalidBlock(
            "external module `external_rtl` instantiated as `u_ext` in block `wrapper` \
             conflicts with a generated module"
                .to_string()
        ))
    );
}

#[test]
fn opaque_external_block_rejects_pipeline_layout() {
    let source = include_str!("goldens/block2sv/extern/opaque_extern.golden.ir");
    let options = BlockCodegenOptions {
        layout: Layout::Pipeline,
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit_system_verilog(&package(source), &options).unwrap_err(),
        BlockCodegenError::NotPipeline(
            "block `wrapper` cannot use layout=pipeline with external block instance `u`; \
             use layout=none"
                .into()
        )
    );
}

#[test]
fn opaque_external_module_name_cannot_shadow_generated_top() {
    let source = include_str!("goldens/block2sv/extern/opaque_extern.golden.ir");
    let options = BlockCodegenOptions {
        module_name: Some("vendor_peripheral".into()),
        ..BlockCodegenOptions::default()
    };
    assert_eq!(
        emit_system_verilog(&package(source), &options).unwrap_err(),
        BlockCodegenError::InvalidBlock(
            "external module `vendor_peripheral` instantiated as `u` in block `wrapper` \
             conflicts with a generated module"
                .into()
        )
    );
}

#[test]
fn generated_port_aliases_do_not_rename_external_ports_of_the_same_model() {
    // Only the right instance uses the generated module's renamed port.
    let source = SHARED_INOUT.replace("observed", "output").replace(
        "instantiation left(block=pad_cell, kind=block)",
        "instantiation left(block=pad_cell, module_name=vendor_pad, kind=behavioral_extern_block)",
    );
    assert_eq!(
        emit_system_verilog(&package(&source), &BlockCodegenOptions::default()).unwrap_err(),
        BlockCodegenError::InvalidBlock(
            "invalid SystemVerilog port identifier `output`: identifier is reserved, malformed, or requires escaping"
                .to_owned()
        )
    );
}

#[test]
fn default_external_module_name_cannot_shadow_generated_child() {
    let source = SHARED_INOUT.replacen(
        "instantiation left(block=pad_cell, kind=block)",
        "instantiation left(block=pad_cell, kind=behavioral_extern_block)",
        1,
    );
    assert_eq!(
        emit_system_verilog(&package(&source), &BlockCodegenOptions::default()).unwrap_err(),
        BlockCodegenError::InvalidBlock(
            "external module `pad_cell` instantiated as `left` in block `pads` \
             conflicts with a generated module"
                .into()
        )
    );
}

#[test]
fn external_model_requires_a_clock_for_its_clocked_child() {
    let ir = MODEL_BACKED_EXTERN.replace("block model(model_clk: clock, ", "block model(");
    assert_eq!(
        emit_system_verilog(&package(&ir), &BlockCodegenOptions::default()),
        Err(BlockCodegenError::InvalidBlock(
            "instance `u_delay` of block `delay` requires clock port `delay_clk`, \
             but parent block `model` has no clock"
                .to_string()
        ))
    );
}

#[test]
fn external_templates_substitute_function_names_and_connected_ports() {
    let generated = emit(EXTERNAL, &BlockCodegenOptions::default());
    let instances = generated
        .lines()
        .filter(|line| line.trim_start().starts_with("external_cell "))
        .collect::<Vec<_>>();
    assert_eq!(
        instances,
        ["  external_cell external_instance (.source(data), .destination(received));"]
    );
}

const EXTERNAL_FFI_ATTRIBUTE: &str = r#"#[ffi_proto("""code_template: "external_cell {fn} (.source({value}), .destination({return}));"
""")]"#;

#[test]
fn external_template_uses_the_effective_protobuf_field() {
    let expected = emit(EXTERNAL, &BlockCodegenOptions::default()).replace(
        ".destination(received));",
        r#".destination(received)); // "quoted" \n"#,
    );
    for attribute in [
        r#"#[ffi_proto("delay_ps: 1 code_template: 'external_cell {fn} (.source({value}), .destination({return})); // \"quoted\" \\n'")]"#,
        r#"#[ffi_proto("""code_template: "superseded instance"
""")]
#[ // code_template: "decoy in an IR comment"
ffi_proto("""
# code_template: "decoy in a protobuf comment"
delay_ps: 1
code_template: "external_cell {fn} " "(.source({value}), .destination({return})); // \"quoted\" \\n"
""")]"#,
    ] {
        let ir = EXTERNAL.replace(EXTERNAL_FFI_ATTRIBUTE, attribute);
        // Stock XLS parses the FFI function but cannot read the extern block it
        // emits.
        assert_stock_xls_accepts(ir.split_once("top block").unwrap().0);
        assert_eq!(emit(&ir, &BlockCodegenOptions::default()), expected);
    }
}

#[test]
fn external_templates_substitute_nested_aggregate_port_paths() {
    let ir = r#"package public_external

#[ffi_proto("""code_template: "external_pair {fn} (.low({pair.0}), .high({pair.1.0}), .result({return.1.0}));"
""")]
fn external_pair(pair: (bits[8], (bits[16])) id=1) -> (bits[8], (bits[16])) {
  ret pair: (bits[8], (bits[16])) = param(name=pair, id=1)
}

top block wrapper(low: bits[8], high: bits[16], result: bits[16]) {
  instantiation external_instance(foreign_function=external_pair, kind=extern)
  low: bits[8] = input_port(name=low, id=2)
  high: bits[16] = input_port(name=high, id=3)
  connected_low: () = instantiation_input(low, instantiation=external_instance, port_name=pair.0, id=4)
  connected_high: () = instantiation_input(high, instantiation=external_instance, port_name=pair.1.0, id=5)
  received: bits[16] = instantiation_output(instantiation=external_instance, port_name=return.1.0, id=6)
  result: () = output_port(received, name=result, id=7)
}
"#;
    let generated = emit(ir, &BlockCodegenOptions::default());
    let instances = generated
        .lines()
        .filter(|line| line.trim_start().starts_with("external_pair "))
        .collect::<Vec<_>>();
    assert_eq!(
        instances,
        ["  external_pair external_instance (.low(low), .high(high), .result(received));"]
    );
}

#[test]
fn external_function_without_code_template_has_actionable_error() {
    for attribute in [
        "#[ // code_template: \"decoy in a different attribute\"\nnon_synth]",
        r#"#[ffi_proto("""
# code_template: "decoy in a protobuf comment"
delay_ps: 1
""")]"#,
    ] {
        let ir = EXTERNAL.replace(EXTERNAL_FFI_ATTRIBUTE, attribute);
        assert_eq!(
            emit_system_verilog(&package(&ir), &BlockCodegenOptions::default()),
            Err(BlockCodegenError::Unsupported(
                "external function `external_identity` has no ffi_proto code_template".to_owned()
            ))
        );
    }
}

#[test]
fn external_function_with_binary_template_has_actionable_error() {
    let ir = EXTERNAL.replace(
        EXTERNAL_FFI_ATTRIBUTE,
        r#"#[ffi_proto("code_template: 'cell \777'")]"#,
    );
    assert_stock_xls_accepts(ir.split_once("top block").unwrap().0);
    assert_eq!(
        emit_system_verilog(&package(&ir), &BlockCodegenOptions::default()),
        Err(BlockCodegenError::InvalidBlock(
            "external function `external_identity` has a non-UTF-8 ffi_proto code_template at byte 5".to_owned()
        ))
    );
}

#[test]
fn unresolved_external_template_placeholder_has_actionable_error() {
    let ir = EXTERNAL.replace(".source({value})", ".source({missing})");
    assert_eq!(
        emit_system_verilog(&package(&ir), &BlockCodegenOptions::default()),
        Err(BlockCodegenError::InvalidBlock(
            "external instance `external_instance` leaves ffi_proto placeholder `{missing}` unresolved"
                .to_owned()
        ))
    );
}

#[test]
fn private_identifiers_are_legalized_without_displacing_legal_names() {
    // Both the parent and child contain names ending in an underscore that
    // would collide with the first choice for the corresponding SV keyword.
    let hierarchy = |module: &str,
                     instance: &str,
                     clock: &str,
                     reset: &str,
                     output: &str,
                     label: &str| {
        package(&format!(
            r#"package simulation

block {module}({clock}: clock, {reset}: bits[1], input_: bits[1], {output}: bits[1]) {{
  #![reset(port="{reset}", asynchronous=false, active_low=false)]
  {reset}: bits[1] = input_port(name={reset}, id=1)
  input_: bits[1] = input_port(name=input_, id=2)
  tok: token = after_all(id=3)
  checked: token = assert(tok, input_, message="input check", label="{label}", id=4)
  observed: token = trace(checked, input_, format="value={{}}", data_operands=[input_], verbosity=0, id=5)
  covered: () = cover(input_, label="seen", id=6)
  {output}: () = output_port(input_, name={output}, id=7)
}}

top block wire_(clk: clock, output_: bits[1], data: bits[1], result: bits[1]) {{
  instantiation {instance}(block={module}, kind=block)
  output_: bits[1] = input_port(name=output_, id=8)
  data: bits[1] = input_port(name=data, id=9)
  rst: () = instantiation_input(output_, instantiation={instance}, port_name={reset}, id=10)
  drive: () = instantiation_input(data, instantiation={instance}, port_name=input_, id=11)
  received: bits[1] = instantiation_output(instantiation={instance}, port_name={output}, id=12)
  result: () = output_port(received, name=result, id=13)
}}
"#
        ))
    };
    for label in ["bad name.", "child..check"] {
        let invalid = hierarchy("leaf", "u", "clk", "rst", "y", label);
        assert_eq!(
            emit_system_verilog(&invalid, &BlockCodegenOptions::default()).unwrap_err(),
            BlockCodegenError::InvalidBlock(format!(
                "invalid SystemVerilog assertion label identifier `{label}`: identifier is reserved, malformed, or requires escaping"
            ))
        );
    }
    let reserved = hierarchy("wire", "output", "edge", "input", "output", "child.check");
    let legal = hierarchy(
        "wire___1",
        "output___1",
        "edge_",
        "input___1",
        "output_",
        "child_check",
    );
    let options = BlockCodegenOptions::default();
    assert_eq!(
        emit_system_verilog(&reserved, &options).unwrap(),
        emit_system_verilog(&legal, &options).unwrap(),
    );
    let rtl = emit_system_verilog_for_simulation(&reserved, &options).unwrap();
    let reference = emit_system_verilog_for_simulation(&legal, &options).unwrap();
    assert_eq!(rtl.system_verilog, reference.system_verilog);
    assert_eq!(rtl.modules["wire_"].instance_names["output"], "output___1");
    assert_eq!(rtl.modules["wire"].assertion_probes.len(), 1);

    let collision = hierarchy(
        "wire___1",
        "output_",
        "edge_",
        "input___1",
        "output_",
        "child_check",
    );
    let rtl = emit_system_verilog_for_simulation(&collision, &options).unwrap();
    assert_eq!(rtl.system_verilog, reference.system_verilog);
    assert_eq!(rtl.modules["wire_"].instance_names["output_"], "output___1");
}

#[test]
fn simulation_signals_use_allocated_names_and_preserve_assertion_order() {
    let ir = r#"package simulation

block child(clk: clock, __assert_probe_0: bits[1], out: bits[1]) {
  reg logic(bits[1])
  reg empty(bits[0])
  __assert_probe_0: bits[1] = input_port(name=__assert_probe_0, id=1)
  q: bits[1] = register_read(register=logic, id=2)
  d: () = register_write(__assert_probe_0, register=logic, id=3)
  empty_q: bits[0] = register_read(register=empty, id=4)
  empty_d: () = register_write(empty_q, register=empty, id=5)
  tok: token = after_all(id=6)
  check_q: token = assert(tok, q, message="state", id=8)
  check_d: token = assert(tok, __assert_probe_0, message="input", id=7)
  out: () = output_port(q, name=out, id=9)
}

top block parent(clk: clock, data: bits[1], out: bits[1]) {
  instantiation u_child(block=child, kind=block)
  reg state(bits[1])
  data: bits[1] = input_port(name=data, id=10)
  drive: () = instantiation_input(data, instantiation=u_child, port_name=__assert_probe_0, id=11)
  sample: bits[1] = instantiation_output(instantiation=u_child, port_name=out, id=12)
  d: () = register_write(sample, register=state, id=13)
  q: bits[1] = register_read(register=state, id=14)
  out: () = output_port(q, name=out, id=15)
}
"#;
    let package = package(ir);
    let options = BlockCodegenOptions {
        module_name: Some("dut".into()),
        emit_asserts: false,
        ..Default::default()
    };
    let rtl = emit_system_verilog_for_simulation(&package, &options).unwrap();
    assert_eq!(rtl.modules.len(), 2);
    assert_eq!(
        rtl.modules["parent"],
        ModuleSimulationSignals {
            instance_names: BTreeMap::from([("u_child".into(), "u_child".into())]),
            register_names: BTreeMap::from([("state".into(), "state".into())]),
            assertion_probes: vec![],
        }
    );
    let child = package.get_block("child").unwrap();
    let signals = &rtl.modules["child"];
    assert_eq!(
        signals.register_names,
        BTreeMap::from([("logic".into(), "logic_".into())])
    );
    let probes = &signals.assertion_probes;
    assert_eq!(
        probes
            .iter()
            .map(|probe| (child.get_node(probe.node).text_id, probe.signal.as_str()))
            .collect::<Vec<_>>(),
        [(8, "__assert_probe_0__1"), (7, "__assert_probe_1")]
    );
    let module = compile_pipeline_module_with_top(&rtl.system_verilog, "dut").unwrap();
    let mut runner = FixtureRunner::from_compiled(module).unwrap();
    let edge = runner.step_cycle(&mut []).unwrap();
    // Before the first edge, the register is unknown and the input is zero.
    let state = format!("u_child.{}", probes[0].signal);
    let input = format!("u_child.{}", probes[1].signal);
    assert_eq!(edge.pre_outputs[&state].bits_lsb_first(), &[X]);
    assert_eq!(edge.pre_outputs[&input].bits_lsb_first(), &[Zero]);
    assert_eq!(edge.outputs[&state].bits_lsb_first(), &[Zero]);
    let ordinary = emit_system_verilog_with_register_names(&package, &options).unwrap();
    assert_eq!(
        ordinary.top_register_names,
        rtl.modules["parent"].register_names
    );
    assert_eq!(
        ordinary.system_verilog,
        emit_system_verilog(&package, &options)
            .unwrap()
            .system_verilog
    );
}

#[test]
fn simulation_preparation_emits_the_external_model_and_its_clocked_child() {
    let hierarchy =
        extract_modeled_block_hierarchy(&package(MODEL_BACKED_EXTERN), "wrapper").unwrap();
    let prepared =
        prepare_block_for_simulation(hierarchy, DEFAULT_MAX_RTL_EXPANSION_NODES).unwrap();
    let options = BlockCodegenOptions::default();
    let rtl = emit_system_verilog_for_simulation(&prepared, &options).unwrap();

    let ordinary = MODEL_BACKED_EXTERN.replace(
        "module_name=external_rtl, kind=behavioral_extern_block",
        "kind=block",
    );
    let expected = emit_system_verilog_for_simulation(&package(&ordinary), &options).unwrap();
    assert_eq!(rtl.modules.len(), 3);
    assert_eq!(rtl, expected);
}

#[test]
fn simulation_probes_are_private_and_opt_in() {
    let package = package(
        r#"package simulation

top block check(data: bits[1], out: bits[1]) {
  data: bits[1] = input_port(name=data, id=1)
  not.2: bits[1] = not(data, id=2)
  tok: token = after_all(id=3)
  checked: token = assert(tok, not.2, message="input", id=4)
  out: () = output_port(data, name=out, id=5)
}
"#,
    );
    let options = BlockCodegenOptions {
        emit_asserts: false,
        ..Default::default()
    };
    let rtl = emit_system_verilog_for_simulation(&package, &options).unwrap();
    assert_eq!(
        rtl.system_verilog,
        r#"module check(
  input logic data,
  output logic out
);
  wire __assert_probe_0;
  assign out = data;
  assign __assert_probe_0 = ~data;
endmodule
"#
    );
    assert_eq!(
        emit_system_verilog(&package, &options)
            .unwrap()
            .system_verilog,
        r#"module check(
  input logic data,
  output logic out
);
  assign out = data;
endmodule
"#
    );
}

#[test]
fn clocked_assertions_coverage_and_tracing_preserve_debug_controls() {
    let ir = r#"package public_debug

top block debug_events(clk: clock, predicate: bits[1], value: bits[8], result: bits[8]) {
  predicate: bits[1] = input_port(name=predicate, id=1)
  value: bits[8] = input_port(name=value, id=2)
  start_token: token = after_all(id=3)
  checked: token = assert(start_token, predicate, message="value is 50% of \"limit\"\n\000end", label="value_is_valid", id=4)
  observed: token = trace(checked, predicate, format="value={}", data_operands=[value], verbosity=0, id=5)
  covered: () = cover(predicate, label="value_was_observed", id=6)
  result: () = output_port(value, name=result, id=7)
}
"#;
    assert_stock_xls_accepts(ir);
    let enabled = emit(ir, &BlockCodegenOptions::default());
    assert_valid_sv(&enabled);
    let assertions = enabled
        .lines()
        .filter(|line| line.contains("assert property"))
        .map(str::trim)
        .collect::<Vec<_>>();
    assert_eq!(
        assertions,
        [
            r#"value_is_valid: assert property (@(posedge clk) disable iff ($sampled($isunknown(predicate))) predicate) else $error("value is 50%% of \"limit\"\n\000end");"#
        ]
    );
    let covers = enabled
        .lines()
        .filter(|line| line.contains("cover property"))
        .map(str::trim)
        .collect::<Vec<_>>();
    assert_eq!(
        covers,
        ["value_was_observed: cover property (@(posedge clk) predicate);"]
    );
    let traces = enabled
        .lines()
        .filter(|line| line.contains("$display"))
        .map(str::trim)
        .collect::<Vec<_>>();
    assert_eq!(traces, ["if (predicate) $display(\"value=%0d\", value);"]);

    let disabled = emit(
        ir,
        &BlockCodegenOptions {
            emit_asserts: false,
            ..BlockCodegenOptions::default()
        },
    );
    assert_eq!(disabled.matches("assert property").count(), 0);
    assert_eq!(disabled.matches("cover property").count(), 1);
    assert_eq!(disabled.matches("$display").count(), 1);
}

#[test]
fn unlabeled_assertions_emit_valid_clocked_and_combinational_statements() {
    for clocked in [false, true] {
        let clock = if clocked { "clk: clock, " } else { "" };
        let ir = format!(
            r#"package public_debug

top block assertion({clock}predicate: bits[1], result: bits[1]) {{
  predicate: bits[1] = input_port(name=predicate, id=1)
  start_token: token = after_all(id=2)
  checked: token = assert(start_token, predicate, message="condition failed", id=3)
  result: () = output_port(predicate, name=result, id=4)
}}
"#
        );
        assert_stock_xls_accepts(&ir);
        let generated = emit(&ir, &BlockCodegenOptions::default());
        assert_valid_sv(&generated);
        if clocked {
            let assertions = generated
                .lines()
                .filter(|line| line.contains("assert property"))
                .map(str::trim)
                .collect::<Vec<_>>();
            assert_eq!(
                assertions,
                [
                    "assert property (@(posedge clk) disable iff ($sampled($isunknown(predicate))) predicate) else $error(\"condition failed\");"
                ]
            );
        } else {
            assert!(generated.lines().any(|line| line == "  always_comb begin"));
            assert!(
                generated
                    .lines()
                    .any(|line| line.trim()
                        == "assert final ($isunknown(predicate) || (predicate)) else $error(\"condition failed\");")
            );
        }
        assert!(!generated.contains("begin : \n"));
        assert!(!generated.contains("\n  : assert"));
    }
}

#[test]
fn trace_formats_preserve_decimal_hex_binary_braces_and_literal_percent() {
    let ir = r#"package public_debug

top block formatted_trace(clk: clock, enabled: bits[1], value: bits[8], result: bits[8]) {
  enabled: bits[1] = input_port(name=enabled, id=1)
  value: bits[8] = input_port(name=value, id=2)
  start_token: token = after_all(id=3)
  observed: token = trace(start_token, enabled, format="default={} unsigned={:u} signed={:d} hex={:x} padded={:0x} prefix={:#x} binary={:b} bpadded={:0b} bprefix={:#b} braces={{value}} percent=50%", data_operands=[value, value, value, value, value, value, value, value, value], verbosity=0, id=4)
  result: () = output_port(value, name=result, id=5)
}
"#;
    assert_stock_xls_accepts(ir);
    let generated = emit(ir, &BlockCodegenOptions::default());
    let traces = generated
        .lines()
        .filter(|line| line.contains("$display"))
        .map(str::trim)
        .collect::<Vec<_>>();
    assert_eq!(
        traces,
        [
            "if (enabled) $display(\"default=%0d unsigned=%0d signed=%0d hex=%0h padded=%h prefix=0x%h binary=%0b bpadded=%b bprefix=0b%b braces={value} percent=50%%\", value, value, $signed(value), value, value, value, value, value, value);"
        ]
    );
}

#[test]
fn resettable_assertions_disable_on_reset_and_unknown_predicates() {
    for asynchronous in [false, true] {
        for active_low in [false, true] {
            let reset = if active_low { "rst_n" } else { "rst" };
            let ir = format!(
                r#"package public_debug

top block guarded(clk: clock, {reset}: bits[1], predicate: bits[1], result: bits[1]) {{
  #![reset(port="{reset}", asynchronous={asynchronous}, active_low={active_low})]
  {reset}: bits[1] = input_port(name={reset}, id=1)
  predicate: bits[1] = input_port(name=predicate, id=2)
  start_token: token = after_all(id=3)
  checked: token = assert(start_token, predicate, message="condition failed", id=4)
  result: () = output_port(predicate, name=result, id=5)
}}
"#
            );
            assert_stock_xls_accepts(&ir);
            let generated = emit(&ir, &BlockCodegenOptions::default());
            assert_valid_sv(&generated);
            let assertions = generated
                .lines()
                .filter(|line| line.contains("assert property"))
                .map(str::trim)
                .collect::<Vec<_>>();
            let inactive = if active_low { "1'b1" } else { "1'b0" };
            let reset_check = if asynchronous {
                format!("{reset} !== {inactive}")
            } else {
                format!("$sampled({reset} !== {inactive})")
            };
            assert_eq!(
                assertions,
                [format!(
                    "assert property (@(posedge clk) disable iff ({reset_check} || $sampled($isunknown(predicate))) predicate) else $error(\"condition failed\");"
                )],
                "asynchronous={asynchronous}, active_low={active_low}"
            );
        }
    }
}

#[test]
fn repeated_invokes_preserve_effects_even_when_the_return_is_unused() {
    let ir = r#"package public_helper_debug

fn checked_helper(value: bits[8] id=1) -> () {
  zero: bits[8] = literal(value=0, id=2)
  local_condition: bits[1] = ne(value, zero, id=3)
  start_token: token = after_all(id=4)
  checked: token = assert(start_token, local_condition, message="helper condition", label="helper_valid", id=5)
  observed: token = trace(checked, local_condition, format="helper={:x}", data_operands=[value], verbosity=0, id=6)
  covered: () = cover(local_condition, label="observed_value", id=7)
  ret empty: () = tuple(id=8)
}

top block wrapper(clk: clock, lhs: bits[8], rhs: bits[8], result: bits[8]) {
  lhs: bits[8] = input_port(name=lhs, id=9)
  rhs: bits[8] = input_port(name=rhs, id=10)
  first: () = invoke(lhs, to_apply=checked_helper, id=11)
  second: () = invoke(rhs, to_apply=checked_helper, id=12)
  result: () = output_port(rhs, name=result, id=13)
}
"#;
    assert_stock_xls_accepts(ir);
    let expanded = inline_invokes_for_codegen(package(ir), None).unwrap();
    for layout in [Layout::None, Layout::Pipeline] {
        for emit_asserts in [true, false] {
            let rtl = support::TestRtl::emit(
                &expanded,
                &BlockCodegenOptions {
                    layout,
                    emit_asserts,
                    ..BlockCodegenOptions::default()
                },
            );
            let assert_count = if emit_asserts { 2 } else { 0 };
            assert_eq!(rtl.matches("assert property").count(), assert_count);
            assert_eq!(rtl.matches("cover property").count(), 2);
            let labels: BTreeSet<_> = rtl
                .lines()
                .filter_map(|line| {
                    let (label, statement) = line.trim().split_once(": ")?;
                    (statement.starts_with("assert property")
                        || statement.starts_with("cover property"))
                    .then_some(label)
                })
                .collect();
            assert_eq!(labels.len(), assert_count + 2);
            assert_eq!(rtl.matches("$display(").count(), 2);
            xlsynth_test_helpers::assert_valid_sv(&rtl);
        }
    }
}

#[test]
fn fixed_names_reject_debug_label_collisions() {
    let base = r#"package public_fixed_names

block child(value: bits[1], result: bits[1]) {
  value: bits[1] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block fixed_names(clk: clock, input_value: bits[1], result: bits[1]) {
  instantiation child_instance(block=child, kind=block)
  input_value: bits[1] = input_port(name=input_value, id=3)
  connected: () = instantiation_input(input_value, instantiation=child_instance, port_name=value, id=4)
  received: bits[1] = instantiation_output(instantiation=child_instance, port_name=result, id=5)
  start_token: token = after_all(id=6)
EVENTS
  result: () = output_port(received, name=result, id=10)
}
"#;
    let mut cases = Vec::new();
    for (label, existing) in [
        ("clk", "port"),
        ("input_value", "port"),
        ("result", "port"),
        ("child_instance", "instance"),
    ] {
        for (event, kind) in [
            (
                format!(
                    "  event: token = assert(start_token, input_value, message=\"check\", label=\"{label}\", id=7)"
                ),
                "assertion label",
            ),
            (
                format!("  event: () = cover(input_value, label=\"{label}\", id=7)"),
                "coverage label",
            ),
        ] {
            cases.push((base.replace("EVENTS", &event), label, existing, kind));
        }
    }
    for (first, second) in [(true, true), (false, false), (true, false), (false, true)] {
        let mut events = Vec::new();
        for (id, assertion) in [(7, first), (8, second)] {
            events.push(if assertion {
                format!("  event{id}: token = assert(start_token, input_value, message=\"check\", label=\"check\", id={id})")
            } else {
                format!("  event{id}: () = cover(input_value, label=\"check\", id={id})")
            });
        }
        cases.push((
            base.replace("EVENTS", &events.join("\n")),
            "check",
            if first {
                "assertion label"
            } else {
                "coverage label"
            },
            if second {
                "assertion label"
            } else {
                "coverage label"
            },
        ));
    }
    for (ir, name, first, second) in cases {
        let parsed = package(&ir);
        for layout in [Layout::None, Layout::Pipeline] {
            assert_eq!(
                emit_system_verilog(
                    &parsed,
                    &BlockCodegenOptions {
                        layout,
                        ..BlockCodegenOptions::default()
                    }
                ),
                Err(BlockCodegenError::InvalidBlock(format!(
                    "SystemVerilog name collision in block `fixed_names`: `{name}` is used by both {first} and {second}"
                ))),
                "layout={layout:?}\n{ir}"
            );
        }
    }
}

#[test]
fn backend_rejects_programmatically_duplicated_instances() {
    let mut parsed = package(HIERARCHY);
    let PackageMember::Block(block) = parsed.members.last_mut().unwrap() else {
        panic!("expected parent block");
    };
    block.instantiations.push(block.instantiations[0].clone());
    assert_eq!(
        emit_system_verilog(&parsed, &BlockCodegenOptions::default()),
        Err(BlockCodegenError::InvalidBlock(
            "block 'parent' violates a resource invariant: duplicate instantiation 'left'"
                .to_owned()
        ))
    );
}

#[test]
fn fixed_instance_names_are_reserved_before_generated_signals() {
    let ir = r#"package public_fixed_instance

block child(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=1)
  result: () = output_port(value, name=result, id=2)
}

top block parent(data: bits[8], out: bits[8]) {
  instantiation collision(block=child, kind=block)
  data: bits[8] = input_port(name=data, id=3)
  connected: () = instantiation_input(data, instantiation=collision, port_name=value, id=4)
  collision: bits[8] = instantiation_output(instantiation=collision, port_name=result, id=5)
  out: () = output_port(collision, name=out, id=6)
}
"#;
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module child(
  input logic [7:0] value,
  output logic [7:0] result
);
  assign result = value;
endmodule
module parent(
  input logic [7:0] data,
  output logic [7:0] out
);
  logic [7:0] collision__1;
  assign out = collision__1;
  child collision (
    .value(data),
    .result(collision__1)
  );
endmodule
"#
    );
}

#[test]
fn fixed_debug_labels_are_reserved_before_generated_signals() {
    let ir = r#"package public_fixed_label

top block fixed_label(data: bits[1], out: bits[1]) {
  data: bits[1] = input_port(name=data, id=1)
  check: bits[1] = not(data, id=2)
  start_token: token = after_all(id=3)
  event: token = assert(start_token, check, message="check", label="check", id=4)
  out: () = output_port(check, name=out, id=5)
}
"#;
    assert_eq!(
        emit(ir, &BlockCodegenOptions::default()),
        r#"module fixed_label(
  input logic data,
  output logic out
);
  logic check__1;
  assign check__1 = ~data;
  `ifndef SYNTHESIS
  always_comb begin : check
    assert final ($isunknown(check__1) || (check__1)) else $error("check");
  end
  `endif
  assign out = check__1;
endmodule
"#
    );
}

#[test]
fn omitted_declarations_do_not_reserve_fixed_names() {
    let ir = r#"package public_omitted_names

top block omitted_names(data: bits[1], out: bits[1]) {
  data: bits[1] = input_port(name=data, id=1)
  start_token: token = after_all(id=2)
  event: token = assert(start_token, data, message="check", label="data", id=3)
  out: () = output_port(data, name=out, id=4)
}
"#;
    assert_eq!(
        emit(
            ir,
            &BlockCodegenOptions {
                emit_asserts: false,
                ..BlockCodegenOptions::default()
            }
        ),
        r#"module omitted_names(
  input logic data,
  output logic out
);
  assign out = data;
endmodule
"#
    );
    let with_empty = ir
        .replace("label=\"data\"", "label=\"empty\"")
        .replace("(data: bits[1],", "(empty: bits[0], data: bits[1],")
        .replace(
            "  data: bits[1] =",
            "  empty: bits[0] = input_port(name=empty, id=5)\n  data: bits[1] =",
        );
    let without_empty = ir.replace("label=\"data\"", "label=\"empty\"");
    assert_eq!(
        emit(&with_empty, &BlockCodegenOptions::default()),
        emit(&without_empty, &BlockCodegenOptions::default())
    );
}

#[test]
fn fixed_debug_labels_can_repeat_in_different_modules() {
    let ir = r#"package public_scoped_labels

block child(value: bits[1], result: bits[1]) {
  value: bits[1] = input_port(name=value, id=1)
  event: () = cover(value, label="check", id=2)
  result: () = output_port(value, name=result, id=3)
}

top block parent(value: bits[1], result: bits[1]) {
  instantiation nested(block=child, kind=block)
  value: bits[1] = input_port(name=value, id=4)
  connected: () = instantiation_input(value, instantiation=nested, port_name=value, id=5)
  received: bits[1] = instantiation_output(instantiation=nested, port_name=result, id=6)
  event: () = cover(received, label="check", id=7)
  result: () = output_port(received, name=result, id=8)
}
"#;
    for layout in [Layout::None, Layout::Pipeline] {
        emit_system_verilog(
            &package(ir),
            &BlockCodegenOptions {
                layout,
                ..BlockCodegenOptions::default()
            },
        )
        .expect("identical labels in separate module scopes are legal");
    }
}

#[test]
fn reserved_assertion_and_coverage_labels_are_rejected() {
    for is_assertion in [false, true] {
        let (event, category) = if is_assertion {
            (
                "  start_token: token = after_all(id=2)\n  event: token = assert(start_token, predicate, message=\"failed\", label=\"initial\", id=3)\n",
                "assertion label",
            )
        } else {
            (
                "  event: () = cover(predicate, label=\"initial\", id=3)\n",
                "coverage label",
            )
        };
        let ir = format!(
            r#"package public_debug

top block invalid_label(clk: clock, predicate: bits[1], result: bits[1]) {{
  predicate: bits[1] = input_port(name=predicate, id=1)
{event}  result: () = output_port(predicate, name=result, id=4)
}}
"#
        );
        assert_stock_xls_accepts(&ir);
        let block = package(&ir);
        let options = BlockCodegenOptions::default();
        let error = BlockCodegenError::InvalidBlock(format!(
            "invalid SystemVerilog {category} identifier `initial`: identifier is reserved, malformed, or requires escaping"
        ));
        assert_eq!(emit_system_verilog(&block, &options).unwrap_err(), error);
        assert_eq!(
            emit_system_verilog_for_simulation(&block, &options).unwrap_err(),
            error
        );
    }
}

#[test]
fn vastly_evaluates_signed_division_and_remainder_helpers() {
    let ir = include_str!("goldens/block2sv/arithmetic/signed_division_overflow.golden.ir");
    let rtl = emit(ir, &BlockCodegenOptions::default());
    let module = compile_combo_module(&rtl).unwrap();
    let plan = plan_combo_eval(&module).unwrap();
    for (lhs, rhs, quotient, remainder) in [
        (i64::MIN, -1_i64, i64::MIN, 0_i64),
        (-7, 3, -2, -1),
        (7, 0, i64::MAX, 0),
    ] {
        let inputs = [("lhs", lhs), ("rhs", rhs)]
            .into_iter()
            .map(|(name, value)| {
                (
                    name.to_owned(),
                    Value4::from_u64(64, Signedness::Unsigned, value as u64),
                )
            })
            .collect();
        let outputs = eval_combo(&module, &plan, &inputs).unwrap();
        assert_eq!(outputs["quotient"].to_u64_if_known(), Some(quotient as u64));
        assert_eq!(
            outputs["remainder"].to_u64_if_known(),
            Some(remainder as u64)
        );
    }
}

/// Builds a four-state input in the same bit order as a binary SV literal.
fn logic_vector<const N: usize>(bits: [LogicBit; N]) -> Value4 {
    Value4::from_bits_msb_first(N as u32, Signedness::Unsigned, &bits)
}

/// Records which bits the emitted muxes preserve with all-X selectors.
///
/// XLS IR is two-valued. These results characterize the current RTL, not a
/// guarantee that future lowerings will propagate Xs the same way.
#[test]
fn sel_whole_vector_x_selectors() {
    /// Known data and the three mux results observed in the emitted RTL.
    struct Case {
        /// Data bits in port order: `a`, `b`, `c`, `d`.
        abcd: [LogicBit; 4],
        /// Result of selecting between `a` and `b`.
        expected_two_way: LogicBit,
        /// Four-way result with `d` as the implicit fallback.
        expected_four_way: LogicBit,
        /// Result of indexing `a` and `b`, with `c` as the explicit default.
        expected_with_default: LogicBit,
    }

    let ir = include_str!("goldens/block2sv/arithmetic/sel_fallback.golden.ir");
    let rtl = emit(ir, &BlockCodegenOptions::default());
    let module = compile_combo_module(&rtl).unwrap();
    let plan = plan_combo_eval(&module).unwrap();

    for case in [
        Case {
            abcd: [Zero; 4],
            expected_two_way: Zero,
            expected_four_way: Zero,
            expected_with_default: Zero,
        },
        // Only the four-way mux can select d.
        Case {
            abcd: [One, One, One, Zero],
            expected_two_way: One,
            expected_four_way: X,
            expected_with_default: One,
        },
        // Both muxes with two-bit selectors can select c.
        Case {
            abcd: [One, One, Zero, One],
            expected_two_way: One,
            expected_four_way: X,
            expected_with_default: X,
        },
        Case {
            abcd: [Zero, One, Zero, One],
            expected_two_way: X,
            expected_four_way: X,
            expected_with_default: X,
        },
    ] {
        let [a, b, c, d] = case.abcd;
        let inputs = [
            ("s", logic_vector([X])),
            ("idx", logic_vector([X; 2])),
            ("a", logic_vector([a])),
            ("b", logic_vector([b])),
            ("c", logic_vector([c])),
            ("d", logic_vector([d])),
        ]
        .map(|(port, value)| (port.to_owned(), value))
        .into();
        let outputs = eval_combo(&module, &plan, &inputs).unwrap();
        for (port, expected) in [
            ("two_way", case.expected_two_way),
            ("four_way", case.expected_four_way),
            ("with_default", case.expected_with_default),
        ] {
            assert_eq!(
                outputs[port].bit(0),
                expected,
                "port={port}, abcd={a}{b}{c}{d}"
            );
        }
    }
}

/// Records how the emitted RTL handles an all-X selector or data word.
///
/// These expectations make changes in X propagation visible during review.
/// They are not a compatibility guarantee for users of the generated RTL.
#[test]
fn selector_modes_whole_vector_x() {
    /// Each input port is either fully known or entirely X.
    struct Case {
        /// Shared selector in `[bit 2, bit 1, bit 0]` order.
        mask: [LogicBit; 3],
        /// Eight-bit inputs in port order: `a`, `b`, `c`, `fallback`.
        data: [Value4; 4],
        /// Result of indexing `[a, b, c]` with the mask, or the fallback.
        expected_sel: &'static str,
        /// Data selected by the lowest set mask bit, or the fallback for zero.
        expected_priority_sel: &'static str,
        /// Bitwise OR of the data words enabled by the mask.
        expected_one_hot_sel: &'static str,
        /// Result of gating `a` with mask bit 0.
        expected_gate: &'static str,
        /// One-hot result for the lowest set bit; a zero mask sets bit 3.
        expected_one_hot_lsb: &'static str,
        /// One-hot result for the highest set bit; a zero mask sets bit 3.
        expected_one_hot_msb: &'static str,
        /// Bitwise OR of the indices of set mask bits.
        expected_encode: &'static str,
        /// Five-bit result of shifting a single one left by the mask value.
        expected_decode: &'static str,
    }

    let rtl = emit(SELECTOR_MODES, &BlockCodegenOptions::default());
    let module = compile_combo_module(&rtl).unwrap();
    let plan = plan_combo_eval(&module).unwrap();

    let byte = |value| Value4::from_u64(8, Signedness::Unsigned, value);
    let unknown_a = || [logic_vector([X; 8]), byte(0xa0), byte(0xcc), byte(0xf0)];
    for case in [
        // An unknown selector need not make the entire result unknown.
        Case {
            mask: [X; 3],
            data: [0xc0, 0xa0, 0xcc, 0xf0].map(byte),
            expected_sel: "1xxxxx00",
            expected_priority_sel: "xxxxxxxx",
            expected_one_hot_sel: "xxx0xx00",
            expected_gate: "xx000000",
            expected_one_hot_lsb: "xxxx",
            expected_one_hot_msb: "xxxx",
            expected_encode: "xx",
            expected_decode: "xxxxx",
        },
        // Even when all arms agree, priority_sel falls through to X.
        Case {
            mask: [X; 3],
            data: [0xc0; 4].map(byte),
            expected_sel: "11000000",
            expected_priority_sel: "xxxxxxxx",
            expected_one_hot_sel: "xx000000",
            expected_gate: "xx000000",
            expected_one_hot_lsb: "xxxx",
            expected_one_hot_msb: "xxxx",
            expected_encode: "xx",
            expected_decode: "xxxxx",
        },
        // Index zero selects the unknown word; no mask bit is enabled.
        Case {
            mask: [Zero; 3],
            data: unknown_a(),
            expected_sel: "xxxxxxxx",
            expected_priority_sel: "11110000",
            expected_one_hot_sel: "00000000",
            expected_gate: "00000000",
            expected_one_hot_lsb: "1000",
            expected_one_hot_msb: "1000",
            expected_encode: "00",
            expected_decode: "00001",
        },
        // Index one selects b, but mask bit zero enables the unknown a.
        Case {
            mask: [Zero, Zero, One],
            data: unknown_a(),
            expected_sel: "10100000",
            expected_priority_sel: "xxxxxxxx",
            expected_one_hot_sel: "xxxxxxxx",
            expected_gate: "xxxxxxxx",
            expected_one_hot_lsb: "0001",
            expected_one_hot_msb: "0001",
            expected_encode: "00",
            expected_decode: "00010",
        },
        // None of the operations selects or enables a.
        Case {
            mask: [Zero, One, Zero],
            data: unknown_a(),
            expected_sel: "11001100",
            expected_priority_sel: "10100000",
            expected_one_hot_sel: "10100000",
            expected_gate: "00000000",
            expected_one_hot_lsb: "0010",
            expected_one_hot_msb: "0010",
            expected_encode: "01",
            expected_decode: "00100",
        },
    ] {
        let mask = logic_vector(case.mask);
        let [a, b, c, fallback] = case.data;
        let inputs = [
            ("predicate", logic_vector([mask.bit(0)])),
            ("mask", mask),
            ("a", a),
            ("b", b),
            ("c", c),
            ("fallback", fallback),
        ]
        .map(|(port, value)| (port.to_owned(), value))
        .into();
        let outputs = eval_combo(&module, &plan, &inputs).unwrap();
        for (port, expected) in [
            ("chosen", case.expected_sel),
            ("prioritized", case.expected_priority_sel),
            ("combined", case.expected_one_hot_sel),
            ("gated", case.expected_gate),
            ("hotlow", case.expected_one_hot_lsb),
            ("hothigh", case.expected_one_hot_msb),
            ("encoded", case.expected_encode),
            ("decoded", case.expected_decode),
        ] {
            assert_eq!(
                outputs[port].to_bit_string_msb_first(),
                expected,
                "port={port}, mask={}, data={:?}",
                inputs["mask"].to_bit_string_msb_first(),
                ["a", "b", "c", "fallback"].map(|name| inputs[name].to_bit_string_msb_first())
            );
        }
    }
}

/// Simulates a single generated module with known packed inputs and checks its
/// result.
fn check_combinational_output(rtl: &str, inputs: &[(&str, u32, u64)], expected: u64) {
    let module = compile_combo_module(rtl).unwrap();
    let plan = plan_combo_eval(&module).unwrap();
    let inputs = inputs
        .iter()
        .map(|&(name, width, value)| {
            (
                name.to_owned(),
                Value4::from_u64(width, Signedness::Unsigned, value),
            )
        })
        .collect();
    let values = eval_combo(&module, &plan, &inputs).unwrap();
    assert_eq!(values["result"].to_u64_if_known(), Some(expected));
}

/// Checks the packed result of an invoked function under both codegen layouts.
fn check_invoke_result(ir: &str, inputs: &[(&str, u32, u64)], expected: u64) {
    assert_stock_xls_accepts(ir);
    let parsed = inline_invokes_for_codegen(package(ir), None).unwrap();
    let block_name = &parsed.get_top_block().unwrap().name;
    for layout in [Layout::None, Layout::Pipeline] {
        let options = BlockCodegenOptions {
            layout,
            ..BlockCodegenOptions::default()
        };
        let generated = support::TestRtl::emit(&parsed, &options);
        let modules: Vec<_> = generated
            .lines()
            .filter(|line| line.starts_with("module "))
            .collect();
        assert_eq!(modules, [format!("module {block_name}(")]);
        xlsynth_test_helpers::assert_valid_sv(&generated);
        check_combinational_output(&generated, inputs, expected);
    }
}

#[test]
fn invoked_ir_function_binds_its_argument() {
    let ir = r#"package public_invoke

fn add_one(value: bits[8] id=1) -> bits[8] {
  one: bits[8] = literal(value=1, id=2)
  ret sum: bits[8] = add(value, one, id=3)
}

top block invoking(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=4)
  called: bits[8] = invoke(value, to_apply=add_one, id=5)
  result: () = output_port(called, name=result, id=6)
}
"#;
    check_invoke_result(ir, &[("value", 8, 0xff)], 0);
}

#[test]
fn invoked_array_update_preserves_element_order() {
    let ir = r#"package public_invoke_arrays

fn update(values: bits[8][3] id=1, index: bits[2] id=2, replacement: bits[8] id=3) -> bits[8][3] {
  ret result: bits[8][3] = array_update(values, replacement, indices=[index], id=4)
}

top block invoking(values: bits[8][3], index: bits[2], replacement: bits[8], result: bits[8][3]) {
  values: bits[8][3] = input_port(name=values, id=5)
  index: bits[2] = input_port(name=index, id=6)
  replacement: bits[8] = input_port(name=replacement, id=7)
  called: bits[8][3] = invoke(values, index, replacement, to_apply=update, id=8)
  result: () = output_port(called, name=result, id=9)
}
"#;
    check_invoke_result(
        ir,
        &[
            ("values", 24, 0x332211),
            ("index", 2, 0),
            ("replacement", 8, 0xab),
        ],
        0x3322ab,
    );
}

#[test]
fn unused_invoked_zero_width_results_preserve_the_output() {
    let ir = r#"package public_empty_functions

fn empty_result(value: bits[8] id=1) -> bits[0] {
  ret empty: bits[0] = literal(value=0, id=2)
}

top block ignore_result(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=3)
  ignored: bits[0] = invoke(value, to_apply=empty_result, id=4)
  result: () = output_port(value, name=result, id=5)
}
"#;
    check_invoke_result(ir, &[("value", 8, 0x81)], 0x81);
}

#[test]
fn unused_invoked_empty_tuple_results_preserve_the_output() {
    let ir = r#"package public_empty_functions

fn empty_tuple(value: bits[8] id=1) -> (bits[0], ()) {
  empty_bits: bits[0] = literal(value=0, id=2)
  tuple.3: () = tuple(id=3)
  ret combined: (bits[0], ()) = tuple(empty_bits, tuple.3, id=4)
}

top block ignore_tuple(value: bits[8], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=5)
  ignored: (bits[0], ()) = invoke(value, to_apply=empty_tuple, id=6)
  result: () = output_port(value, name=result, id=7)
}
"#;
    check_invoke_result(ir, &[("value", 8, 0x72)], 0x72);
}

#[test]
fn invoked_functions_accept_zero_width_parameters() {
    let ir = r#"package public_empty_functions

fn ignore_empty(value: bits[8] id=1, empty: bits[0] id=2) -> bits[8] {
  ret result: bits[8] = identity(value, id=3)
}

top block invoke_empty(value: bits[8], empty: bits[0], result: bits[8]) {
  value: bits[8] = input_port(name=value, id=4)
  empty: bits[0] = input_port(name=empty, id=5)
  called: bits[8] = invoke(value, empty, to_apply=ignore_empty, id=6)
  result: () = output_port(called, name=result, id=7)
}
"#;
    check_invoke_result(ir, &[("value", 8, 0x3a)], 0x3a);
}

#[test]
fn invoked_constant_functions_accept_only_zero_width_arguments() {
    let ir = r#"package public_empty_functions

fn public_constant(empty: bits[0] id=1) -> bits[8] {
  ret constant: bits[8] = literal(value=42, id=2)
}

top block call_constant(empty: bits[0], result: bits[8]) {
  empty: bits[0] = input_port(name=empty, id=3)
  called: bits[8] = invoke(empty, to_apply=public_constant, id=4)
  result: () = output_port(called, name=result, id=5)
}
"#;
    check_invoke_result(ir, &[], 42);
}

#[test]
fn counted_for_loops_are_rejected_in_both_layouts() {
    let ir = r#"package public_counted_for

fn body(index: bits[3] id=1, carry: bits[8] id=2, increment: bits[8] id=3) -> bits[8] {
  ret sum: bits[8] = add(carry, increment, id=4)
}

top block repeated(seed: bits[8], increment: bits[8], result: bits[8]) {
  seed: bits[8] = input_port(name=seed, id=5)
  increment: bits[8] = input_port(name=increment, id=6)
  loop_result: bits[8] = counted_for(seed, trip_count=4, stride=1, body=body, invariant_args=[increment], id=7)
  result: () = output_port(loop_result, name=result, id=8)
}
"#;
    for layout in [Layout::None, Layout::Pipeline] {
        let error = emit_system_verilog(
            &package(ir),
            &BlockCodegenOptions {
                layout,
                ..BlockCodegenOptions::default()
            },
        )
        .unwrap_err();
        assert_eq!(error, BlockCodegenError::Unsupported(
            "counted_for is not supported in `repeated`; unroll loops before block2sv code generation".to_owned()
        ));
    }
}

#[test]
fn counted_for_with_zero_width_invariants_is_rejected() {
    let ir = r#"package public_empty_functions

fn body(index: bits[1] id=1, carry: bits[8] id=2, empty: bits[0] id=3) -> bits[8] {
  one: bits[8] = literal(value=1, id=4)
  ret advanced: bits[8] = add(carry, one, id=5)
}

top block once(seed: bits[8], empty: bits[0], result: bits[8]) {
  seed: bits[8] = input_port(name=seed, id=6)
  empty: bits[0] = input_port(name=empty, id=7)
  advanced: bits[8] = counted_for(seed, trip_count=1, stride=1, body=body, invariant_args=[empty], id=8)
  result: () = output_port(advanced, name=result, id=9)
}
"#;
    assert_stock_xls_accepts(ir);
    assert_eq!(
        emit_system_verilog(&package(ir), &BlockCodegenOptions::default()).unwrap_err(),
        BlockCodegenError::Unsupported(
            "counted_for is not supported in `once`; unroll loops before block2sv code generation"
                .to_owned()
        )
    );
}

#[test]
fn counted_for_with_unused_zero_width_carry_is_rejected() {
    let ir = r#"package public_empty_functions

fn body(index: bits[2] id=1, carry: bits[0] id=2) -> bits[0] {
  ret carry: bits[0] = param(name=carry, id=2)
}

top block empty_loop(empty: bits[0], value: bits[8], result: bits[8]) {
  empty: bits[0] = input_port(name=empty, id=3)
  value: bits[8] = input_port(name=value, id=4)
  ignored: bits[0] = counted_for(empty, trip_count=3, stride=1, body=body, id=5)
  result: () = output_port(value, name=result, id=6)
}
"#;
    assert_stock_xls_accepts(ir);
    assert_eq!(
        emit_system_verilog(&package(ir), &BlockCodegenOptions::default()).unwrap_err(),
        BlockCodegenError::Unsupported(
            "counted_for is not supported in `empty_loop`; unroll loops before block2sv code generation".to_owned()
        )
    );
}

#[test]
fn counted_for_with_zero_iterations_is_rejected() {
    let ir = r#"package public_counted_for

fn body(index: bits[1] id=1, carry: bits[8] id=2) -> bits[8] {
  one: bits[8] = literal(value=1, id=3)
  ret advanced: bits[8] = add(carry, one, id=4)
}

top block no_iterations(seed: bits[8], result: bits[8]) {
  seed: bits[8] = input_port(name=seed, id=5)
  unchanged: bits[8] = counted_for(seed, trip_count=0, stride=1, body=body, id=6)
  result: () = output_port(unchanged, name=result, id=7)
}
"#;
    assert_stock_xls_accepts(ir);
    assert_eq!(
        emit_system_verilog(&package(ir), &BlockCodegenOptions::default()).unwrap_err(),
        BlockCodegenError::Unsupported(
            "counted_for is not supported in `no_iterations`; unroll loops before block2sv code generation".to_owned()
        )
    );
}

#[test]
fn prepares_invokes_of_zero_width_counted_loops_for_both_layouts() {
    let ir = r#"package nested_counted_loop

fn body(index: bits[2] id=1, carry: bits[0] id=2) -> bits[0] {
  ret carry: bits[0] = param(name=carry, id=2)
}

fn helper(empty: bits[0] id=3) -> bits[0] {
  ret loop_result: bits[0] = counted_for(empty, trip_count=3, stride=1, body=body, id=4)
}

top block caller(empty: bits[0], out: bits[0]) {
  empty: bits[0] = input_port(name=empty, id=5)
  result: bits[0] = invoke(empty, to_apply=helper, id=6)
  out: () = output_port(result, name=out, id=7)
}
"#;
    assert_stock_xls_accepts(ir);
    let expanded = inline_invokes_for_codegen(package(ir), None).unwrap();
    for layout in [Layout::None, Layout::Pipeline] {
        let options = BlockCodegenOptions {
            layout,
            ..BlockCodegenOptions::default()
        };
        let generated = support::TestRtl::emit(&expanded, &options);
        xlsynth_test_helpers::assert_valid_sv(&generated);
    }
}

#[test]
fn nested_invocations_bind_each_call_site_independently() {
    let ir = r#"package public_invoke

fn add_one(value: bits[8] id=1) -> bits[8] {
  one: bits[8] = literal(value=1, id=2)
  ret incremented: bits[8] = add(value, one, id=3)
}

fn add_two(value: bits[8] id=4) -> bits[8] {
  once: bits[8] = invoke(value, to_apply=add_one, id=5)
  ret twice: bits[8] = invoke(once, to_apply=add_one, id=6)
}

top block nested_helpers(first: bits[8], second: bits[8], result: bits[8]) {
  first: bits[8] = input_port(name=first, id=7)
  second: bits[8] = input_port(name=second, id=8)
  left: bits[8] = invoke(first, to_apply=add_two, id=9)
  right: bits[8] = invoke(second, to_apply=add_two, id=10)
  combined: bits[8] = xor(left, right, id=11)
  result: () = output_port(combined, name=result, id=12)
}
"#;
    check_invoke_result(ir, &[("first", 8, 5), ("second", 8, 14)], 7 ^ 16);
}

#[test]
#[cfg(target_pointer_width = "64")]
fn oversized_inout_binding_fails_before_constructing_verilog_indices() {
    let ir = format!(
        r#"package wide
top block pads(p: bits[{width}]) {{
  ext_inout_net n(bits[{width}])
  p: () = ext_inout_port(name=p, net=n, id=1)
}}"#,
        width = usize::MAX
    );
    let package = Parser::new(&ir).parse_and_verify_package().unwrap();
    let err = emit_system_verilog(&package, &BlockCodegenOptions::default()).unwrap_err();
    assert!(
        err.to_string()
            .contains("exceeds the SystemVerilog emitter's range"),
        "{err}"
    );
}

#[test]
fn source_map_includes_array_views_but_not_unused_inline_values() {
    let ir = r#"package sources
file_number 7 "design.bx"
top block main(data: bits[8][3][2], row: bits[1], column: bits[2], result: bits[8]) {
  data: bits[8][3][2] = input_port(name=data, id=1)
  row: bits[1] = input_port(name=row, id=2)
  column: bits[2] = input_port(name=column, id=3)
  not.4: bits[1] = not(row, id=4, pos=[(7,0,0)])
  selected: bits[8] = array_index(data, indices=[row, column], id=5, pos=[(7,0,0)])
  result: () = output_port(selected, name=result, id=6)
}
"#;
    let package = Parser::new(ir).parse_package().unwrap();
    let (rtl, map) = xlsynth_codegen::emit_system_verilog_with_sources(
        &package,
        &BlockCodegenOptions::default(),
        Vec::new(),
    )
    .unwrap();
    assert!(rtl.system_verilog.contains("selected__dim0"));
    let dimension = map
        .signals
        .iter()
        .find(|s| s.expression.as_deref() == Some("selected__dim0"))
        .unwrap();
    assert_eq!(dimension.node_id, 5);
    assert_eq!(dimension.positions[0].fileno, 7);
    assert!(
        map.signals
            .iter()
            .find(|s| s.node_id == 4)
            .unwrap()
            .expression
            .is_none()
    );
}
