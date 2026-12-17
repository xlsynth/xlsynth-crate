// SPDX-License-Identifier: Apache-2.0

//! Compiles block2sv fixtures and checks their behavior with Icarus Verilog.

use pretty_assertions::assert_eq;
#[allow(dead_code)]
#[path = "support/block2sv_goldens.rs"]
mod fixtures;
use fixtures::*;
use std::fs;
use std::path::Path;
use std::time::Duration;
use xlsynth_pir::block2fn::combinational_block_to_fn;
use xlsynth_pir::ir::Type;
use xlsynth_pir::ir_eval::{FnEvalResult, eval_fn_in_package, eval_fn_in_package_value};
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_value_utils::flatten_ir_value_to_lsb0_bits_for_type;
use xlsynth_pir::random_inputs::generate_argument_sets_from_seed;
use xlsynth_pir::{IrBits, IrValue};
use xlsynth_test_helpers::rtl_sim::{Bindings, Icarus, Interface, LogicValue};

/// Compiles every successful fixture with a second SystemVerilog frontend.
#[test]
fn block2sv_generated_fixtures_compile_with_iverilog() {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv");
    let mut paths = Vec::new();
    collect_golden_fixtures(&directory, &mut paths).unwrap();
    paths.sort();

    let temporary_directory = tempfile::tempdir().expect("create iverilog input directory");
    let verilog_path = temporary_directory.path().join("generated.sv");
    let mut failures = Vec::new();
    for path in paths {
        let contents = fs::read_to_string(&path).unwrap();
        let fixture = parse_golden_fixture(&path, &contents).unwrap();
        if fixture.expects_error() {
            continue;
        }
        let output = match execute_golden_fixture(&fixture) {
            Ok(output) => output,
            Err(error) => {
                failures.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        fs::write(
            &verilog_path,
            format!("{}{output}", custom_port_types(&path)),
        )
        .expect("write generated SystemVerilog");
        if let Err(error) = tools.check_syntax(
            temporary_directory.path(),
            &[&verilog_path],
            &["SYNTHESIS"],
            Duration::from_secs(60),
        ) {
            failures.push(format!("{}: {error}", path.display()));
        }
    }
    assert!(
        failures.is_empty(),
        "{} generated SystemVerilog fixtures failed to compile:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Packs aggregate ports with array element zero and tuple tails at the LSB.
fn packed_port(value: &IrValue, ty: &Type) -> Result<LogicValue, String> {
    let mut bits = Vec::new();
    flatten_ir_value_to_lsb0_bits_for_type(value, ty, &mut bits)?;
    Ok(LogicValue::from_bits(&IrBits::from_lsb_is_0(&bits)))
}

/// Compares emitted updates with PIR before inlining or unrolling the block.
#[test]
fn array_updates_match_pir_evaluation() -> Result<(), Box<dyn std::error::Error>> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv/arrays");
    for name in [
        "counted_for_updates.golden.ir",
        "singleton_updates.golden.ir",
        "constant_aggregate_updates.golden.ir",
    ] {
        let path = directory.join(name);
        let fixture = parse_golden_fixture(&path, &fs::read_to_string(&path)?)?;
        let package = Parser::new(&fixture.source).parse_and_verify_package()?;
        let block = package
            .get_top_block()
            .expect("array fixture has a top block");
        let function = combinational_block_to_fn(block)?;
        let generated = execute_golden_fixture(&fixture)?;
        let mut simulator = Icarus::new(&generated, Interface::from_block(block, None)?)?;
        for args in generate_argument_sets_from_seed(&function, 0, 32) {
            let mut inputs = Bindings::new();
            for (param, arg) in function.param_nodes().zip(&args) {
                inputs.insert(param.param_name().to_owned(), packed_port(arg, &param.ty)?);
            }
            let expected = eval_fn_in_package_value(&package, &function, &args);
            let actual = simulator.evaluate(&inputs)?;
            assert_eq!(
                actual.outputs["out"],
                packed_port(&expected, &function.ret_ty)?,
                "{name}: {inputs:?}"
            );
        }
    }
    Ok(())
}

/// Simulates packed ports across flat connections, hierarchy, and custom types.
#[test]
fn packed_array_ports_connect_to_flat_vectors() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv");
    let cases = [
        (
            "arrays/multidimensional_update.golden.ir",
            r#"
module tb;
  logic [47:0] data = 48'h665544332211;
  logic [1:0] row = 0, column = 0;
  logic [7:0] value = 8'haa;
  logic [47:0] out;
  nested_update dut(.*);
  initial begin
    #1; if (out !== 48'h6655443322aa) $fatal(1, "element zero");
    row = 1; column = 2;
    #1; if (out !== 48'haa5544332211) $fatal(1, "last element");
    row = 3;
    #1; if (out !== data) $fatal(1, "invalid row");
    row = 0; column = 3;
    #1; if (out !== data) $fatal(1, "invalid column");
    $finish;
  end
endmodule
"#,
        ),
        (
            "hierarchy/packed_array_ports.golden.ir",
            r#"
module tb;
  logic [15:0] data = 16'h2211;
  logic [1:0] index = 0;
  logic [7:0] out;
  array_parent dut(.*);
  initial begin
    #1; if (out !== 8'h11) $fatal(1, "child element zero");
    index = 1;
    #1; if (out !== 8'h22) $fatal(1, "child element one");
    index = 3;
    #1; if (out !== 8'h22) $fatal(1, "clamped child output");
    $finish;
  end
endmodule
"#,
        ),
        (
            "hierarchy/shared_net_ranges.golden.ir",
            r#"
module tb;
  wire [7:0] a;
  wire [1:0] b;
  wire [11:0] seen;
  reg [7:0] external_a = 8'hzz;
  reg [1:0] external_b = 2'bzz;
  reg [5:0] child_drive = 6'bzzzzzz;
  wrapper dut(.*);
  assign a = external_a;
  assign b = external_b;
  assign dut.hi.io = child_drive;
  initial begin
    external_a = 8'hfe; external_b = 2'b01;
    #1; if (seen !== 12'b10_zzzz_zzzz_01) $fatal(1, "public to children");
    external_a = 8'hzz; child_drive = 6'b101100;
    #1; if (a !== 8'bzzzzzz10 || seen !== 12'b101100_zzzz01)
      $fatal(1, "child to public and private bits");
    external_a = 8'bzzzzzz01;
    #1; if (seen !== 12'bxx1100_zzzz01) $fatal(1, "two public bits contend");
    external_a = 8'hzz; external_b = 2'bzz; child_drive = 6'bzzzzzz;
    #1; if (seen !== 12'hzzz) $fatal(1, "all drivers released");
    $finish;
  end
endmodule
"#,
        ),
        (
            "arrays/custom_typed_array.golden.ir",
            r#"
module tb;
  logic [7:0] data = 8'h21;
  logic [1:0] index = 0;
  logic [3:0] replacement = 4'hf;
  logic [7:0] out;
  custom_typed_array dut(.*);
  initial begin
    #1; if (out !== 8'h2f) $fatal(1, "typed element zero");
    index = 1;
    #1; if (out !== 8'hf1) $fatal(1, "typed element one");
    index = 2;
    #1; if (out !== data) $fatal(1, "typed invalid index");
    $finish;
  end
endmodule
"#,
        ),
        (
            "extern/custom_typed_array_argument.golden.ir",
            r#"
module tb;
  logic [7:0] data, forwarded;
  logic [3:0] upper;
  typed_array_argument dut(.*);
  initial begin
    for (int i = 0; i < 256; i++) begin
      data = i; #1;
      if (upper !== data[7:4] || forwarded !== data)
        $fatal(1, "data=%h upper=%h forwarded=%h", data, upper, forwarded);
    end
    $finish;
  end
endmodule
"#,
        ),
        (
            "extern/custom_typed_scalar_argument.golden.ir",
            r#"
module tb;
  logic [7:0] data;
  wire selected;
  typed_scalar_argument dut(.*);
  initial begin
    for (int i = 0; i < 256; i++) begin
      data = i; #1;
      if (selected !== data[1]) $fatal(1, "extern bit 1 of %h was %b", data, selected);
    end
    $finish;
  end
endmodule
"#,
        ),
        (
            "structure/custom_typed_bit_slices.golden.ir",
            r#"
module tb;
  logic [7:0] data, forwarded;
  logic selected;
  logic [2:0] window;
  typed_bit_slices dut(.*);
  initial begin
    for (int i = 0; i < 256; i++) begin
      data = i; #1;
      if (selected !== data[1] || window !== data[5:3] || forwarded !== data)
        $fatal(1, "data=%h", data);
    end
    $finish;
  end
endmodule
"#,
        ),
    ];
    for (relative, testbench) in cases {
        let path = directory.join(relative);
        let fixture = parse_golden_fixture(&path, &fs::read_to_string(&path).unwrap()).unwrap();
        let generated = execute_golden_fixture(&fixture).unwrap();
        for input_type in [
            "logic [7:0]",
            "logic [1:0][3:0]",
            "logic [4:11]",
            "enum logic [7:0] { FIRST, LAST }",
        ] {
            let support = format!(
                "package types; typedef {input_type} input_t; typedef logic [7:0] output_t; endpackage\n"
            );
            simulate_typed_ports(
                &format!("{relative} ({input_type})"),
                &format!("{support}{generated}{testbench}"),
            );
        }
    }
}

/// Checks all encodings of an anonymous enum output, including unnamed values.
#[test]
fn anonymous_enum_output_preserves_every_bit_pattern() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens/block2sv/structure/inline_enum_output.golden.ir");
    let fixture = parse_golden_fixture(&path, &fs::read_to_string(&path).unwrap()).unwrap();
    let generated = execute_golden_fixture(&fixture).unwrap();
    let testbench = r#"
module tb;
  logic [1:0] data;
  wire [1:0] result;
  inline_enum_output dut(.*);
  initial begin
    for (int i = 0; i < 4; i++) begin
      data = i; #1;
      if (result !== data) $fatal(1, "enum encoding %b became %b", data, result);
    end
    $finish;
  end
endmodule
"#;
    simulate_typed_ports("anonymous enum output", &format!("{generated}{testbench}"));
}

/// Checks unsigned comparisons and registered slices of signed packed inputs.
#[test]
fn custom_typed_inputs_follow_xls_semantics_across_registers() {
    let testbench = r#"
module tb;
  logic clk = 0;
  logic [7:0] a, b;
  wire comb_lt, reg_lt, selected;
  typed_unsigned_compare comb(.a(a), .b(b), .lt(comb_lt));
  typed_registered_compare piped(.clk(clk), .a(a), .b(b), .lt(reg_lt), .selected(selected));

  task check(input logic [7:0] lhs, rhs);
    logic [1:0] previous;
    begin
      previous = {reg_lt, selected};
      a = lhs; b = rhs; #1;
      if (comb_lt !== (lhs < rhs)) $fatal(1, "unsigned compare %h < %h", lhs, rhs);
      if ({reg_lt, selected} !== previous) $fatal(1, "outputs changed before the clock");
      clk = 1; #1; clk = 0; #1;
      if (reg_lt !== (lhs < rhs) || selected !== lhs[1])
        $fatal(1, "registered compare/slice for %h, %h: got %b, %b", lhs, rhs, reg_lt, selected);
    end
  endtask

  initial begin
    check(8'h80, 8'h01);
    check(8'h02, 8'h80);
    check(8'h10, 8'h10);
    $finish;
  end
endmodule
"#;
    for layout in [
        xlsynth_codegen::Layout::None,
        xlsynth_codegen::Layout::Pipeline,
    ] {
        for emit_sv_types in [false, true] {
            let mut source = if emit_sv_types { CUSTOM_PORT_TYPES } else { "" }.to_owned();
            for relative in [
                "structure/custom_typed_unsigned_compare.golden.ir",
                "registers/custom_typed_registered_compare.golden.ir",
            ] {
                let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/goldens/block2sv")
                    .join(relative);
                let mut fixture =
                    parse_golden_fixture(&path, &fs::read_to_string(&path).unwrap()).unwrap();
                fixture.options.layout = layout;
                fixture.options.emit_sv_types = emit_sv_types;
                source.push_str(&execute_golden_fixture(&fixture).unwrap());
            }
            source.push_str(testbench);
            simulate_typed_ports(
                &format!("{layout:?}, emit_sv_types={emit_sv_types}"),
                &source,
            );
        }
    }
}

/// Checks named enum and packed-struct ports through a child instance.
#[test]
fn custom_typed_hierarchy_preserves_enum_values_and_struct_fields() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens/block2sv/hierarchy/custom_typed_ports.golden.ir");
    let mut fixture = parse_golden_fixture(&path, &fs::read_to_string(&path).unwrap()).unwrap();
    let testbench = r#"
module tb;
  data__1 data;
  wire data__1 result;
  wire types::pair_t forwarded;
  typed_parent dut(.*);

  task check(input data__1 value, expected_result);
    begin
      data = value; #1;
      if (result !== expected_result || forwarded.high_bit !== value[1] || forwarded.low_bit !== value[0])
        $fatal(1, "data=%b result=%b forwarded=%b", value, result, forwarded);
    end
  endtask

  initial begin
    check(ZERO, THREE);
    check(ONE, TWO);
    check(TWO, ONE);
    check(THREE, ZERO);
    $finish;
  end
endmodule
"#;
    for layout in [
        xlsynth_codegen::Layout::None,
        xlsynth_codegen::Layout::Pipeline,
    ] {
        fixture.options.layout = layout;
        let rtl = execute_golden_fixture(&fixture).unwrap();
        simulate_typed_ports(
            &format!("typed hierarchy {layout:?}"),
            &format!("{}{rtl}{testbench}", custom_port_types(&path)),
        );
    }
}

/// Compiles and runs a self-checking port testbench with its generated modules.
fn simulate_typed_ports(case: &str, source: &str) {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("typed.sv");
    fs::write(&path, source).unwrap();
    let timeout = Duration::from_secs(60);
    let binary = tools
        .compile(directory.path(), &[path], "tb", &[], timeout)
        .unwrap_or_else(|error| panic!("{case}: {error}"));
    tools
        .run(directory.path(), &binary, timeout)
        .unwrap_or_else(|error| panic!("{case}: {error}"));
}

/// Confirms both asynchronous reset polarities update state before a clock
/// edge.
#[test]
fn block2sv_asynchronous_resets_activate_between_clock_edges() {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv");
    let temporary_directory = tempfile::tempdir().expect("create asynchronous reset testbench");
    let source_path = temporary_directory.path().join("asynchronous_reset.sv");
    let cases = [
        (
            "registers/asynchronous_active_high_reset.golden.ir",
            "asynchronous_high",
            "rst",
            8,
            "1'b1",
            "1'b0",
            "8'h07",
        ),
        (
            "registers/asynchronous_active_low_reset.golden.ir",
            "asynchronous_low",
            "rst_n",
            16,
            "1'b0",
            "1'b1",
            "16'h00ff",
        ),
    ];

    for (relative, module, reset_port, width, asserted, released, reset_value) in cases {
        let path = directory.join(relative);
        let text = fs::read_to_string(&path).expect("read asynchronous-reset fixture");
        let fixture = parse_golden_fixture(&path, &text).expect("parse asynchronous-reset fixture");
        let generated = execute_golden_fixture(&fixture).expect("generate asynchronous-reset RTL");
        let testbench = format!(
            r#"module asynchronous_reset_tb;
  logic clock;
  logic reset;
  logic [{msb}:0] data;
  wire [{msb}:0] result;
  {module} dut(.clk(clock), .{reset_port}(reset), .data(data), .out(result));

  initial begin
    clock = 1'b0;
    reset = {released};
    data = '1;
    #1;
    clock = 1'b1;
    #1;
    if (result !== '1) $fatal(1, "failed to capture a non-reset value");
    clock = 1'b0;
    #1;
    reset = {asserted};
    #1;
    if (result !== {reset_value}) $fatal(1, "reset did not take effect between clock edges");
    data = '0;
    #1;
    if (result !== {reset_value}) $fatal(1, "reset value was not held");
    reset = {released};
    #1;
    if (result !== {reset_value}) $fatal(1, "reset release changed state without a clock");
    clock = 1'b1;
    #1;
    if (result !== '0) $fatal(1, "normal capture did not resume after reset");
    $finish;
  end
endmodule
"#,
            msb = width - 1
        );
        fs::write(&source_path, format!("{generated}\n{testbench}"))
            .expect("write asynchronous-reset testbench");
        let binary_path = tools
            .compile(
                source_path.parent().unwrap(),
                &[&source_path],
                "asynchronous_reset_tb",
                &["SYNTHESIS"],
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
        tools
            .run(
                source_path.parent().unwrap(),
                &binary_path,
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
    }
}

/// Checks extension operators against the independently implemented PIR
/// evaluator.
#[test]
fn block2sv_extension_operators_match_pir_evaluation() {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv/arithmetic");
    let examples = [
        "extended_carry_out.golden.ir",
        "extended_priority_encode.golden.ir",
        "extended_leading_zeros.golden.ir",
        "extended_normalize.golden.ir",
        "extended_nary_add.golden.ir",
    ];
    let temporary_directory = tempfile::tempdir().expect("create extension simulation directory");
    let source_path = temporary_directory.path().join("extension_equivalence.sv");

    for relative_path in examples {
        let path = directory.join(relative_path);
        let text = fs::read_to_string(&path).expect("read extension fixture");
        let fixture = parse_golden_fixture(&path, &text).expect("parse extension fixture");
        let package = Parser::new(&fixture.source)
            .parse_package()
            .expect("parse extension package");
        let Some(block) = package.get_top_block() else {
            panic!("extension fixture has no top block");
        };
        assert_eq!(block.output_ports().count(), 1);
        let function = combinational_block_to_fn(block).unwrap();
        let func = &function;
        let generated = execute_golden_fixture(&fixture).expect("generate extension RTL");

        let output_width = func.ret_ty.bit_count();
        let mut testbench = format!(
            "module extension_tb;\n  wire [{}:0] actual;\n",
            output_width - 1
        );
        let mut connections = Vec::new();
        for parameter in func.param_nodes() {
            let name = parameter.param_name();
            let width = parameter.ty.bit_count();
            testbench.push_str(&format!("  logic [{}:0] stimulus_{name};\n", width - 1));
            connections.push(format!(".{name}(stimulus_{name})"));
        }
        connections.push(format!(
            ".{}(actual)",
            block.port_name(block.output_ports().next().unwrap())
        ));
        testbench.push_str(&format!(
            "  {} dut({});\n  initial begin\n",
            func.name,
            connections.join(", ")
        ));

        let vectors = if func.params.is_empty() { 1 } else { 260 };
        let mut state = 0x6d2b_79f5_u64;
        for vector in 0..vectors {
            let mut arguments = Vec::new();
            for (index, parameter) in func.param_nodes().enumerate() {
                let width = parameter.ty.bit_count();
                assert!(width < 64, "extension fixture inputs must fit in u64");
                let mask = (1_u64 << width) - 1;
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let value = if func.params.len() == 1 && vector < 256 {
                    (vector as u64) & mask
                } else {
                    match vector {
                        0 => 0,
                        1 => mask,
                        2 if index == 0 => 1_u64 << (width - 1),
                        _ => state & mask,
                    }
                };
                testbench.push_str(&format!(
                    "    stimulus_{} = {width}'h{value:x};\n",
                    parameter.param_name()
                ));
                arguments.push(
                    xlsynth_pir::IrValue::make_ubits(width, value)
                        .expect("construct extension evaluator input"),
                );
            }
            let result = match eval_fn_in_package(&package, func, &arguments) {
                FnEvalResult::Success(result) => result.value,
                FnEvalResult::Failure(failure) => panic!(
                    "extension evaluator rejected {relative_path} vector {vector}: {:?}",
                    failure.assertion_failures
                ),
            };
            let expected = flatten_reference_value(&result, &func.ret_ty);
            testbench.push_str(&format!(
                "    #1; if (actual !== {output_width}'h{expected:x}) $fatal(1, \"vector {vector}: actual=%h expected={expected:x}\", actual);\n"
            ));
        }
        testbench.push_str("    $finish;\n  end\nendmodule\n");
        fs::write(&source_path, format!("{generated}\n{testbench}"))
            .expect("write extension equivalence testbench");

        let binary_path = tools
            .compile(
                source_path.parent().unwrap(),
                &[&source_path],
                "extension_tb",
                &["SYNTHESIS"],
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
        tools
            .run(
                source_path.parent().unwrap(),
                &binary_path,
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
    }
}

/// Checks hierarchical clock/reset wiring and child-aware pipeline latency.
#[test]
fn block2sv_hierarchy_preserves_child_latency_and_reset() {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv");
    let temporary_directory =
        tempfile::tempdir().expect("create hierarchical simulation directory");
    let source_path = temporary_directory.path().join("hierarchy_equivalence.sv");
    let cases = [
        (
            "hierarchy/child_reset_and_clock.golden.ir",
            r#"module hierarchy_tb;
  logic clock;
  logic reset;
  logic [7:0] data;
  wire [7:0] result;
  reset_parent dut(.parent_clk(clock), .parent_rst(reset), .data(data), .out(result));

  initial begin
    clock = 1'b0;
    reset = 1'b1;
    data = 8'ha5;
    #1;
    clock = 1'b1;
    #1;
    if (result !== 8'h00) $fatal(1, "child did not receive parent reset");
    clock = 1'b0;
    reset = 1'b0;
    #1;
    if (result !== 8'h00) $fatal(1, "child state changed without a parent clock");
    clock = 1'b1;
    #1;
    if (result !== 8'ha5) $fatal(1, "child did not receive parent clock");
    clock = 1'b0;
    data = 8'h3c;
    #1;
    if (result !== 8'ha5) $fatal(1, "child changed between parent clock edges");
    clock = 1'b1;
    #1;
    if (result !== 8'h3c) $fatal(1, "child data connectivity is incorrect");
    clock = 1'b0;
    reset = 1'b1;
    #1;
    if (result !== 8'h3c) $fatal(1, "synchronous child reset acted asynchronously");
    clock = 1'b1;
    #1;
    if (result !== 8'h00) $fatal(1, "forwarded child reset did not clear state");
    $finish;
  end
endmodule
"#,
        ),
        (
            "hierarchy/pipelined_parent.golden.ir",
            r#"module hierarchy_tb;
  logic clock;
  logic [7:0] data;
  wire [7:0] result;
  pipelined_parent dut(.clk(clock), .data(data), .out(result));

  task tick(input [7:0] value);
    begin data = value; #1; clock = 1'b1; #1; clock = 1'b0; #1; end
  endtask

  initial begin
    clock = 1'b0;
    tick(8'h10);
    if (result !== 8'hxx) $fatal(1, "combinational child output arrived early");
    tick(8'h20);
    if (result !== 8'h11) $fatal(1, "combinational child latency is not two cycles");
    tick(8'h30);
    if (result !== 8'h21) $fatal(1, "combinational child pipeline dropped data");
    $finish;
  end
endmodule
"#,
        ),
        (
            "hierarchy/pipelined_stateful_child.golden.ir",
            r#"module hierarchy_tb;
  logic clock;
  logic [7:0] data;
  wire [7:0] result;
  stateful_pipeline_parent dut(.parent_clk(clock), .data(data), .out(result));

  task tick(input [7:0] value);
    begin data = value; #1; clock = 1'b1; #1; clock = 1'b0; #1; end
  endtask

  initial begin
    clock = 1'b0;
    tick(8'ha1);
    if (result !== 8'hxx) $fatal(1, "stateful child output arrived after one cycle");
    tick(8'hb2);
    if (result !== 8'hxx) $fatal(1, "stateful child output arrived after two cycles");
    tick(8'hc3);
    if (result !== 8'ha1) $fatal(1, "stateful child latency is not three cycles");
    tick(8'hd4);
    if (result !== 8'hb2) $fatal(1, "stateful child pipeline dropped data");
    data = 8'hee;
    #2;
    if (result !== 8'hb2) $fatal(1, "stateful child changed without a clock");
    $finish;
  end
endmodule
"#,
        ),
        (
            "hierarchy/registered_child_feedback.golden.ir",
            r#"module hierarchy_tb;
  logic clock;
  logic reset;
  logic [7:0] step;
  wire [7:0] result;
  registered_feedback dut(.parent_clk(clock), .parent_reset(reset), .step(step), .out(result));

  task tick;
    begin #1; clock = 1'b1; #1; clock = 1'b0; #1; end
  endtask

  initial begin
    clock = 1'b0;
    reset = 1'b1;
    step = 8'h03;
    tick();
    if (result !== 8'h00) $fatal(1, "registered feedback did not reset");
    reset = 1'b0;
    tick();
    if (result !== 8'h03) $fatal(1, "registered feedback did not advance");
    tick();
    if (result !== 8'h06) $fatal(1, "registered feedback did not retain state");
    step = 8'h01;
    tick();
    if (result !== 8'h07) $fatal(1, "registered feedback ignored updated input");
    reset = 1'b1;
    tick();
    if (result !== 8'h00) $fatal(1, "registered feedback reset lost priority");
    $finish;
  end
endmodule
"#,
        ),
        (
            "extern/pipelined_external.golden.ir",
            r#"module hierarchy_tb;
  logic clock;
  logic [7:0] data;
  wire [7:0] result;
  external_pipeline dut(.clk(clock), .data(data), .out(result));

  task tick(input [7:0] value);
    begin data = value; #1; clock = 1'b1; #1; clock = 1'b0; #1; end
  endtask

  initial begin
    clock = 1'b0;
    tick(8'h12);
    if (result !== 8'hxx) $fatal(1, "external output arrived early");
    tick(8'h34);
    if (result !== 8'hed) $fatal(1, "external combinational latency is not two cycles");
    tick(8'h56);
    if (result !== 8'hcb) $fatal(1, "external pipeline dropped data");
    $finish;
  end
endmodule
"#,
        ),
    ];

    for (relative_path, testbench) in cases {
        let path = directory.join(relative_path);
        let text = fs::read_to_string(&path).expect("read hierarchical fixture");
        let fixture = parse_golden_fixture(&path, &text).expect("parse hierarchical fixture");
        let generated = execute_golden_fixture(&fixture).expect("generate hierarchical RTL");
        fs::write(&source_path, format!("{generated}\n{testbench}"))
            .expect("write hierarchical testbench");
        let binary_path = tools
            .compile(
                source_path.parent().unwrap(),
                &[&source_path],
                "hierarchy_tb",
                &["SYNTHESIS"],
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
        tools
            .run(
                source_path.parent().unwrap(),
                &binary_path,
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
    }
}

/// Confirms custom reset/enable templates preserve clocking and reset priority.
#[test]
fn block2sv_custom_register_template_preserves_reset_and_enable() {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/goldens/block2sv/registers/custom_reset_and_enable_template.golden.ir");
    let text = fs::read_to_string(&path).expect("read custom register fixture");
    let fixture = parse_golden_fixture(&path, &text).expect("parse custom register fixture");
    let generated = execute_golden_fixture(&fixture).expect("generate custom register RTL");
    let testbench = r#"module register_template_tb;
  logic clock;
  logic reset;
  logic enable;
  logic [7:0] data;
  wire [7:0] result;
  custom_reset_enable dut(.clk(clock), .reset(reset), .enable(enable), .data(data), .out(result));

  task tick;
    begin #1; clock = 1'b1; #1; clock = 1'b0; #1; end
  endtask

  initial begin
    clock = 1'b0;
    reset = 1'b1;
    enable = 1'b0;
    data = 8'ha5;
    tick();
    if (result !== 8'h05) $fatal(1, "custom reset value is incorrect");
    reset = 1'b0;
    tick();
    if (result !== 8'h05) $fatal(1, "disabled custom register changed");
    enable = 1'b1;
    tick();
    if (result !== 8'ha5) $fatal(1, "enabled custom register did not capture data");
    enable = 1'b0;
    data = 8'h3c;
    tick();
    if (result !== 8'ha5) $fatal(1, "disabled custom register lost its value");
    reset = 1'b1;
    enable = 1'b1;
    tick();
    if (result !== 8'h05) $fatal(1, "custom reset did not override enable");
    reset = 1'b0;
    tick();
    if (result !== 8'h3c) $fatal(1, "capture did not resume after custom reset");
    $finish;
  end
endmodule
"#;
    let directory = tempfile::tempdir().expect("create custom register testbench");
    let source_path = directory.path().join("custom_register.sv");
    fs::write(&source_path, format!("{generated}\n{testbench}"))
        .expect("write custom register testbench");
    let binary_path = tools
        .compile(
            source_path.parent().unwrap(),
            &[&source_path],
            "register_template_tb",
            &["SYNTHESIS"],
            Duration::from_secs(60),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
    tools
        .run(
            source_path.parent().unwrap(),
            &binary_path,
            Duration::from_secs(60),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
}

/// Compares actual simulated trace text with XLS format-directive semantics.
#[test]
fn block2sv_trace_formats_produce_expected_simulation_output() {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()
        .expect("iverilog tests require iverilog and vvp");
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/goldens/block2sv/debug");
    let temporary_directory = tempfile::tempdir().expect("create trace-format testbench");
    let source_path = temporary_directory.path().join("trace_formats.sv");
    let cases = [
        (
            "trace_formats.golden.ir",
            r#"module trace_tb;
  logic clock;
  logic flag;
  logic [7:0] data;
  logic [7:0] signed_value;
  wire [7:0] result;
  trace_formats dut(.clk(clock), .flag(flag), .data(data), .signed_value(signed_value), .out(result));

  initial begin
    clock = 1'b0;
    flag = 1'b0;
    data = 8'h2b;
    signed_value = 8'hfb;
    #1;
    clock = 1'b1;
    #1;
    clock = 1'b0;
    flag = 1'b1;
    #1;
    clock = 1'b1;
    #1;
    $finish(0);
  end
endmodule
"#,
            "plain=43 hex=2b padded=2b prefixed=0x2b binary=101011 padded_binary=00101011 prefixed_binary=0b00101011 signed=-5 unsigned=43",
        ),
        (
            "trace_escaped_literals.golden.ir",
            r#"module trace_tb;
  logic clock;
  logic flag;
  logic [11:0] data;
  wire [11:0] result;
  trace_escaped_literals dut(.clk(clock), .flag(flag), .data(data), .out(result));

  initial begin
    clock = 1'b0;
    flag = 1'b1;
    data = 12'h02b;
    #1;
    clock = 1'b1;
    #1;
    $finish(0);
  end
endmodule
"#,
            "progress 100% {value} = 02b",
        ),
    ];

    for (relative_path, testbench, expected) in cases {
        let path = directory.join(relative_path);
        let text = fs::read_to_string(&path).expect("read trace-format fixture");
        let fixture = parse_golden_fixture(&path, &text).expect("parse trace-format fixture");
        let generated = execute_golden_fixture(&fixture).expect("generate trace-format RTL");
        fs::write(&source_path, format!("{generated}\n{testbench}"))
            .expect("write trace-format testbench");
        let binary_path = tools
            .compile(
                source_path.parent().unwrap(),
                &[&source_path],
                "trace_tb",
                &[],
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
        let simulation = tools
            .run(
                source_path.parent().unwrap(),
                &binary_path,
                Duration::from_secs(60),
            )
            .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
        assert_eq!(
            simulation,
            format!("{expected}\n"),
            "trace output differs for {relative_path}"
        );
    }
}

/// Checks width-dependent ports and the decoded SystemVerilog string value.
#[test]
fn parameterized_external_block_applies_overrides_during_elaboration() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/extern/parameterized_extern.golden.ir"),
        r#"
module parameterized_rtl #(
  parameter integer WIDTH = 4,
  parameter LABEL = "default"
) (
  input wire [WIDTH-1:0] data,
  output wire [WIDTH-1:0] out
);
  assign out = LABEL == "wide \"mode\"" ? data : '0;
endmodule

module tb;
  logic [7:0] data = 8'ha5;
  wire [7:0] result;
  parameterized_wrapper dut(.data(data), .result(result));
  initial begin
    #1;
    if (result !== data) $fatal(1, "external parameter override lost data: %h", result);
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}

/// Keeps scalar bit slices and unsigned comparisons independent of an inout's
/// SV type.
#[test]
fn typed_scalar_inout_reads_follow_xls_semantics() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/structure/typed_scalar_inout.golden.ir"),
        r#"
module tb;
  logic [7:0] drive, limit;
  wire [7:0] io;
  wire selected, below;
  assign io = drive;
  typed_scalar_inout dut(.*);

  task check(input logic [7:0] value, threshold);
    begin
      drive = value; limit = threshold; #1;
      if (selected !== value[1] || below !== (value < threshold))
        $fatal(1, "io=%h limit=%h selected=%b below=%b", value, threshold, selected, below);
    end
  endtask

  initial begin
    check(8'h02, 8'h80);
    check(8'h80, 8'h01);
    check(8'h10, 8'h10);
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}

/// Preserves XLS indexing and unsigned values when reading a split typed inout.
#[test]
fn typed_split_inout_reads_follow_xls_semantics() {
    simulate_flat_fixture(
        r#"package typed_split

top block typed_split(io: bits[8], selected: bits[1], below: bits[1]) {
  ext_inout_net hi(bits[4])
  ext_inout_net lo(bits[4])
  io: () = ext_inout_port(name=io, net={hi, lo}, sv_type="logic signed [1:0][3:0]", id=1)
  high: bits[4] = ext_inout_read(net=hi, id=2)
  low: bits[4] = ext_inout_read(net=lo, id=3)
  bit: bits[1] = bit_slice(low, start=1, width=1, id=4)
  cmp: bits[1] = ult(high, low, id=5)
  selected: () = output_port(bit, name=selected, id=6)
  below: () = output_port(cmp, name=below, id=7)
}
"#,
        r#"
module tb;
  logic [7:0] drive;
  wire [7:0] io;
  wire selected, below;
  assign io = drive;
  typed_split dut(.*);
  initial begin
    drive = 8'h82; #1;
    if (selected !== 1'b1 || below !== 1'b0) $fatal(1, "io=%h", io);
    drive = 8'h18; #1;
    if (selected !== 1'b0 || below !== 1'b1) $fatal(1, "io=%h", io);
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}

/// Every participant sees the same four-state value when local or external
/// drivers release or contend.
#[test]
fn shared_inout_drivers_resolve_in_flat_layout() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/hierarchy/shared_inout.golden.ir"),
        include_str!("testdata/shared_inout_tb.sv"),
    )
    .unwrap();
}

#[test]
fn private_inout_exchanges_request_and_reply_with_a_released_cycle() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/hierarchy/private_request_reply.golden.ir"),
        include_str!("testdata/private_request_reply_tb.sv"),
    )
    .unwrap();
}

#[test]
fn independent_private_nets_keep_their_drivers_isolated() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/hierarchy/private_pin_modes.golden.ir"),
        r#"
module tb;
  reg [3:0] tx = 4'b1010, external_data = 4'bzzzz;
  reg oe = 0;
  wire [3:0] rx;
  host dut(.*);
  assign dut.reader.test_point = external_data;
  initial begin
    #1; if (rx !== 4'bzzzz || dut.writer.test_point !== 4'bzzzz) $fatal;
    oe = 1;
    #1; if (rx !== 4'bzzzz || dut.writer.test_point !== tx) $fatal;
    external_data = 4'b0101;
    #1; if (rx !== external_data || dut.writer.test_point !== tx ||
            dut.isolator.a !== external_data || dut.isolator.b !== tx) $fatal;
    oe = 0;
    #1; if (rx !== external_data || dut.writer.test_point !== 4'bzzzz) $fatal;
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}

/// Applies an opaque instance's width override when linking independent RTL.
#[test]
fn parameterized_opaque_extern_links_clock_and_bidirectional_pin() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/extern/opaque_extern.golden.ir"),
        r#"
module vendor_peripheral #(parameter WIDTH = 4) (
    output logic [WIDTH-1:0] result,
    input logic clk,
    inout wire pad,
    input logic [WIDTH-1:0] data);
  assign pad = data[WIDTH-1] ? data[0] : 1'bz;
  always_ff @(posedge clk) result <= {data[WIDTH-1:1], pad};
endmodule

module tb;
  logic clk = 0;
  logic [7:0] data = 8'h00;
  logic external_drive = 1;
  wire pin;
  wire [7:0] out;
  assign pin = external_drive ? 1'b1 : 1'bz;
  wrapper dut(.parent_clk(clk), .data(data), .pin(pin), .out(out));

  initial begin
    #1; clk = 1;
    #1; if (out !== 8'h01) $fatal(1, "external pin input was not sampled");
    clk = 0;
    external_drive = 0;
    data = 8'h80;
    #1; if (pin !== 1'b0) $fatal(1, "vendor output did not drive the wrapper pin");
    clk = 1;
    #1; if (out !== 8'h80) $fatal(1, "vendor clock or width override was not applied");
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}

/// Compiles and runs a testbench with flat generated RTL.
fn simulate_flat_fixture(ir: &str, testbench: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tools = xlsynth_test_helpers::iverilog::required_iverilog_toolchain()?;
    let pkg = Parser::new(ir).parse_and_validate_package()?;
    let directory = tempfile::tempdir()?;
    let source = directory.path().join("generated.sv");
    let rtl = xlsynth_codegen::emit_system_verilog(&pkg, &Default::default())?.system_verilog;
    fs::write(&source, format!("{rtl}\n{testbench}"))?;
    let binary = tools.compile(
        directory.path(),
        &[&source],
        "tb",
        &[],
        Duration::from_secs(30),
    )?;
    tools.run(directory.path(), &binary, Duration::from_secs(30))?;
    Ok(())
}

#[test]
fn repeated_inout_positions_are_tied_and_disjoint_spares_are_independent() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/hierarchy/repeated_inout_bits.golden.ir"),
        r#"
module tb;
  reg [7:0] stimulus;
  wire [7:0] t, i;
  wrapper dut(.*);
  assign t = stimulus;
  assign i = stimulus;
  task check(input [7:0] drive, input [7:0] expected);
    stimulus = drive;
    #1;
    if (t !== expected || i !== drive)
      $fatal(1, "drive=%b tied=%b expected=%b independent=%b", drive, t, expected, i);
  endtask
  initial begin
    check(8'bzz_zzzz_zz, 8'bzz_zzzz_zz);
    check(8'b1z_zzzz_zz, 8'b1z_zzzz_1z);
    check(8'bzz_zzzz_0z, 8'b0z_zzzz_0z);
    check(8'bz1_zzzz_zz, 8'bz1_zzzz_z1);
    check(8'bzz_zzzz_z0, 8'bz0_zzzz_z0);
    check(8'b1z_1010_0z, 8'bxz_1010_xz);
    check(8'bzz_zzzz_zz, 8'bzz_zzzz_zz);
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}

#[test]
fn sliced_child_transfers_and_releases_only_connected_lanes() {
    simulate_flat_fixture(
        include_str!("goldens/block2sv/hierarchy/sliced_child.golden.ir"),
        r#"
module tb;
  wire [7:0] pad, seen;
  reg [7:0] external_drive;
  reg [3:0] data;
  reg oe;
  wrapper dut(.*);
  assign pad = external_drive;
  initial begin
    oe = 0; data = 4'b1101; external_drive = 8'b1001_1001;
    #1; if (seen !== 8'b10_zz_1001) $fatal;
    external_drive = 'z; oe = 1;
    #1; if (pad !== 8'b01zz_zzzz || seen !== 8'bzz_1101_zz) $fatal;
    external_drive = 8'b10zz_1111;
    #1; if (pad !== 8'bxxzz_1111 || seen !== 8'b11_11xx_zz) $fatal;
    oe = 0; external_drive = 'z;
    #1; if (pad !== 8'bz || seen !== 8'bz) $fatal;
    $finish;
  end
endmodule
"#,
    )
    .unwrap();
}
