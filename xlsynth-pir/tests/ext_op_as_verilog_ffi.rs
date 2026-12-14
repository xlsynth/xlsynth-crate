// SPDX-License-Identifier: Apache-2.0

use xlsynth_pir::desugar_extensions::format_ir_text;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_parser::{ParseOrValidateError, Parser};

fn assert_wrapped_text_round_trips_via_pir(
    ir_text: &str,
    caller_name: &str,
    helper_name: &str,
) -> xlsynth_pir::ir::Package {
    let pkg = {
        let mut parser = Parser::new(ir_text);
        parser
            .parse_and_validate_package()
            .expect("parse/validate verilogffi-form PIR")
    };
    assert_eq!(pkg.members.len(), 1, "expected helper to be lifted away");
    assert!(
        pkg.get_fn(helper_name).is_none(),
        "wrapped ffi helper should not remain as a PIR function after parse"
    );
    assert!(
        pkg.get_fn(caller_name).is_some(),
        "expected caller function '{}' to remain after parse",
        caller_name
    );
    let wrapped_text = pkg.emit_ir(IrFormat::XLS_COMPATIBLE_WITH_FFI).unwrap();
    assert_eq!(wrapped_text, ir_text);
    assert_eq!(
        format_ir_text(&format!("// generated\n{ir_text}"), IrFormat::Pir).unwrap(),
        pkg.to_string()
    );
    pkg
}

fn assert_wrapped_text_parse_error_contains(ir_text: &str, expected_substr: &str) {
    let err = {
        let mut parser = Parser::new(ir_text);
        parser
            .parse_package()
            .expect_err("expected parse error for malformed wrapped PIR")
    };
    let msg = format!("{}", err);
    assert!(
        msg.contains(expected_substr),
        "unexpected parse error: {}",
        msg
    );

    let err = {
        let mut parser = Parser::new(ir_text);
        parser
            .parse_and_validate_package()
            .expect_err("expected parse error for malformed wrapped PIR")
    };
    match err {
        ParseOrValidateError::Parse(parse_err) => {
            let msg = format!("{}", parse_err);
            assert!(
                msg.contains(expected_substr),
                "unexpected parse error: {}",
                msg
            );
        }
        other => panic!("expected parse error, got {:?}", other),
    }
}

#[test]
fn lifting_uses_only_the_effective_code_template() {
    let ir = r##"package effective_template
#[ffi_proto("""code_template: "assign {return} = {x}; /* xlsynth_pir_ext=ext_clz;width=4;out_width=3;offset=0 */"
""")]
#[ffi_proto("""# code_template: "/* xlsynth_pir_ext=ext_clz;width=4;out_width=3;offset=0 */"
code_template : 'assign {return} = {x}[2:0];'
""")]
fn external(x: bits[4] id=1) -> bits[3] {
  ret low: bits[3] = bit_slice(x, start=0, width=3, id=2)
}
top fn main(x: bits[4] id=3) -> bits[3] {
  ret result: bits[3] = invoke(x, to_apply=external, id=4)
}
"##;
    xlsynth::IrPackage::parse_ir(ir, None).unwrap();
    let pkg = Parser::new(ir).parse_and_validate_package().unwrap();
    let external = pkg
        .get_fn("external")
        .expect("external declaration retained");
    assert_eq!(
        external.ffi_proto().unwrap().code_template.as_deref(),
        Some(b"assign {return} = {x}[2:0];".as_slice())
    );
    let main = pkg.get_fn("main").unwrap();
    assert!(matches!(
        &main.get_node(main.ret_node_ref.unwrap()).payload,
        xlsynth_pir::ir::NodePayload::Invoke { to_apply, .. } if to_apply == "external"
    ));
}

#[test]
fn lifted_invokes_preserve_helpers_used_by_extern_instantiations_or_maps() {
    let shared = r#"package mixed_uses

#[ffi_proto("""code_template: "pir_ext_clz {fn} (.arg({arg}), .out({return})); /* \170lsynth_pir_ext=ext_clz;width=4;out_width=3;offset=0 */"
""")]
fn external(arg: bits[4] id=1) -> bits[3] {
  ret low: bits[3] = bit_slice(arg, start=0, width=3, id=2)
}

fn caller(x: bits[4] id=3) -> bits[3] {
  ret result: bits[3] = invoke(x, to_apply=external, id=4)
}
"#;
    let extern_instance = r#"top block user(x: bits[4], out: bits[3]) {
  instantiation u(foreign_function=external, kind=extern)
  x: bits[4] = input_port(name=x, id=5)
  instantiation_input.6: () = instantiation_input(x, instantiation=u, port_name=arg, id=6)
  instantiation_output.7: bits[3] = instantiation_output(instantiation=u, port_name=return, id=7)
  out: () = output_port(instantiation_output.7, name=out, id=8)
}
"#;
    let map = r#"top fn user(xs: bits[4][2] id=5) -> bits[3][2] {
  ret result: bits[3][2] = map(xs, to_apply=external, id=6)
}
"#;
    for user in [extern_instance, map] {
        let ir = format!("{shared}\n{user}");
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        assert!(package.get_fn("external").is_some());
        let caller = package.get_fn("caller").unwrap();
        assert!(matches!(
            caller.get_node(caller.ret_node_ref.unwrap()).payload,
            xlsynth_pir::ir::NodePayload::ExtClz { .. }
        ));
        let emitted = package.emit_ir(IrFormat::XLS_COMPATIBLE_WITH_FFI).unwrap();
        let round_trip = Parser::new(&emitted).parse_and_validate_package().unwrap();
        assert_eq!(round_trip.to_string(), package.to_string());
    }
}

#[test]
fn map_in_wrapper_fallback_retains_its_callee_only_when_wrapper_survives() {
    let wrappers = r#"package fallback_maps

#[ffi_proto("""code_template: "/* xlsynth_pir_ext=ext_clz;width=4;out_width=3;offset=0 */" """)]
fn leaf(arg: bits[4] id=1) -> bits[3] {
  ret low: bits[3] = bit_slice(arg, start=0, width=3, id=2)
}

#[ffi_proto("""code_template: "/* xlsynth_pir_ext=ext_clz;width=4;out_width=3;offset=0 */" """)]
fn outer(arg: bits[4] id=3) -> bits[3] {
  xs: bits[4][1] = array(arg, id=4)
  ys: bits[3][1] = map(xs, to_apply=leaf, id=5)
  zero: bits[1] = literal(value=0, id=6)
  ret result: bits[3] = array_index(ys, indices=[zero], id=7)
}
"#;
    let invoke = r#"top fn user(x: bits[4] id=8) -> bits[3] {
  ret result: bits[3] = invoke(x, to_apply=outer, id=9)
}
"#;
    let map = r#"top fn user(xs: bits[4][2] id=8) -> bits[3][2] {
  ret result: bits[3][2] = map(xs, to_apply=outer, id=9)
}
"#;
    for (user, retain_helpers) in [(invoke, false), (map, true)] {
        let ir = format!("{wrappers}\n{user}");
        let package = Parser::new(&ir).parse_and_validate_package().unwrap();
        assert_eq!(package.get_fn("outer").is_some(), retain_helpers);
        assert_eq!(package.get_fn("leaf").is_some(), retain_helpers);
        let emitted = package.to_string();
        let round_trip = Parser::new(&emitted).parse_and_validate_package().unwrap();
        assert_eq!(round_trip.to_string(), emitted);
    }
}

#[test]
fn verilogffi_wrapped_ext_carry_out_round_trips_verbatim() {
    let ir_text = r#"package carry_out_wrapped

#[ffi_proto("""code_template: "pir_ext_carry_out {fn} (.lhs({lhs}), .rhs({rhs}), .c_in({c_in}), .out({return})); /* xlsynth_pir_ext=ext_carry_out;width=8 */"
""")]
fn __pir_ext__ext_carry_out__w8(lhs: bits[8] id=5, rhs: bits[8] id=6, c_in: bits[1] id=7) -> bits[1] {
  zero_ext.8: bits[9] = zero_ext(lhs, new_bit_count=9, id=8)
  zero_ext.9: bits[9] = zero_ext(rhs, new_bit_count=9, id=9)
  add.10: bits[9] = add(zero_ext.8, zero_ext.9, id=10)
  zero_ext.11: bits[9] = zero_ext(c_in, new_bit_count=9, id=11)
  add.12: bits[9] = add(add.10, zero_ext.11, id=12)
  bit_slice.13: bits[1] = bit_slice(add.12, start=8, width=1, id=13)
  ret identity.14: bits[1] = identity(bit_slice.13, id=14)
}

fn f(lhs: bits[8] id=1, rhs: bits[8] id=2, c_in: bits[1] id=3) -> bits[1] {
  ret r: bits[1] = invoke(lhs, rhs, c_in, to_apply=__pir_ext__ext_carry_out__w8, id=4)
}
"#;

    let _pkg =
        assert_wrapped_text_round_trips_via_pir(ir_text, "f", "__pir_ext__ext_carry_out__w8");
}

#[test]
fn verilogffi_wrapped_ext_prio_encode_msb_round_trips_verbatim() {
    let ir_text = r#"package prio_encode_msb_wrapped

#[ffi_proto("""code_template: "pir_ext_prio_encode {fn} (.arg({arg}), .out({return})); /* xlsynth_pir_ext=ext_prio_encode;width=4;lsb_prio=false */"
""")]
fn __pir_ext__ext_prio_encode__w4__lsb0(arg: bits[4] id=3) -> bits[3] {
  one_hot.4: bits[5] = one_hot(arg, lsb_prio=false, id=4)
  encode.5: bits[3] = encode(one_hot.4, id=5)
  ret identity.6: bits[3] = identity(encode.5, id=6)
}

fn f(arg: bits[4] id=1) -> bits[3] {
  ret r: bits[3] = invoke(arg, to_apply=__pir_ext__ext_prio_encode__w4__lsb0, id=2)
}
"#;

    let _pkg = assert_wrapped_text_round_trips_via_pir(
        ir_text,
        "f",
        "__pir_ext__ext_prio_encode__w4__lsb0",
    );
}

#[test]
fn verilogffi_wrapped_ext_prio_encode_lsb_round_trips_verbatim() {
    let ir_text = r#"package prio_encode_lsb_wrapped

#[ffi_proto("""code_template: "pir_ext_prio_encode {fn} (.arg({arg}), .out({return})); /* xlsynth_pir_ext=ext_prio_encode;width=4;lsb_prio=true */"
""")]
fn __pir_ext__ext_prio_encode__w4__lsb1(arg: bits[4] id=3) -> bits[3] {
  one_hot.4: bits[5] = one_hot(arg, lsb_prio=true, id=4)
  encode.5: bits[3] = encode(one_hot.4, id=5)
  ret identity.6: bits[3] = identity(encode.5, id=6)
}

fn f(arg: bits[4] id=1) -> bits[3] {
  ret r: bits[3] = invoke(arg, to_apply=__pir_ext__ext_prio_encode__w4__lsb1, id=2)
}
"#;

    let _pkg = assert_wrapped_text_round_trips_via_pir(
        ir_text,
        "f",
        "__pir_ext__ext_prio_encode__w4__lsb1",
    );
}

#[test]
fn verilogffi_wrapped_ext_clz_round_trips_verbatim() {
    let ir_text = r#"package clz_wrapped

#[ffi_proto("""code_template: "pir_ext_clz {fn} (.arg({arg}), .out({return})); /* xlsynth_pir_ext=ext_clz;width=4;out_width=3;offset=0 */"
""")]
fn __pir_ext__ext_clz__inw4__outw3__off0(arg: bits[4] id=3) -> bits[3] {
  reverse.4: bits[4] = reverse(arg, id=4)
  one_hot.5: bits[5] = one_hot(reverse.4, lsb_prio=true, id=5)
  encode.6: bits[3] = encode(one_hot.5, id=6)
  ret identity.7: bits[3] = identity(encode.6, id=7)
}

fn f(arg: bits[4] id=1) -> bits[3] {
  ret r: bits[3] = invoke(arg, to_apply=__pir_ext__ext_clz__inw4__outw3__off0, id=2)
}
"#;

    let _pkg = assert_wrapped_text_round_trips_via_pir(
        ir_text,
        "f",
        "__pir_ext__ext_clz__inw4__outw3__off0",
    );
}

#[test]
fn verilogffi_wrapped_ext_clz_accepts_verilog_literal_width_metadata() {
    let ir_text = r#"package clz_wrapped

#[ffi_proto("""code_template: "pir_ext_clz {fn} (.arg({arg}), .out({return})); /* xlsynth_pir_ext=ext_clz;width=32'h00000004;out_width=3;offset=0 */"
""")]
fn __pir_ext__ext_clz__w4(arg: bits[4] id=3) -> bits[3] {
  reverse.4: bits[4] = reverse(arg, id=4)
  one_hot.5: bits[5] = one_hot(reverse.4, lsb_prio=true, id=5)
  encode.6: bits[3] = encode(one_hot.5, id=6)
  ret identity.7: bits[3] = identity(encode.6, id=7)
}

fn f(arg: bits[4] id=1) -> bits[3] {
  ret r: bits[3] = invoke(arg, to_apply=__pir_ext__ext_clz__w4, id=2)
}
"#;

    let pkg = {
        let mut parser = Parser::new(ir_text);
        parser.parse_and_validate_package().expect("parse/validate")
    };
    assert_eq!(pkg.members.len(), 1, "expected helper to be lifted away");
    assert!(pkg.get_fn("__pir_ext__ext_clz__w4").is_none());
    assert!(
        pkg.to_string()
            .contains("ext_clz(arg, offset=0, new_bit_count=3, id=2)"),
        "expected helper invoke to be lifted to ext_clz"
    );
}

#[test]
fn verilogffi_wrapped_ext_clz_rejects_non_ascii_literal_base() {
    let ir_text = r#"package invalid_radix

#[ffi_proto("""code_template: "assign {return} = {arg}[2:0]; /* xlsynth_pir_ext=ext_clz;width=32'\u00e9;out_width=3;offset=0 */"
""")]
fn external(arg: bits[4] id=1) -> bits[3] {
  ret low: bits[3] = bit_slice(arg, start=0, width=3, id=2)
}
"#;
    xlsynth::IrPackage::parse_ir(ir_text, None).unwrap();
    assert_wrapped_text_parse_error_contains(
        ir_text,
        r#"invalid ext_clz width literal base: "32'é""#,
    );
}

#[test]
fn verilogffi_wrapped_ext_clz_accepts_escaped_verilog_literal_width_metadata() {
    let ir_text = r#"package clz_wrapped

#[ffi_proto("""code_template: "pir_ext_clz {fn} (.arg({arg}), .out({return})); /* xlsynth_pir_ext=ext_clz;width=32\'h00000004;out_width=3;offset=0 */"
""")]
fn __pir_ext__ext_clz__w4(arg: bits[4] id=3) -> bits[3] {
  reverse.4: bits[4] = reverse(arg, id=4)
  one_hot.5: bits[5] = one_hot(reverse.4, lsb_prio=true, id=5)
  encode.6: bits[3] = encode(one_hot.5, id=6)
  ret identity.7: bits[3] = identity(encode.6, id=7)
}

fn f(arg: bits[4] id=1) -> bits[3] {
  ret r: bits[3] = invoke(arg, to_apply=__pir_ext__ext_clz__w4, id=2)
}
"#;

    let pkg = {
        let mut parser = Parser::new(ir_text);
        parser.parse_and_validate_package().expect("parse/validate")
    };
    assert_eq!(pkg.members.len(), 1, "expected helper to be lifted away");
    assert!(pkg.get_fn("__pir_ext__ext_clz__w4").is_none());
    assert!(
        pkg.to_string()
            .contains("ext_clz(arg, offset=0, new_bit_count=3, id=2)"),
        "expected helper invoke to be lifted to ext_clz"
    );
}

#[test]
fn verilogffi_wrapped_ext_nary_add_round_trips_verbatim() {
    let ir_text = r#"package nary_add_wrapped

#[ffi_proto("""code_template: "pir_ext_nary_add {fn} (.op0({op0}), .op1({op1}), .op2({op2}), .out({return})); /* xlsynth_pir_ext=ext_nary_add;out_width=6;operand_signed=false,false,false;operand_negated=false,false,false;arch=brent_kung */"
""")]
fn __pir_ext__ext_nary_add__outw6__ops3_5_9__archbrent_kung(op0: bits[3] id=5, op1: bits[5] id=6, op2: bits[9] id=7) -> bits[6] {
  zero_ext.8: bits[6] = zero_ext(op0, new_bit_count=6, id=8)
  zero_ext.9: bits[6] = zero_ext(op1, new_bit_count=6, id=9)
  bit_slice.10: bits[6] = bit_slice(op2, start=0, width=6, id=10)
  add.11: bits[6] = add(zero_ext.8, zero_ext.9, id=11)
  add.12: bits[6] = add(add.11, bit_slice.10, id=12)
  ret identity.13: bits[6] = identity(add.12, id=13)
}

fn f(a: bits[3] id=1, b: bits[5] id=2, c: bits[9] id=3) -> bits[6] {
  ret r: bits[6] = invoke(a, b, c, to_apply=__pir_ext__ext_nary_add__outw6__ops3_5_9__archbrent_kung, id=4)
}
"#;

    let _pkg = assert_wrapped_text_round_trips_via_pir(
        ir_text,
        "f",
        "__pir_ext__ext_nary_add__outw6__ops3_5_9__archbrent_kung",
    );
}

#[test]
fn verilogffi_wrapped_ext_nary_add_missing_required_term_attrs_is_rejected() {
    let ir_text = r#"package nary_add_wrapped_bad_attrs

#[ffi_proto("""code_template: "pir_ext_nary_add {fn} (.op0({op0}), .op1({op1}), .out({return})); /* xlsynth_pir_ext=ext_nary_add;out_width=6;operand_negated=false,false;arch=brent_kung */"
""")]
fn __pir_ext__ext_nary_add__outw6__ops3_5__archbrent_kung(op0: bits[3] id=5, op1: bits[5] id=6) -> bits[6] {
  zero_ext.7: bits[6] = zero_ext(op0, new_bit_count=6, id=7)
  zero_ext.8: bits[6] = zero_ext(op1, new_bit_count=6, id=8)
  add.9: bits[6] = add(zero_ext.7, zero_ext.8, id=9)
  ret identity.10: bits[6] = identity(add.9, id=10)
}

fn f(a: bits[3] id=1, b: bits[5] id=2) -> bits[6] {
  ret r: bits[6] = invoke(a, b, to_apply=__pir_ext__ext_nary_add__outw6__ops3_5__archbrent_kung, id=4)
}
"#;

    assert_wrapped_text_parse_error_contains(
        ir_text,
        "missing operand_signed for ext_nary_add metadata",
    );
}

#[test]
fn verilogffi_wrapped_ext_carry_out_operand_width_mismatch_is_rejected() {
    let ir_text = r#"package carry_out_wrapped_bad_invoke

#[ffi_proto("""code_template: "pir_ext_carry_out {fn} (.lhs({lhs}), .rhs({rhs}), .c_in({c_in}), .out({return})); /* xlsynth_pir_ext=ext_carry_out;width=8 */"
""")]
fn __pir_ext__ext_carry_out__w8(lhs: bits[8] id=5, rhs: bits[8] id=6, c_in: bits[1] id=7) -> bits[1] {
  literal.8: bits[1] = literal(value=0, id=8)
  ret identity.9: bits[1] = identity(literal.8, id=9)
}

fn f(lhs: bits[7] id=1, rhs: bits[8] id=2, c_in: bits[1] id=3) -> bits[1] {
  ret r: bits[1] = invoke(lhs, rhs, c_in, to_apply=__pir_ext__ext_carry_out__w8, id=4)
}
"#;

    assert_wrapped_text_parse_error_contains(
        ir_text,
        "invoke of wrapped ext_carry_out helper '__pir_ext__ext_carry_out__w8' operand 0 had type bits[7], expected bits[8]",
    );
}

#[test]
fn verilogffi_wrapped_ext_prio_encode_operand_width_mismatch_is_rejected() {
    let ir_text = r#"package prio_encode_wrapped_bad_invoke

#[ffi_proto("""code_template: "pir_ext_prio_encode {fn} (.arg({arg}), .out({return})); /* xlsynth_pir_ext=ext_prio_encode;width=4;lsb_prio=false */"
""")]
fn __pir_ext__ext_prio_encode__w4__lsb0(arg: bits[4] id=3) -> bits[3] {
  literal.4: bits[3] = literal(value=0, id=4)
  ret identity.5: bits[3] = identity(literal.4, id=5)
}

fn f(arg: bits[5] id=1) -> bits[3] {
  ret r: bits[3] = invoke(arg, to_apply=__pir_ext__ext_prio_encode__w4__lsb0, id=2)
}
"#;

    assert_wrapped_text_parse_error_contains(
        ir_text,
        "invoke of wrapped ext_prio_encode helper '__pir_ext__ext_prio_encode__w4__lsb0' operand 0 had type bits[5], expected bits[4]",
    );
}

#[test]
fn verilogffi_wrapped_ext_nary_add_operand_width_mismatch_is_rejected() {
    let ir_text = r#"package nary_add_wrapped_bad_invoke

#[ffi_proto("""code_template: "pir_ext_nary_add {fn} (.op0({op0}), .op1({op1}), .op2({op2}), .out({return})); /* xlsynth_pir_ext=ext_nary_add;out_width=6;operand_widths=3,5,9;operand_signed=false,false,false;operand_negated=false,false,false;arch=brent_kung */"
""")]
fn __pir_ext__ext_nary_add__outw6__ops3_5_9__archbrent_kung(op0: bits[3] id=5, op1: bits[5] id=6, op2: bits[9] id=7) -> bits[6] {
  literal.8: bits[6] = literal(value=0, id=8)
  ret identity.9: bits[6] = identity(literal.8, id=9)
}

fn f(a: bits[3] id=1, b: bits[4] id=2, c: bits[9] id=3) -> bits[6] {
  ret r: bits[6] = invoke(a, b, c, to_apply=__pir_ext__ext_nary_add__outw6__ops3_5_9__archbrent_kung, id=4)
}
"#;

    assert_wrapped_text_parse_error_contains(
        ir_text,
        "invoke of wrapped ext_nary_add helper '__pir_ext__ext_nary_add__outw6__ops3_5_9__archbrent_kung' operand 1 had type bits[4], expected bits[5]",
    );
}

#[test]
fn verilogffi_wrapped_helper_referenced_from_counted_for_is_rejected() {
    let ir_text = r#"package carry_out_wrapped_counted_for

#[ffi_proto("""code_template: "pir_ext_carry_out {fn} (.lhs({lhs}), .rhs({rhs}), .c_in({c_in}), .out({return})); /* xlsynth_pir_ext=ext_carry_out;width=8 */"
""")]
fn __pir_ext__ext_carry_out__w8(lhs: bits[8] id=5, rhs: bits[8] id=6, c_in: bits[1] id=7) -> bits[1] {
  literal.8: bits[1] = literal(value=0, id=8)
  ret identity.9: bits[1] = identity(literal.8, id=9)
}

fn f(init: bits[1] id=1) -> bits[1] {
  ret loop: bits[1] = counted_for(init, trip_count=2, stride=1, body=__pir_ext__ext_carry_out__w8, id=2)
}
"#;

    assert_wrapped_text_parse_error_contains(
        ir_text,
        "wrapped extension helper '__pir_ext__ext_carry_out__w8' is referenced from counted_for body by node 'loop' in 'f'",
    );
}
