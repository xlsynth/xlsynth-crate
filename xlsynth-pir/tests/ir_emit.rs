// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;

use xlsynth::IrPackage;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_emit::{GeneratedIr, format_generated_ir, format_ir_text};
use xlsynth_pir::ir_parser::Parser;

const XLS_FORMATS: [IrFormat; 2] = [IrFormat::XLS_COMPATIBLE, IrFormat::XLS_COMPATIBLE_WITH_FFI];

#[test]
fn xls_orders_forward_references_even_outside_the_top_call_graph() {
    let source = r#"package forward

block direct(in: bits[8], out: bits[8]) {
  in: bits[8] = input_port(name=in, id=9)
  result: bits[8] = invoke(in, to_apply=callee, id=10)
  out: () = output_port(result, name=out, id=11)
}

block leaf() {
}

top fn caller(x: bits[8] id=1) -> bits[8] {
  ret r: bits[8] = invoke(x, to_apply=callee, id=2)
}

block parent() {
  instantiation u(block=leaf, kind=block)
}

fn unused(x: bits[8] id=3) -> bits[8] {
  ret r: bits[8] = invoke(x, to_apply=other, id=4)
}

fn callee(x: bits[8] id=5) -> bits[8] {
  ret r: bits[8] = not(x, id=6)
}

fn other(x: bits[8] id=7) -> bits[8] {
  ret r: bits[8] = neg(x, id=8)
}
"#;
    let package = Parser::new(source).parse_and_verify_package().unwrap();
    for format in XLS_FORMATS {
        let text = package.emit_ir(format).unwrap();
        IrPackage::parse_ir(&text, None).unwrap();
        let ordered = Parser::new(&text).parse_and_verify_package().unwrap();
        let names: Vec<_> = ordered
            .members
            .iter()
            .map(|m| m.graph().name.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "callee", "caller", "other", "unused", "direct", "leaf", "parent"
            ]
        );
        assert_eq!(ordered.get_top_fn().unwrap().name, "caller");
    }
    assert_eq!(package.into_ir(IrFormat::Pir).unwrap(), source);
}

#[test]
fn a_package_must_define_children_before_parents() {
    let parent = r#"top block parent() {
  instantiation u(block=leaf, kind=block)
}"#;
    let package = format!("package forward\n\n{parent}\n\nblock leaf() {{\n}}\n");
    for format in XLS_FORMATS {
        assert!(format_ir_text(&package, format).is_err());
        assert_eq!(format_ir_text(parent, format).unwrap(), parent);
    }
}

#[test]
fn generated_pir_lowers_only_for_xls_and_native_wrappers_lift_only_for_pir() {
    let source = r#"package arithmetic

file_number 0 """a"b.x"""
file_number 1 """C:\tmp\foo.x"""

top fn carry(a: bits[8] id=1, b: bits[8] id=2, cin: bits[1] id=3) -> bits[1] {
  ret result: bits[1] = ext_carry_out(a, b, cin, id=4)
}
"#;
    let pir = format!("// preserve generated source\n{source}");
    let unchanged = format_generated_ir(GeneratedIr::Pir(&pir), IrFormat::Pir).unwrap();
    assert!(matches!(unchanged, Cow::Borrowed(_)));
    assert_eq!(unchanged, pir);

    for format in XLS_FORMATS {
        let text = format_generated_ir(GeneratedIr::Pir(&pir), format).unwrap();
        let native = IrPackage::parse_ir(&text, None).unwrap();
        let has_helpers = format == IrFormat::XLS_COMPATIBLE_WITH_FFI;
        assert_eq!(
            native.get_functions().unwrap().len(),
            if has_helpers { 2 } else { 1 }
        );
        let dump = native.to_string();
        for output in XLS_FORMATS {
            let unchanged = format_generated_ir(GeneratedIr::NativeXls(&dump), output).unwrap();
            assert!(matches!(unchanged, Cow::Borrowed(_)));
            assert_eq!(unchanged, dump);
        }
        if has_helpers {
            // Native file tables use verbatim quotes and backslashes. A PIR
            // source parser would stop at the quote or decode the tab escape.
            let recovered =
                format_generated_ir(GeneratedIr::NativeXls(&dump), IrFormat::Pir).unwrap();
            assert_eq!(recovered, source);
        }
    }
}

#[test]
fn ordinary_native_dumps_pass_through_in_all_formats() {
    let source = r#"package logic

top fn flip(x: bits[8] id=1) -> bits[8] {
  ret y: bits[8] = not(x, id=2)
}
"#;
    let dump = IrPackage::parse_ir(source, None).unwrap().to_string();
    for format in [
        IrFormat::Pir,
        IrFormat::XLS_COMPATIBLE,
        IrFormat::XLS_COMPATIBLE_WITH_FFI,
    ] {
        let output = format_generated_ir(GeneratedIr::NativeXls(&dump), format).unwrap();
        assert!(matches!(output, Cow::Borrowed(_)));
        assert_eq!(output, dump);
    }
}
