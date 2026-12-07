// SPDX-License-Identifier: Apache-2.0

use xlsynth_vast::is_system_verilog_keyword;

#[test]
fn recognizes_keywords_from_each_supported_language_revision() {
    for keyword in [
        "initial",
        "module",
        "endfunction",
        "logic",
        "always_comb",
        "priority",
        "unique",
        "unique0",
        "s_eventually",
        "implements",
        "interconnect",
        "nettype",
        "soft",
    ] {
        assert!(is_system_verilog_keyword(keyword), "keyword={keyword}");
    }
}

#[test]
fn keyword_recognition_is_exact_and_case_sensitive() {
    for identifier in [
        "",
        "Initial",
        "INITIAL",
        "module_",
        "_module",
        "module_name",
        "initial_value",
        "unique1",
        "clock",
        "result",
    ] {
        assert!(
            !is_system_verilog_keyword(identifier),
            "identifier={identifier}"
        );
    }
}

#[test]
fn rejects_keywords_across_declaration_scopes() {
    use xlsynth_vast::{VastFile, VastFileType};
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("top");
    let ty = file.make_bit_vector_type(8, false).unwrap();
    let zero = file.make_unsized_decimal_literal(0);
    let func = file.add_function(module, "compute", &ty).unwrap();
    for result in [
        file.add_wire(module, "reg", &ty),
        file.add_reg(module, "wire", &ty),
        file.add_logic(module, "always_ff", &ty),
        file.add_input(module, "input", &ty),
        file.add_output(module, "output", &ty),
        file.function_add_input(func, "case", &ty),
        file.function_add_reg(func, "logic", &ty),
    ] {
        assert!(
            result
                .unwrap_err()
                .0
                .contains("reserved SystemVerilog keyword")
        );
    }
    assert!(file.add_parameter(module, "parameter", &zero).is_err());
    assert!(file.add_function(module, "function", &ty).is_err());
    file.add_wire(module, "Reg", &ty).unwrap();
    file.add_reg(module, "wire_q", &ty).unwrap();
}

#[test]
fn verilog_allows_system_verilog_only_names() {
    use xlsynth_vast::{VastFile, VastFileType};
    let mut file = VastFile::new(VastFileType::Verilog);
    let module = file.add_module("logic");
    let ty = file.make_scalar_type();
    file.add_wire(module, "bit", &ty).unwrap();
    assert!(file.add_reg(module, "wire", &ty).is_err());
    assert_eq!(file.emit(), "module logic;\n  wire bit;\nendmodule\n");
}

#[test]
fn escaped_names_are_consistent_in_declarations_and_references() {
    use xlsynth_vast::{DataKind, VastFile, VastFileType};
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("priority");
    assert_eq!(file.module_name(module), "priority");
    let zero = file.make_unsized_decimal_literal(0);
    let one = file.make_unsized_decimal_literal(1);
    let outer = file
        .add_generate_loop(module, "i", &zero, &one, None)
        .unwrap();
    let inner = file.generate_add_generate_loop(outer, "wire", &zero, &one, Some("case"));
    let index = file.generate_genvar(inner);
    assert_eq!(file.logic_ref_name(index), "wire");
    let ty = file.make_scalar_type();
    let def = file.make_def("reg", DataKind::Logic, &ty);
    let param = file.generate_add_typed_localparam(inner, &def, &index.to_expr());
    let subject = file.make_indexable_expression(&param.to_expr());
    let selected = file.make_index(&subject, 0);
    assert_eq!(file.emit_expression(&selected.to_expr()), r"\reg ");
    let top = file.add_module("top");
    let inst = file
        .make_instantiation("priority", "u_child", &[], &[], &[], &[])
        .unwrap();
    file.add_member_instantiation(top, inst).unwrap();
    file.generate_add_localparam(inner, "value", &param.to_expr());
    let sv = file.emit();
    assert!(sv.contains(r"localparam logic \reg  = \wire ;"), "{sv}");
    assert!(sv.contains(r"localparam value = \reg ;"), "{sv}");
    assert!(sv.contains(r"begin : \case "), "{sv}");
    assert!(sv.contains(r"\priority  u_child ("), "{sv}");
}

#[test]
fn escapes_both_identifiers_in_qualified_types() {
    use xlsynth_vast::{VastFile, VastFileType};
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("top");
    let ty = file.make_extern_package_type("package", "reg");
    file.add_input(module, "data", &ty).unwrap();
    let sv = file.emit();
    assert!(sv.contains(r"\package ::\reg  data"), "{sv}");
}
