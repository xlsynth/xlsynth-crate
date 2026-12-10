// SPDX-License-Identifier: Apache-2.0

use xlsynth_vast::{DataKind, VastFile, VastFileType, is_system_verilog_keyword};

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
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("top").unwrap();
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
    let mut file = VastFile::new(VastFileType::Verilog);
    let module = file.add_module("logic").unwrap();
    let ty = file.make_scalar_type();
    file.add_wire(module, "bit", &ty).unwrap();
    assert!(file.add_reg(module, "wire", &ty).is_err());
    assert_eq!(file.emit(), include_str!("goldens/verilog_names.golden.v"));
}

#[test]
fn rejects_keywords_in_generate_scopes() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("child").unwrap();
    let zero = file.make_unsized_decimal_literal(0);
    let one = file.make_unsized_decimal_literal(1);
    let outer = file
        .add_generate_loop(module, "i", &zero, &one, None)
        .unwrap();
    let before = file.emit();
    assert!(
        file.generate_add_generate_loop(outer, "wire", &zero, &one, None)
            .is_err()
    );
    assert!(
        file.generate_add_generate_loop(outer, "j", &zero, &one, Some("case"))
            .is_err()
    );
    assert!(file.generate_add_localparam(outer, "wire", &zero).is_err());
    let ty = file.make_scalar_type();
    let def = file.make_def("reg", DataKind::Logic, &ty);
    assert!(
        file.generate_add_typed_localparam(outer, &def, &zero)
            .is_err()
    );
    assert_eq!(file.emit(), before);
}

#[test]
fn rejects_reserved_module_and_qualified_type_names() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    assert!(file.add_module("priority").is_err());
    assert!(
        file.make_instantiation("priority", "u_child", &[], &[], &[], &[])
            .is_err()
    );
    assert!(file.make_extern_package_type("package", "word_t").is_err());
    assert!(
        file.make_extern_package_type("bus::wire", "word_t")
            .is_err()
    );
    assert!(file.make_extern_package_type("bus_pkg", "reg").is_err());
    assert!(file.emit().is_empty());
}

#[test]
fn rejects_malformed_identifiers_and_unchecked_type_paths() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("top").unwrap();
    let bit = file.make_scalar_type();
    let before = file.emit();
    for name in ["wire ", " reg", "wire/**/", "1wire", r"\wire ", "a.b", ""] {
        assert!(file.add_module(name).is_err(), "{name:?}");
        assert!(file.add_reg(module, name, &bit).is_err(), "{name:?}");
    }
    for name in [
        "module",
        "reg",
        "pkg::reg",
        "wire::word_t",
        "inner::reg",
        "word_t ",
    ] {
        assert!(file.make_extern_type(name).is_err(), "{name:?}");
        assert!(
            file.make_extern_package_type("bus", name).is_err(),
            "{name:?}"
        );
    }
    for scope in ["bus:: wire", "wire::inner", "bus::::inner", "bus::"] {
        assert!(
            file.make_extern_package_type(scope, "word_t").is_err(),
            "{scope:?}"
        );
    }
    assert_eq!(file.emit(), before);
    file.make_extern_package_type("bus::inner", "word_t")
        .unwrap();
    file.make_extern_type("Type$1").unwrap();
    let mut verilog = VastFile::new(VastFileType::Verilog);
    verilog.make_extern_type("logic").unwrap();
    assert!(verilog.make_extern_type("wire").is_err());
}
