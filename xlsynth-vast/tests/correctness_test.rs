// SPDX-License-Identifier: Apache-2.0

//! Public regressions for type emission, literal bounds, and helper validation.

use xlsynth_vast::helpers::{
    RegisterDefinition, RegisterScope, add_registers, bitwise_or_reduce,
    bitwise_or_reduce_array_elements, logical_and_reduce, logical_or_reduce,
};
use xlsynth_vast::{Expr, IndexableExpr, LiteralFormat, VastFile, VastFileType};

/// Adds a named scalar expression belonging to the supplied file.
fn named_scalar(file: &mut VastFile, name: &str) -> Expr {
    let module = file.add_module("source").unwrap();
    let scalar = file.make_scalar_type();
    file.add_input(module, name, &scalar).unwrap().to_expr()
}

/// Adds a two-dimensional packed-array input with dimensions `[2][3]`.
fn packed_array_input(file: &mut VastFile) -> IndexableExpr {
    let module = file.add_module("array_source").unwrap();
    let element = file.make_bit_vector_type(8, false).unwrap();
    let array = file.make_packed_array_type(element, &[2, 3]).unwrap();
    file.add_input(module, "array", &array)
        .unwrap()
        .to_indexable_expr()
}

#[test]
#[should_panic(expected = "VAST handle belongs to a different file")]
fn signing_cast_rejects_a_foreign_operand() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let mut other = VastFile::new(VastFileType::SystemVerilog);
    let foreign = named_scalar(&mut other, "value");
    file.make_signed_cast(&foreign);
}

#[test]
fn signing_cast_flattens_packed_array_dimensions() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let array = packed_array_input(&mut file);
    let cast = file.make_unsigned_cast(&array.to_expr());
    let flat = file.make_indexable_expression(&cast);
    let error = bitwise_or_reduce_array_elements(&flat, &[2, 3], &mut file).unwrap_err();
    assert_eq!(
        error.to_string(),
        "packed-array dimensions do not match expression type: expected [], got [2, 3]"
    );
}

#[test]
fn zero_width_literals_are_rejected() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);

    assert!(file.make_literal("bits[0]:0", &LiteralFormat::Hex).is_err());
    assert!(
        file.make_literal("bits[0]:1", &LiteralFormat::UnsignedDecimal)
            .is_err()
    );
}

#[test]
fn excessive_literal_widths_are_rejected_without_large_allocations() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);

    assert!(
        file.make_literal("bits[1048577]:0", &LiteralFormat::UnsignedDecimal)
            .is_err()
    );
    assert!(
        file.make_literal("bits[18446744073709551616]:0", &LiteralFormat::Hex)
            .is_err()
    );
}

#[test]
fn maximum_width_zero_and_small_positive_literals_remain_compact() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let zero = file
        .make_literal("bits[1048576]:0", &LiteralFormat::UnsignedDecimal)
        .expect("the maximum supported zero literal is representable");
    let positive = file
        .make_literal("bits[1048576]:1", &LiteralFormat::UnsignedDecimal)
        .expect("the maximum supported positive literal is representable");

    assert_eq!(file.emit_expression(&zero), "1048576'd0");
    assert_eq!(file.emit_expression(&positive), "1048576'd1");
}

#[test]
fn expression_based_vector_types_reject_zero_literal_widths() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let zero = file.make_unsized_decimal_literal(0);

    let error = file.make_bit_vector_type_expr(&zero, false).unwrap_err();
    assert_eq!(
        error.to_string(),
        "bit-vector width must be greater than zero"
    );
}

#[test]
fn expression_based_vector_types_reject_negative_literal_widths() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let negative = file.make_unsized_decimal_literal(-1);

    let error = file
        .make_bit_vector_type_expr(&negative, false)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "bit-vector width must be greater than zero"
    );
}

#[test]
fn literal_width_validation_uses_the_emitted_signedness() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    for text in [
        "bits[1]:1",
        "bits[8]:255",
        "bits[64]:-9223372036854775808",
        "bits[130]:-1",
        "bits[130]:-9223372036854775809",
    ] {
        let negative = file
            .make_literal(text, &LiteralFormat::SignedDecimal)
            .unwrap();
        let error = file
            .make_bit_vector_type_expr(&negative, false)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "bit-vector width must be greater than zero"
        );
    }
    let unsigned = file
        .make_literal("bits[8]:255", &LiteralFormat::UnsignedDecimal)
        .unwrap();
    let ty = file.make_bit_vector_type_expr(&unsigned, false).unwrap();
    assert_eq!(file.type_width_as_int64(ty).unwrap(), 255);
}

#[test]
fn constant_width_casts_keep_the_full_rust_width_argument() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let x = named_scalar(&mut file, "x");
    for (width, expected) in [
        (1, "1'(x)"),
        (16, "16'(x)"),
        (i64::from(i32::MAX), "2147483647'(x)"),
        (i64::from(i32::MAX) + 1, "(64'h0000_0000_8000_0000)'(x)"),
        (i64::MAX, "(64'h7fff_ffff_ffff_ffff)'(x)"),
    ] {
        let cast = file.make_width_cast_i64(width, &x);
        assert_eq!(file.emit_expression(&cast), expected);
    }
}

#[test]
#[should_panic(expected = "cast width must be positive")]
fn constant_width_cast_rejects_zero() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let x = named_scalar(&mut file, "x");
    file.make_width_cast_i64(0, &x);
}

#[test]
#[should_panic(expected = "cast width must be positive")]
fn constant_width_cast_rejects_negative_widths() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let x = named_scalar(&mut file, "x");
    file.make_width_cast_i64(-1, &x);
}

#[test]
fn expression_based_single_bit_vectors_preserve_explicit_ranges() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("explicit_one_bit").unwrap();
    let one = file.make_unsized_decimal_literal(1);
    let vector = file.make_bit_vector_type_expr(&one, false).unwrap();
    file.add_input(module, "data", &vector).unwrap();

    let expected = r#"module explicit_one_bit(
  input wire [0:0] data
);

endmodule
"#;
    assert_eq!(file.emit(), expected);
}

#[test]
fn typed_parameter_ports_preserve_builtin_and_user_defined_type_identity() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("typed_parameters").unwrap();
    let scalar = file.make_scalar_type();
    let signed_vector = file.make_bit_vector_type(8, true).unwrap();
    let signed_integer = file.make_integer_type(true);
    let unsigned_integer = file.make_integer_type(false);
    let signed_int = file.make_int_type(true);
    let unsigned_int = file.make_int_type(false);
    let local_type = file.make_extern_type("payload_t").unwrap();
    let package_type = file
        .make_extern_package_type("bus_pkg", "payload_t")
        .unwrap();
    let one = file.make_unsized_decimal_literal(1);

    for (name, data_type) in [
        ("Flag", scalar),
        ("SignedVector", signed_vector),
        ("LegacyInteger", signed_integer),
        ("LegacyUnsigned", unsigned_integer),
        ("SystemInt", signed_int),
        ("SystemUnsigned", unsigned_int),
        ("LocalPayload", local_type),
        ("PackagePayload", package_type),
    ] {
        file.add_typed_parameter_port(module, name, &data_type, &one)
            .unwrap();
    }

    let expected = r#"module typed_parameters #(
  parameter logic Flag = 1,
  parameter logic signed [7:0] SignedVector = 1,
  parameter integer LegacyInteger = 1,
  parameter integer unsigned LegacyUnsigned = 1,
  parameter int SystemInt = 1,
  parameter int unsigned SystemUnsigned = 1,
  parameter payload_t LocalPayload = 1,
  parameter bus_pkg::payload_t PackagePayload = 1
);

endmodule
"#;
    assert_eq!(file.emit(), expected);
}

#[test]
fn builtin_and_external_type_casts_preserve_type_and_signedness() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let value = named_scalar(&mut file, "value");
    let scalar = file.make_scalar_type();
    let signed_scalar = file.make_bit_vector_type(1, true).unwrap();
    let unsigned_vector = file.make_bit_vector_type(8, false).unwrap();
    let signed_vector = file.make_bit_vector_type(8, true).unwrap();
    let signed_integer = file.make_integer_type(true);
    let unsigned_integer = file.make_integer_type(false);
    let signed_int = file.make_int_type(true);
    let unsigned_int = file.make_int_type(false);
    let local_type = file.make_extern_type("payload_t").unwrap();
    let package_type = file
        .make_extern_package_type("bus_pkg", "payload_t")
        .unwrap();

    let cases = [
        (scalar, "logic'(value)"),
        (signed_scalar, "signed'(logic'(value))"),
        (unsigned_vector, "unsigned'(type(logic [7:0])'(value))"),
        (signed_vector, "signed'(type(logic signed [7:0])'(value))"),
        (signed_integer, "integer'(value)"),
        (unsigned_integer, "unsigned'(integer'(value))"),
        (signed_int, "int'(value)"),
        (unsigned_int, "unsigned'(int'(value))"),
        (local_type, "payload_t'(value)"),
        (package_type, "bus_pkg::payload_t'(value)"),
    ];

    for (data_type, expected) in cases {
        let cast = file.make_type_cast(&data_type, &value).unwrap();
        assert_eq!(file.emit_expression(&cast), expected);
    }
}

#[test]
fn vector_type_casts_preserve_symbolic_width_expressions() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("symbolic_cast").unwrap();
    let default_width = file.make_unsized_decimal_literal(8);
    let width = file
        .add_parameter_port(module, "WIDTH", &default_width)
        .unwrap();
    let one = file.make_unsized_decimal_literal(1);
    let width_plus_one = file.make_add(&width.to_expr(), &one);
    let signed_width = file
        .make_bit_vector_type_expr(&width.to_expr(), true)
        .unwrap();
    let unsigned_width_plus_one = file
        .make_bit_vector_type_expr(&width_plus_one, false)
        .unwrap();
    let value = file.add_input(module, "value", &signed_width).unwrap();

    let signed_cast = file
        .make_type_cast(&signed_width, &value.to_expr())
        .unwrap();
    let unsigned_cast = file
        .make_type_cast(&unsigned_width_plus_one, &value.to_expr())
        .unwrap();

    assert_eq!(
        file.emit_expression(&signed_cast),
        "signed'(type(logic signed [WIDTH - 1:0])'(value))"
    );
    assert_eq!(
        file.emit_expression(&unsigned_cast),
        "unsigned'(type(logic [WIDTH + 1 - 1:0])'(value))"
    );
}

#[test]
fn register_groups_without_required_resets_return_errors_without_mutation() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let module = file.add_module("missing_reset").unwrap();
    let scalar = file.make_scalar_type();
    let clock = file.add_input(module, "clock", &scalar).unwrap();
    let data = file.add_input(module, "data", &scalar).unwrap();
    let register = file.add_logic(module, "state", &scalar).unwrap();
    let reset_value = file.make_literal("bits[1]:0", &LiteralFormat::Hex).unwrap();
    let before = file.emit();

    let error = add_registers(
        &clock.to_expr(),
        None,
        &[RegisterDefinition {
            reg: register.to_expr(),
            next: data.to_expr(),
            reset_value: Some(reset_value),
            enable: None,
        }],
        RegisterScope::Module(module),
        &mut file,
    )
    .expect_err("registers with reset values require reset signals");

    assert_eq!(
        error.to_string(),
        "reset signal is required when a register has a reset value"
    );
    assert_eq!(file.emit(), before);
}

#[test]
#[should_panic(expected = "VAST handle belongs to a different file")]
fn singleton_logical_or_reductions_reject_foreign_handles() {
    let mut source = VastFile::new(VastFileType::SystemVerilog);
    let foreign = named_scalar(&mut source, "foreign");
    let mut destination = VastFile::new(VastFileType::SystemVerilog);

    let _ = logical_or_reduce(&[foreign], false, &mut destination);
}

#[test]
#[should_panic(expected = "VAST handle belongs to a different file")]
fn singleton_logical_and_reductions_reject_foreign_handles() {
    let mut source = VastFile::new(VastFileType::SystemVerilog);
    let foreign = named_scalar(&mut source, "foreign");
    let mut destination = VastFile::new(VastFileType::SystemVerilog);

    let _ = logical_and_reduce(&[foreign], false, &mut destination);
}

#[test]
#[should_panic(expected = "VAST handle belongs to a different file")]
fn singleton_bitwise_or_reductions_reject_foreign_handles() {
    let mut source = VastFile::new(VastFileType::SystemVerilog);
    let foreign = named_scalar(&mut source, "foreign");
    let mut destination = VastFile::new(VastFileType::SystemVerilog);

    let _ = bitwise_or_reduce(&[foreign], &mut destination);
}

#[test]
#[should_panic(expected = "VAST handle belongs to a different file")]
fn array_reductions_reject_foreign_subjects_before_validating_dimensions() {
    let mut source = VastFile::new(VastFileType::SystemVerilog);
    let foreign = packed_array_input(&mut source);
    let mut destination = VastFile::new(VastFileType::SystemVerilog);

    let _ = bitwise_or_reduce_array_elements(&foreign, &[], &mut destination);
}

#[test]
fn array_reductions_reject_empty_zero_and_negative_dimensions() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let array = packed_array_input(&mut file);

    let empty = bitwise_or_reduce_array_elements(&array, &[], &mut file)
        .expect_err("packed-array reductions require explicit dimensions");
    assert_eq!(
        empty.to_string(),
        "packed-array reduction requires at least one dimension"
    );

    for invalid_dimensions in [[0, 3], [2, -1]] {
        let error = bitwise_or_reduce_array_elements(&array, &invalid_dimensions, &mut file)
            .expect_err("packed-array dimensions must be strictly positive");
        assert_eq!(
            error.to_string(),
            "packed-array dimensions must be greater than zero"
        );
    }
}

#[test]
fn array_reductions_reject_shapes_that_disagree_with_the_declared_type() {
    let mut file = VastFile::new(VastFileType::SystemVerilog);
    let array = packed_array_input(&mut file);

    let error = bitwise_or_reduce_array_elements(&array, &[2, 4], &mut file)
        .expect_err("reduction shape must match the declared packed array");

    assert_eq!(
        error.to_string(),
        "packed-array dimensions do not match expression type: expected [2, 3], got [2, 4]"
    );
}
