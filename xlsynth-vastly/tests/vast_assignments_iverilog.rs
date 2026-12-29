// SPDX-License-Identifier: Apache-2.0

//! Simulate the assignments VAST emits in the contexts where signedness
//! matters.

#![cfg(feature = "iverilog-tests")]

#[path = "common/vastly.rs"]
mod vastly;

use xlsynth_test_helpers::rtl_sim::{Bindings, bindings, check_combinational_rtl_with_icarus};
use xlsynth_vast::{Expr, LiteralFormat, VastFile, VastFileType, VastModule};

/// Check the specified outputs of a single combinational module in both
/// simulators. Each case is an (inputs, expected outputs) pair of MSB-first
/// four-state bindings.
fn check_combinational_rtl(source: &str, cases: &[(Bindings, Bindings)]) {
    let module = vastly::check_combinational_rtl_with_vastly(source, cases);
    check_combinational_rtl_with_icarus(source, &module.module_name, cases);
}

/// Add an assignment without converting either operand to text.
fn assign(f: &mut VastFile, module: VastModule, lhs: &Expr, rhs: &Expr) {
    let assignment = f.make_continuous_assignment(lhs, rhs);
    f.add_member_continuous_assignment(module, assignment);
}

#[test]
fn negative_literals_keep_their_width_in_wider_assignments() {
    let mut f = VastFile::new(VastFileType::SystemVerilog);
    let module = f.add_module("widen_literals").unwrap();
    let signed = f.make_bit_vector_type(16, true).unwrap();
    let unsigned = f.make_bit_vector_type(16, false).unwrap();
    let minimum = f.add_output(module, "minimum", &signed).unwrap();
    let mixed = f.add_output(module, "mixed", &unsigned).unwrap();
    let min = f
        .make_literal("bits[8]:-128", &LiteralFormat::SignedDecimal)
        .unwrap();
    let minus_one = f
        .make_literal("bits[8]:-1", &LiteralFormat::SignedDecimal)
        .unwrap();
    let zero = f.make_literal("bits[16]:0", &LiteralFormat::Hex).unwrap();
    let sum = f.make_add(&zero, &minus_one);
    assign(&mut f, module, &minimum.to_expr(), &min);
    assign(&mut f, module, &mixed.to_expr(), &sum);

    // The signed assignment sign-extends 8'h80. The unsigned addition
    // zero-extends the already negated 8'hff.
    check_combinational_rtl(
        &f.emit(),
        &[(
            bindings(&[]),
            bindings(&[
                ("minimum", "1111111110000000"),
                ("mixed", "0000000011111111"),
            ]),
        )],
    );
}

/// Select a signed scalar on both sides of an assignment and, optionally,
/// through a bidirectional connection.
fn scalar_select_module(with_tran: bool) -> String {
    let mut f = VastFile::new(VastFileType::SystemVerilog);
    let module = f.add_module("dut").unwrap();
    let scalar = f.make_bit_vector_type(1, true).unwrap();
    let byte = f.make_bit_vector_type(8, false).unwrap();
    let a = f.add_input(module, "a", &scalar).unwrap();
    let b = f.add_wire(module, "b", &scalar).unwrap();
    let selected = f.add_output(module, "selected", &byte).unwrap();
    let whole = f.add_output(module, "whole", &byte).unwrap();

    let a_bit = f.make_index(&a.to_indexable_expr(), 0);
    let b_slice = f.make_slice(&b.to_indexable_expr(), 0, 0);
    assign(&mut f, module, &b_slice.to_expr(), &a_bit.to_expr());
    let selected_bit = if with_tran {
        let c = f.add_wire(module, "c", &scalar).unwrap();
        let c_bit = f.make_index(&c.to_indexable_expr(), 0);
        f.add_tran_selects(module, "link", 1, b_slice.to_expr(), c_bit.to_expr())
            .unwrap();
        let zero = f.make_unsized_decimal_literal(0);
        f.make_indexed_part_select(&c_bit.to_indexable_expr(), &zero, 1)
    } else {
        b_slice.to_expr()
    };
    assign(&mut f, module, &selected.to_expr(), &selected_bit);
    assign(&mut f, module, &whole.to_expr(), &b.to_expr());
    f.emit()
}

#[test]
fn selecting_a_signed_scalar_zero_extends_only_the_selected_value() {
    let cases = [
        ("0", "00000000", "00000000"),
        ("1", "00000001", "11111111"),
        ("x", "0000000x", "xxxxxxxx"),
        ("z", "0000000z", "zzzzzzzz"),
    ]
    .map(|(a, selected, whole)| {
        (
            bindings(&[("a", a)]),
            bindings(&[("selected", selected), ("whole", whole)]),
        )
    });
    check_combinational_rtl(&scalar_select_module(false), &cases);
    // Vastly does not support tran. Icarus also checks that each selected
    // scalar is a legal net connection and propagates all four states.
    check_combinational_rtl_with_icarus(&scalar_select_module(true), "dut", &cases);
}

#[test]
fn signing_a_narrow_divisor_changes_a_wide_dividend() {
    let mut f = VastFile::new(VastFileType::SystemVerilog);
    let module = f.add_module("wide_division").unwrap();
    let wide = f.make_bit_vector_type(129, true).unwrap();
    let narrow = f.make_bit_vector_type(3, false).unwrap();
    let a = f.add_input(module, "a", &wide).unwrap().to_expr();
    let b = f.add_input(module, "b", &narrow).unwrap().to_expr();
    let mixed_q = f.add_output(module, "mixed_q", &wide).unwrap();
    let signed_q = f.add_output(module, "signed_q", &wide).unwrap();
    let mixed = f.make_div(&a, &b);
    let signed_b = f.make_signed_cast(&b);
    let signed = f.make_div(&a, &signed_b);
    assign(&mut f, module, &mixed_q.to_expr(), &mixed);
    assign(&mut f, module, &signed_q.to_expr(), &signed);

    // The divisor is +2 either way. Its type determines whether the same
    // dividend bits represent +2^128 or -2^128.
    let zeros = "0".repeat(127);
    check_combinational_rtl(
        &f.emit(),
        &[(
            bindings(&[("a", &format!("10{zeros}")), ("b", "010")]),
            bindings(&[
                ("mixed_q", &format!("01{zeros}")),
                ("signed_q", &format!("11{zeros}")),
            ]),
        )],
    );
}

#[test]
fn signing_casts_bound_the_sum_before_widening() {
    for file_type in [VastFileType::Verilog, VastFileType::SystemVerilog] {
        let mut f = VastFile::new(file_type);
        let module = f.add_module("dut").unwrap();
        let nibble = f.make_bit_vector_type(4, false).unwrap();
        let byte = f.make_bit_vector_type(8, false).unwrap();
        let a = f.add_input(module, "a", &nibble).unwrap();
        let b = f.add_input(module, "b", &nibble).unwrap();
        let signed_sum = f.add_output(module, "signed_sum", &byte).unwrap();
        let unsigned_sum = f.add_output(module, "unsigned_sum", &byte).unwrap();
        let sum = f.make_add(&a.to_expr(), &b.to_expr());
        let signed = f.make_signed_cast(&sum);
        let unsigned = f.make_unsigned_cast(&sum);
        assign(&mut f, module, &signed_sum.to_expr(), &signed);
        assign(&mut f, module, &unsigned_sum.to_expr(), &unsigned);

        // 7 + 5 has a set sign bit at width four. 15 + 1 wraps at width four.
        let cases = [
            ("0111", "0101", "11111100", "00001100"),
            ("1111", "0001", "00000000", "00000000"),
        ]
        .map(|(a, b, signed, unsigned)| {
            (
                bindings(&[("a", a), ("b", b)]),
                bindings(&[("signed_sum", signed), ("unsigned_sum", unsigned)]),
            )
        });
        check_combinational_rtl(&f.emit(), &cases);
    }
}
