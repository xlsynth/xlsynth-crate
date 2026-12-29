// SPDX-License-Identifier: Apache-2.0

//! Direct Icarus evaluation of SystemVerilog constructs and port spelling.

use xlsynth_test_helpers::rtl_sim::{bindings, check_combinational_rtl_with_icarus};

#[test]
fn icarus_accepts_systemverilog_width_casts() {
    let source = r#"module selection(
  input wire [3:0] value,
  output wire result
);
  assign result = 1'(value >> 2);
endmodule
"#;
    check_combinational_rtl_with_icarus(
        source,
        "selection",
        &[(bindings(&[("value", "0110")]), bindings(&[("result", "1")]))],
    );
}

#[test]
fn icarus_preserves_input_and_output_names_with_underscores() {
    let source = r#"module public_oracle(
  input wire [7:0] left_value,
  input wire [7:0] _right__2,
  output wire [7:0] combined_value_3
);
  assign combined_value_3 = left_value + _right__2;
endmodule
"#;
    check_combinational_rtl_with_icarus(
        source,
        "public_oracle",
        &[(
            bindings(&[("left_value", "01000000"), ("_right__2", "00010010")]),
            bindings(&[("combined_value_3", "01010010")]),
        )],
    );
}

#[test]
fn icarus_preserves_legal_embedded_dollar_identifiers() {
    let source = r#"module public_oracle(
  input wire [7:0] left$value_1,
  output wire [7:0] result$value_2
);
  assign result$value_2 = left$value_1 + 8'h01;
endmodule
"#;
    check_combinational_rtl_with_icarus(
        source,
        "public_oracle",
        &[(
            bindings(&[("left$value_1", "01000001")]),
            bindings(&[("result$value_2", "01000010")]),
        )],
    );
}
