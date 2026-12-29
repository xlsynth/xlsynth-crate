// SPDX-License-Identifier: Apache-2.0

//! Check the pinned Icarus directly so the fuzzer cannot mask an upstream fix.
//! Drive wires at runtime because constant folding can give the right answer.

use std::time::Duration;
use xlsynth_test_helpers::{iverilog::required_iverilog_toolchain, make_test_tmpdir};

#[test]
#[ignore = "Checks the CI-pinned Icarus for issue #1795, section 2"]
fn wide_unsigned_division_by_one() {
    let tools = required_iverilog_toolchain().unwrap();
    let dir = make_test_tmpdir("icarus_workaround");
    let source = r#"module test;
  reg [64:0] dividend, divisor;
  wire [64:0] result = dividend / divisor;
  initial begin
    dividend = 65'h1_0000_0000_0000_0001;
    divisor = 1;
    #1 $display("%0d", result);
  end
endmodule
"#;
    let path = dir.path().join("test.sv");
    std::fs::write(&path, source).unwrap();
    let timeout = Duration::from_secs(10);
    let executable = tools
        .compile(dir.path(), &[path], "test", &[], timeout)
        .unwrap();
    let stdout = tools.run(dir.path(), &executable, timeout).unwrap();
    let actual = stdout.trim();
    let correct = (1u128 << 64) + 1;
    let url = "https://github.com/steveicarus/iverilog/issues/1795";
    if actual == correct.to_string() {
        panic!(
            "Good news! Icarus Verilog issue #1795 (section 2) appears fixed. {url}\n\
             This test intentionally fails when Icarus returns the correct quotient ({correct}).\n\
             If this is the CI pin, remove hits_icarus_div_bug and the check_icarus skip in vast_assignments.rs.\n\
             Delete this module and its --ignored CI command, update both FUZZ.md files and rerun the assignment tests.\n\
             Do not change the expected buggy result to make this test pass."
        );
    }
    assert_eq!(
        actual, "0",
        "Unexpected Icarus result for {url}. Expected the known bug (0) or the correct result ({correct}). Investigate before removing the workaround.\n{source}"
    );
}
