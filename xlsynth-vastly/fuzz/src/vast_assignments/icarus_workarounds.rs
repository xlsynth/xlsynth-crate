// SPDX-License-Identifier: Apache-2.0

//! These tests intentionally fail when the pinned Icarus gets the right answer.
//! That means a fuzzer workaround may be obsolete. Only the exact known
//! wrong answer passes. Tool failures and new wrong answers need investigation.
//!
//! Drive wires at runtime because constant folding can give the right answer.
//! Use handwritten SV so neither VAST nor the workarounds can mask a fix.

use std::time::Duration;
use xlsynth_test_helpers::{iverilog::required_iverilog_toolchain, make_test_tmpdir};

#[test]
#[ignore = "Checks the CI-pinned Icarus for issue #1795, section 2"]
fn wide_unsigned_division_by_one() {
    check_known_bug(
        1795,
        r#"
  reg [64:0] dividend, divisor;
  wire [64:0] result = dividend / divisor;
  initial begin
    dividend = 65'h1_0000_0000_0000_0001;
    divisor = 1;
  end"#,
        0,
        (1 << 64) + 1,
        "Remove hits_icarus_div_bug and the check_icarus skip so Icarus checks wide division by one.",
    );
}

#[test]
#[ignore = "Checks the CI-pinned Icarus for issue #1942"]
fn unsigned_all_ones_to_negative_power() {
    check_known_bug(
        1942,
        r#"
  reg [3:0] base;
  reg signed [1:0] exponent;
  wire [3:0] result = base ** exponent;
  initial begin
    base = 4'd15;
    exponent = -1;
  end"#,
        15,
        0,
        "Remove the unsigned all-ones case in hits_icarus_power_bug. If #1984 is also fixed, remove the whole helper and the unsigned exponent cast.",
    );
}

#[test]
#[ignore = "Checks the CI-pinned Icarus for issue #1984"]
fn wide_base_to_negative_power() {
    check_known_bug(
        1984,
        r#"
  reg [32:0] base;
  reg signed [1:0] exponent;
  wire [32:0] result = base ** exponent;
  initial begin
    base = 33'd1;
    exponent = -1;
  end"#,
        0,
        1,
        "Remove the wide-base case in hits_icarus_power_bug. If #1942 is also fixed, remove the whole helper and the unsigned exponent cast.",
    );
}

/// A correct answer is a cleanup reminder only for the pinned simulator.
#[track_caller]
fn check_known_bug(issue: u32, body: &str, known_bad: u128, correct: u128, cleanup: &str) {
    let tools = required_iverilog_toolchain().unwrap();
    let dir = make_test_tmpdir("icarus_workaround");
    let source =
        format!("module test;{body}\n  initial #1 $display(\"%0d\", result);\nendmodule\n");
    let path = dir.path().join("test.sv");
    std::fs::write(&path, &source).unwrap();
    let timeout = Duration::from_secs(10);
    let executable = tools
        .compile(dir.path(), &[path], "test", &[], timeout)
        .unwrap();
    let stdout = tools.run(dir.path(), &executable, timeout).unwrap();
    let actual = stdout.trim();
    let url = format!("https://github.com/steveicarus/iverilog/issues/{issue}");
    if actual == correct.to_string() {
        panic!(
            "Good news! Icarus Verilog issue #{issue} appears fixed. {url}\n\
             This test intentionally fails when Icarus returns the correct result ({correct}).\n\
             If this is the CI pin, clean up xlsynth-vastly/fuzz/src/vast_assignments.rs.\n\
             {cleanup}\n\
             Delete this test, update xlsynth-vastly/fuzz/FUZZ.md and rerun the assignment tests.\n\
             Do not change the expected buggy result to make this test pass."
        );
    }
    assert_eq!(
        actual,
        known_bad.to_string(),
        "Unexpected Icarus result for {url}. Expected the known bug ({known_bad}) or the correct result ({correct}). Investigate before removing the workaround.\n{source}"
    );
}
