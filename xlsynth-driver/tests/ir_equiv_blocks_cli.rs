// SPDX-License-Identifier: Apache-2.0

//! Combinational block equivalence with calls preserved by bx2ir.

#![cfg(feature = "has-bitwuzla")]

use std::fs;
use std::process::Command;

use serde_json::Value;
use test_case::test_case;

#[test_case("not", 0, "proved"; "matching_callees")]
#[test_case("identity", 1, "disproved"; "different_leaf_bodies")]
fn resolves_transitive_calls_per_package(rhs_op: &str, exit_code: i32, status: &str) {
    let dir = tempfile::tempdir().unwrap();
    for (file, op) in [("lhs.ir", "not"), ("rhs.ir", rhs_op)] {
        let package = format!(
            r#"package test_pkg
fn leaf(x: bits[8] id=1) -> bits[8] {{
  ret y: bits[8] = {op}(x, id=2)
}}
fn helper(x: bits[8] id=3) -> bits[8] {{
  ret y: bits[8] = invoke(x, to_apply=leaf, id=4)
}}
top block pipe(x: bits[8], out: bits[8]) {{
  x: bits[8] = input_port(name=x, id=5)
  y: bits[8] = invoke(x, to_apply=helper, id=6)
  out: () = output_port(y, name=out, id=7)
}}
"#
        );
        fs::write(dir.path().join(file), package).unwrap();
    }
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(dir.path())
        .args([
            "ir-equiv-blocks",
            "lhs.ir",
            "rhs.ir",
            "--solver=bitwuzla",
            "--output_json=report.json",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(exit_code), "{output:?}");
    let report: Value =
        serde_json::from_slice(&fs::read(dir.path().join("report.json")).unwrap()).unwrap();
    assert_eq!(report["status"], status, "{report}");
}
