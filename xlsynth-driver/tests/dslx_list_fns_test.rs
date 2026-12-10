// SPDX-License-Identifier: Apache-2.0

mod testdata;

use std::process::Command;

#[test]
fn test_dslx_list_fns_jsonl_concrete_and_parametric() {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");

    let dslx_path =
        testdata::path("dslx_list_fns_test/dslx_list_fns_jsonl_concrete_and_parametric/list_me.x");

    let output = Command::new(driver)
        .arg("dslx-list-fns")
        .arg("--dslx_input_file")
        .arg(dslx_path.to_str().unwrap())
        .output()
        .expect("run driver");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().filter(|line| !line.is_empty()).collect();
    assert_eq!(lines.len(), 2, "stdout: {}", stdout);

    let add: serde_json::Value = serde_json::from_str(lines[0]).expect("valid JSONL record");
    assert_eq!(add["name"], "add");
    assert_eq!(add["is_parametric"], false);
    assert_eq!(add["return_type"], "uN[32]");
    assert_eq!(add["function_type"], "(uN[32], uN[32]) -> uN[32]");
    assert_eq!(add["params"][0]["name"], "a");
    assert_eq!(add["params"][0]["type"], "uN[32]");
    assert_eq!(add["params"][1]["name"], "b");
    assert_eq!(add["params"][1]["type"], "uN[32]");

    let id: serde_json::Value = serde_json::from_str(lines[1]).expect("valid JSONL record");
    assert_eq!(id["name"], "id");
    assert_eq!(id["is_parametric"], true);
    assert!(id["return_type"].is_null());
    assert!(id["function_type"].is_null());
    assert_eq!(id["parametric_bindings"][0]["name"], "N");
    let default_expr = id["parametric_bindings"][0]["default_expr"]
        .as_str()
        .expect("default expr should be a string");
    assert!(
        default_expr.contains("32"),
        "default expr should mention 32; got {}",
        default_expr
    );
}

#[test]
fn test_dslx_list_fns_json_array_format() {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");

    let dslx_path =
        testdata::path("dslx_list_fns_test/dslx_list_fns_json_array_format/single_fn.x");

    let output = Command::new(driver)
        .arg("dslx-list-fns")
        .arg("--dslx_input_file")
        .arg(dslx_path.to_str().unwrap())
        .arg("--format")
        .arg("json")
        .output()
        .expect("run driver");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let value: serde_json::Value = serde_json::from_str(&stdout).expect("valid JSON");
    let arr = value.as_array().expect("top-level array");
    assert_eq!(arr.len(), 1, "stdout: {}", stdout);
    let rec = &arr[0];
    assert_eq!(rec["name"], "neg");
    assert_eq!(rec["is_parametric"], false);
    assert_eq!(rec["return_type"], "sN[32]");
    assert_eq!(rec["function_type"], "(sN[32]) -> sN[32]");
}

#[test]
fn test_dslx_list_fns_excludes_test_and_quickcheck_annotated_functions() {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");

    let dslx_path = testdata::path(
        "dslx_list_fns_test/dslx_list_fns_excludes_test_and_quickcheck_annotated_functions/attrs.x",
    );

    let output = Command::new(driver)
        .arg("dslx-list-fns")
        .arg("--dslx_input_file")
        .arg(dslx_path.to_str().unwrap())
        .output()
        .expect("run driver");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let records: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("valid JSONL record"))
        .collect();

    assert_eq!(records.len(), 1, "stdout: {}", stdout);
    assert_eq!(records[0]["name"], "ordinary");
}

#[test]
fn test_dslx_list_fns_handles_missing_return_type_annotation() {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");

    let dslx_path = testdata::path(
        "dslx_list_fns_test/dslx_list_fns_handles_missing_return_type_annotation/inferred_ret.x",
    );

    let output = Command::new(driver)
        .arg("dslx-list-fns")
        .arg("--dslx_input_file")
        .arg(dslx_path.to_str().unwrap())
        .output()
        .expect("run driver");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let records: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_str(line).expect("valid JSONL record"))
        .collect();

    assert_eq!(records.len(), 1, "stdout: {}", stdout);
    assert_eq!(records[0]["name"], "inferred");
    assert!(records[0]["return_type"].is_null());
    assert!(records[0]["function_type"].is_null());
}
