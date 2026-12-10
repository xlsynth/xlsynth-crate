// SPDX-License-Identifier: Apache-2.0

mod testdata;

#[test]
fn test_ir_round_trip_standalone_block() {
    let block_ir = include_str!(
        "testdata/ir_round_trip_block_tests/ir_round_trip_standalone_block/in.block.golden.ir"
    );

    let path = testdata::path(
        "ir_round_trip_block_tests/ir_round_trip_standalone_block/in.block.golden.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout, block_ir);
}

#[test]
fn test_ir_round_trip_package_with_top_block() {
    // Input package that includes a top block equivalent to the expected
    // emission.
    let input_ir = include_str!(
        "testdata/ir_round_trip_block_tests/ir_round_trip_package_with_top_block/in.golden.ir"
    );

    let path = testdata::path(
        "ir_round_trip_block_tests/ir_round_trip_package_with_top_block/in.golden.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout, input_ir);
}

#[test]
fn test_ir_round_trip_package_invalid_fn_but_valid_block_fails() {
    // Package starts with an invalid top fn (missing -> ...) but contains a
    // valid block. ir-round-trip should reject the malformed package
    // instead of recovering a later block member.
    let input_ir = r#"package p

top fn broken() {
}

block myb(a: bits[1], out: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  out: () = output_port(a, name=out, id=2)
}
"#;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("in.ir");
    std::fs::write(&path, input_ir).unwrap();

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("parse IR package should succeed"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn test_ir_round_trip_multi_output_block_preserves_order_and_ids() {
    let input = include_str!(
        "testdata/ir_round_trip_block_tests/ir_round_trip_multi_output_block_preserves_order_and_ids/multi.block.golden.ir"
    );
    let want = input; // Canonical emission should match exactly.

    let path = testdata::path(
        "ir_round_trip_block_tests/ir_round_trip_multi_output_block_preserves_order_and_ids/multi.block.golden.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout, want);
}

#[test]
fn test_ir_round_trip_block_with_attributes_and_pos() {
    let input = include_str!(
        "testdata/ir_round_trip_block_tests/ir_round_trip_block_with_attributes_and_pos/attrs.block.golden.ir"
    );
    let want_stripped = r#"package my_test

#[signature("""""")]
block attr_test(a: bits[1], out: bits[1]) {
  #![provenance(name="attr_test", kind="function")]
  a: bits[1] = input_port(name=a, id=1)
  out: () = output_port(a, name=out, id=2)
}
"#;

    let path = testdata::path(
        "ir_round_trip_block_tests/ir_round_trip_block_with_attributes_and_pos/attrs.block.golden.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    // Positions belong to actual input/output nodes and survive by default.
    let out1 = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(out1.status.success());
    let s1 = String::from_utf8_lossy(&out1.stdout);
    assert_eq!(s1, input);

    // Stripping positions applies to data-port nodes as well as computations.
    let out2 = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .arg("--strip-pos-attrs")
        .arg("true")
        .output()
        .unwrap();
    assert!(out2.status.success());
    let s2 = String::from_utf8_lossy(&out2.stdout);
    assert_eq!(s2, want_stripped);
}

#[test]
fn test_ir_round_trip_package_with_fn_and_block_members_in_order() {
    let input_pkg = include_str!(
        "testdata/ir_round_trip_block_tests/ir_round_trip_package_with_fn_and_block_members_in_order/mix.golden.ir"
    );
    let want = input_pkg;

    let path = testdata::path(
        "ir_round_trip_block_tests/ir_round_trip_package_with_fn_and_block_members_in_order/mix.golden.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-round-trip")
        .arg(path.to_str().unwrap())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(stdout, want);
}
