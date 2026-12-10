// SPDX-License-Identifier: Apache-2.0

mod testdata;

#[test]
fn test_ir_structural_similarity_equiv_simple() {
    // Verbatim from ~/diff-test/lhs.ir and ~/diff-test/rhs.ir

    let tmp = tempfile::tempdir().unwrap();
    let lhs_path = testdata::path(
        "ir_structural_similarity_tests/ir_structural_similarity_equiv_simple/lhs.ir",
    );
    let rhs_path = testdata::path(
        "ir_structural_similarity_tests/ir_structural_similarity_equiv_simple/rhs.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-structural-similarity")
        .arg(lhs_path.to_str().unwrap())
        .arg(rhs_path.to_str().unwrap())
        .arg("--output-dir")
        .arg(tmp.path().to_str().unwrap())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Equiv (lhs_diff ≡ lhs_orig): OK"),
        "stdout=\n{}",
        stdout
    );
    assert!(
        stdout.contains("Equiv (rhs_diff ≡ rhs_orig): OK"),
        "stdout=\n{}",
        stdout
    );
}

#[test]
fn test_ir_structural_similarity_equiv_negation_variant() {
    // Verbatim from ~/diff-test-2/lhs.ir and ~/diff-test-2/rhs.ir

    let tmp = tempfile::tempdir().unwrap();
    let lhs_path = testdata::path(
        "ir_structural_similarity_tests/ir_structural_similarity_equiv_negation_variant/lhs2.ir",
    );
    let rhs_path = testdata::path(
        "ir_structural_similarity_tests/ir_structural_similarity_equiv_negation_variant/rhs2.ir",
    );

    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");
    let out = std::process::Command::new(driver)
        .arg("ir-structural-similarity")
        .arg(lhs_path.to_str().unwrap())
        .arg(rhs_path.to_str().unwrap())
        .arg("--output-dir")
        .arg(tmp.path().to_str().unwrap())
        .output()
        .unwrap();
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("Equiv (lhs_diff ≡ lhs_orig): OK"),
        "stdout=\n{}",
        stdout
    );
    assert!(
        stdout.contains("Equiv (rhs_diff ≡ rhs_orig): OK"),
        "stdout=\n{}",
        stdout
    );
}
