// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

fn prepare(path: &Path, rhs: &str, out: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(path)
        .args(["ir-fn-lean-prepare", "--lhs", "a.ir", "--rhs", rhs])
        .args(["--lhs-top", "first", "--rhs-top", "second"])
        .args(["--output-dir", out])
        .output()
        .unwrap()
}

// Verifies: Each top comes from its own input, including when both select
// different functions from one shared package.
// Catches: Reusing the left top, or reusing the package when the right differs.
#[test]
fn selects_each_top_from_its_own_input() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let ir = "package p
fn first(x: bits[8] id=1) -> bits[8] {
  ret a: bits[8] = neg(x, id=2)
}
fn second(x: bits[8] id=3) -> bits[8] {
  ret b: bits[8] = not(x, id=4)
}
";
    fs::write(path.join("a.ir"), ir).unwrap();
    let other = ir.replace("first", "unused").replace("not(x", "neg(x");
    fs::write(path.join("b.ir"), other).unwrap();
    let generated = |rhs: &str, out: &str| {
        let output = prepare(path, rhs, out);
        assert!(output.status.success(), "{output:?}");
        let generated = path.join(out).join("Generated");
        let lhs = fs::read_to_string(generated.join("Lhs.lean")).unwrap();
        let rhs = fs::read_to_string(generated.join("Rhs.lean")).unwrap();
        assert!(lhs.contains("def ir_first"));
        assert!(rhs.contains("def ir_second"));
        (lhs, rhs)
    };
    let shared = generated("a.ir", "shared");
    let different = generated("b.ir", "different");
    assert_eq!(shared.0, different.0);
    assert_ne!(shared.1, different.1);
}

// Verifies: A malformed left package is diagnosed before opening the right.
// Catches: Reading both files before validating the left.
#[test]
fn reports_left_parse_error_before_right_read_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    fs::write(path.join("a.ir"), "invalid IR").unwrap();
    let malformed = prepare(path, "a.ir", "shared");
    let missing = prepare(path, "missing.ir", "different");
    assert!(!malformed.status.success());
    assert!(!missing.status.success());
    assert!(!malformed.stderr.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&missing.stderr),
        String::from_utf8_lossy(&malformed.stderr)
    );
}
