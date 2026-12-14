// SPDX-License-Identifier: Apache-2.0

//! Process-boundary checks for argument handling and output publication.
//! The library owns block semantics.

use std::path::Path;
use std::process::{Command, Output};

use xlsynth_lean::block;
use xlsynth_pir::ir_parser::Parser;

/// Shared swap-register fixture with reset, enable, and assertion behavior.
const BLOCK: &str = include_str!("../../xlsynth-lean/tests/fixtures/block_step.ir");
/// Runs the real command without inherited logging noise.
fn invoke(directory: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(directory)
        .env_remove("RUST_LOG")
        .arg("ir-block-to-lean")
        .args(arguments)
        .output()
        .unwrap()
}

// Verifies: Raw stdout and file output match the qualified sequential golden.
// Catches: Missing dispatch, output contamination, and changed model text.
#[test]
fn raw_stdout_and_file_match_the_sequential_golden() {
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(directory.path().join("input.ir"), BLOCK).unwrap();
    let golden = include_str!("../../xlsynth-lean/tests/fixtures/block_step.lean")
        .strip_prefix("-- SPDX-License-Identifier: Apache-2.0\n\n")
        .unwrap();
    let stdout = invoke(directory.path(), &["input.ir"]);
    assert!(stdout.status.success(), "{:?}", stdout);
    assert!(stdout.stderr.is_empty());
    assert_eq!(String::from_utf8(stdout.stdout).unwrap(), golden);

    let file = invoke(directory.path(), &["input.ir", "--output", "model.lean"]);
    assert!(file.status.success(), "{:?}", file);
    assert!(file.stdout.is_empty());
    assert!(file.stderr.is_empty());
    assert_eq!(
        std::fs::read_to_string(directory.path().join("model.lean")).unwrap(),
        golden
    );
}

// Verifies: Explicit selection overrides the top and resolves multiple blocks.
// Catches: Ignored top flags and silently selecting an ambiguous block.
#[test]
fn raw_top_overrides_the_package_top_and_resolves_ambiguity() {
    let directory = tempfile::tempdir().unwrap();
    let other = BLOCK
        .split_once("top block")
        .unwrap()
        .1
        .replace("swap(", "other(")
        .replace("id=", "id=10");
    let multiple = format!("{BLOCK}\nblock{other}");
    for input in [&multiple, &multiple.replace("top block", "block")] {
        std::fs::write(directory.path().join("input.ir"), input).unwrap();
        let output = invoke(directory.path(), &["input.ir", "--top", "other"]);
        assert!(output.status.success(), "{:?}", output);
        assert!(output.stderr.is_empty());
        let package = Parser::new(input).parse_and_validate_package().unwrap();
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            block::emit(&package, package.get_block("other").unwrap()).unwrap()
        );
    }
    let ambiguous = invoke(directory.path(), &["input.ir"]);
    assert_eq!(ambiguous.status.code(), Some(1));
    assert!(ambiguous.stdout.is_empty());
    assert!(
        String::from_utf8(ambiguous.stderr)
            .unwrap()
            .contains("multiple blocks; supply a block name")
    );
}

// Verifies: A saved block using ext_carry_out produces a Lean eval definition.
// Catches: Routing saved IR through a parser that rejects the PIR extension.
#[test]
fn accepts_pir_extension_in_saved_block() {
    let directory = tempfile::tempdir().unwrap();
    let ir = "package adder
top block adder(a: bits[1], carry: bits[1]) {
  a: bits[1] = input_port(name=a, id=1)
  c: bits[1] = ext_carry_out(a, a, a, id=2)
  carry: () = output_port(c, name=carry, id=3)
}";
    std::fs::write(directory.path().join("input.ir"), ir).unwrap();
    let output = invoke(directory.path(), &["input.ir"]);
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .contains("def eval")
    );
}

// Negative test: A two-bit load enable must fail and preserve the output file.
#[test]
fn invalid_block_preserves_existing_output() {
    let directory = tempfile::tempdir().unwrap();
    let directory = directory.path();
    std::fs::write(directory.join("model.lean"), "keep").unwrap();
    // old_a has two bits, but a register's load enable must have one.
    let invalid = BLOCK.replace("load_enable=en", "load_enable=old_a");
    std::fs::write(directory.join("input.ir"), invalid).unwrap();
    let output = invoke(directory, &["input.ir", "--output", "model.lean"]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let diagnostic = String::from_utf8(output.stderr).unwrap();
    for detail in ["load_enable", "bits[1]", "bits[2]"] {
        assert!(diagnostic.contains(detail), "{diagnostic}");
    }
    assert_eq!(
        std::fs::read_to_string(directory.join("model.lean")).unwrap(),
        "keep"
    );
}

/// Sharing requires the same support definitions and Lean toolchain, even
/// when none of the selected block's modules are present yet.
#[test]
fn conflicting_project_support_prevents_all_writes() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    std::fs::write(root.join("input.ir"), BLOCK)?;
    let project = root.join("lean");
    std::fs::create_dir_all(project.join("XlsynthLean"))?;
    for file in ["XlsynthLean/IR.lean", "lean-toolchain"] {
        let path = project.join(file);
        std::fs::write(&path, "keep")?;
        let output = invoke(root, &["input.ir", "--project-dir=lean"]);
        assert!(!output.status.success());
        let diagnostic = String::from_utf8(output.stderr)?;
        assert!(diagnostic.contains(file), "{diagnostic}");
        assert_eq!(std::fs::read_to_string(&path)?, "keep");
        std::fs::remove_file(path)?;
        assert!(!project.join("XlsRaw").exists());
        assert!(!project.join("lean-toolchain").exists());
        assert!(!project.join("XlsynthLean/IR.lean").exists());
    }
    Ok(())
}
