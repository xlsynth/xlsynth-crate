// SPDX-License-Identifier: Apache-2.0

//! Check the BX source and typed record interface shared by both evaluators.

use std::fs;
use std::path::Path;
use std::process::Command;

use anyhow::Result;

/// Run the driver with relative paths so diagnostics are independent of the
/// temp directory.
fn eval(
    root: &Path,
    top: &str,
    records: &str,
    options: &[&str],
    expected_exit: i32,
) -> Result<(String, String)> {
    eval_file(root, "math.bx", top, records, options, expected_exit)
}

/// Keep the working directory independent of the source's import directory.
fn eval_file(
    root: &Path,
    source: &str,
    top: &str,
    records: &str,
    options: &[&str],
    expected_exit: i32,
) -> Result<(String, String)> {
    fs::write(root.join("inputs.irvals"), records)?;
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(root)
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1")
        .args([
            "bx-fn-eval",
            source,
            "--top",
            top,
            "--input-ir-path",
            "inputs.irvals",
        ])
        .args(options)
        .output()?;
    let stdout = String::from_utf8(output.stdout)?;
    let stderr = String::from_utf8(output.stderr)?;
    assert_eq!(
        output.status.code(),
        Some(expected_exit),
        "{top} {options:?}: {stdout}\n{stderr}"
    );
    Ok((stdout, stderr))
}

#[test]
fn selects_private_functions_and_binds_ir_keywords_by_bx_name() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("math.bx"),
        r#"fn stage(next: u8, next__bx_1: u8) -> u8 { next - next__bx_1 }
fn stage__bx_1() -> u8 { 42 }
"#,
    )?;
    let records = r#"{next__bx_1: bits[8]:3, next: bits[8]:10}
{next: bits[8]:1, next__bx_1: bits[8]:2}
"#;
    let (stdout, stderr) = eval(root, "stage", records, &[], 0)?;
    assert_eq!(stdout, "bits[8]:7\nbits[8]:255\n");
    assert_eq!(stderr, "");
    let (stdout, _) = eval(root, "stage__bx_1", "()\n", &[], 0)?;
    assert_eq!(stdout, "bits[8]:42\n");
    Ok(())
}

#[test]
fn both_modes_preserve_wide_aggregates_and_record_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("math.bx"),
        "pub fn swap(x: uN[129], ys: u4[2]) -> (u4[2], uN[129]) { (ys, x) }",
    )?;
    let records = r#"(bits[129]:0x1_0000_0000_0000_0000, [bits[4]:3, bits[4]:4])
(bits[129]:15, [bits[4]:1, bits[4]:2])
"#;
    let expected = r#"([bits[4]:3, bits[4]:4], bits[129]:0x1_0000_0000_0000_0000)
([bits[4]:1, bits[4]:2], bits[129]:0xf)
"#;
    for mode in [
        "--eval-mode=interp",
        "--eval-mode=pir-interp",
        "--eval-mode=jit",
    ] {
        let (stdout, stderr) = eval(root, "swap", records, &[mode], 0)?;
        assert_eq!(stdout, expected, "{mode}");
        assert_eq!(stderr, "", "{mode}");
    }
    Ok(())
}

#[test]
fn default_interpreter_infers_empty_array_types_from_the_bx_signature() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("math.bx"),
        "fn echo(next: u8[0]) -> u8[0] { next }",
    )?;
    for records in ["([])\n", "{next: []}\n"] {
        let (stdout, _) = eval(root, "echo", records, &[], 0)?;
        assert_eq!(stdout, "[]\n");
    }
    let (stdout, stderr) = eval(root, "echo", "([])\n", &["--eval-mode=jit"], 1)?;
    assert_eq!(stdout, "");
    assert_eq!(
        stderr,
        concat!(
            "xlsynth-driver: bx-fn-eval: math.bx: cannot JIT function 'echo': ",
            "unsupported PIR type: zero-length native C arrays are unsupported\n"
        )
    );
    Ok(())
}

#[test]
fn calls_bx_and_dslx_imports_and_linked_ir_from_the_selected_top() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir(root.join("lib"))?;
    fs::write(
        root.join("lib/scale.bx"),
        "pub fn twice(x: u8) -> u8 { x + x }",
    )?;
    fs::write(
        root.join("lib/adjust.x"),
        "pub fn invert(x: u8) -> u8 { !x }",
    )?;
    fs::write(
        root.join("linked.ir"),
        r#"package linked
top fn triple(x: bits[8]) -> bits[8] {
    doubled: bits[8] = add(x, x)
    ret result: bits[8] = add(doubled, x)
}
"#,
    )?;
    fs::write(
        root.join("math.bx"),
        r#"use scale;
use adjust;
extern fn triple(x: u8) -> u8;
pub fn combine(x: u8) -> u8 { triple(adjust::invert(scale::twice(x))) }
"#,
    )?;
    for mode in ["--eval-mode=pir-interp", "--eval-mode=jit"] {
        let options = ["--dslx-path=lib", "--link-ir=linked.ir", mode];
        let (stdout, _) = eval(root, "combine", "(bits[8]:124)\n", &options, 0)?;
        assert_eq!(stdout, "bits[8]:21\n");
    }
    Ok(())
}

#[test]
fn search_path_precedence_selects_the_bx_and_dslx_function_bodies() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    // The working directory is an implicit search root. Keep the source in
    // its own directory so we exercise the driver's source-directory fallback.
    for (name, tag) in [("src", 1), ("configured", 2), ("first", 3), ("second", 4)] {
        let path = root.join(name);
        fs::create_dir(&path)?;
        let body = format!("pub fn tag() -> u8 {{ u8:{tag} }}");
        fs::write(path.join("bx_choice.bx"), &body)?;
        fs::write(path.join("dslx_choice.x"), &body)?;
    }
    fs::write(
        root.join("src/math.bx"),
        r#"use bx_choice;
use dslx_choice;
fn selected() -> (u8, u8) { (bx_choice::tag(), dslx_choice::tag()) }"#,
    )?;
    fs::write(
        root.join("xlsynth-toolchain.toml"),
        r#"[toolchain.dslx]
dslx_path = ["configured"]
"#,
    )?;
    fs::create_dir(root.join("empty"))?;
    let run = |options: &[&str]| eval_file(root, "src/math.bx", "selected", "()\n", options, 0);
    for (options, expected) in [
        (&[][..], 2),
        (&["--dslx-path=first;second"], 3),
        (&["--dslx-path=second;first"], 4),
        (&["--dslx-path=empty;second"], 4),
        // An explicit path replaces the configured roots, even on a miss.
        (&["--dslx-path=empty"], 1),
    ] {
        let (stdout, stderr) = run(options)?;
        assert_eq!(
            stdout,
            format!("(bits[8]:{expected}, bits[8]:{expected})\n"),
            "{options:?}"
        );
        assert_eq!(stderr, "", "{options:?}");
    }

    // An implicit working-directory match wins before the explicit roots,
    // without changing how the other import is resolved.
    fs::write(root.join("bx_choice.bx"), "pub fn tag() -> u8 { 5 }")?;
    let (stdout, _) = run(&["--dslx-path=first;second"])?;
    assert_eq!(stdout, "(bits[8]:5, bits[8]:3)\n");
    Ok(())
}

#[test]
fn reports_the_bad_named_record_before_printing_results() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("math.bx"), "fn echo(next: u8) -> u8 { next }")?;
    let records = "{next: bits[8]:1}\n{wrong: bits[8]:2}\n";
    let (stdout, stderr) = eval(root, "echo", records, &[], 1)?;
    assert_eq!(stdout, "");
    assert_eq!(
        stderr,
        concat!(
            "xlsynth-driver: bx-fn-eval: inputs.irvals: named input sample 2 ",
            "does not match evaluator arguments: missing [\"next\"], unknown [\"wrong\"]\n"
        )
    );
    Ok(())
}

#[test]
fn diagnostics_locate_the_source_or_the_bad_argument_record() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(root.join("math.bx"), "fn echo(\n")?;
    let (_, stderr) = eval(root, "echo", "", &[], 1)?;
    assert_eq!(
        stderr,
        "xlsynth-driver: bx-fn-eval: math.bx:2:1: expected identifier, found 'end of input'\n"
    );
    fs::write(root.join("math.bx"), "fn echo(x: u8) -> u8 { x }")?;
    let (stdout, stderr) = eval(root, "echo", "(bits[8]:1)\n(bits[16]:2)\n", &[], 1)?;
    assert_eq!(stdout, "bits[8]:1\n");
    assert_eq!(
        stderr,
        concat!(
            "xlsynth-driver: bx-fn-eval: inputs.irvals: input record 2 for 'echo': ",
            "type mismatch for parameter 'x': expected bits[8], got bits[16]\n"
        )
    );
    Ok(())
}

#[test]
fn helper_failure_locates_the_check_and_stops_at_the_failing_record() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("math.bx"),
        r#"fn checked(x: u8) -> u8 {
    assert!(x != 0, "nonzero");
    x
}
fn echo(x: u8) -> u8 { checked(x) }"#,
    )?;
    let records = "(bits[8]:1)\n(bits[8]:0)\n(bits[8]:2)\n";
    for mode in ["--eval-mode=interp", "--eval-mode=jit"] {
        let (stdout, stderr) = eval(root, "echo", records, &[mode], 1)?;
        assert_eq!(stdout, "bits[8]:1\n");
        assert_eq!(
            stderr,
            concat!(
                "xlsynth-driver: bx-fn-eval: inputs.irvals: input record 2 for 'echo': ",
                "math.bx:2:5: assertion failed: nonzero\n"
            )
        );
    }
    Ok(())
}

#[test]
fn applies_the_bx_warning_policy_before_evaluation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::write(
        root.join("math.bx"),
        r#"block identity(clk, x: u8) -> u8 { x }
fn answer() -> u8 { 42 }
"#,
    )?;
    let warning =
        include_str!("bx_test_combinational_warning.golden.txt").replace("warning.bx", "math.bx");
    let (stdout, stderr) = eval(root, "answer", "()\n", &[], 1)?;
    assert_eq!(stdout, "");
    assert_eq!(
        stderr,
        format!("{warning}xlsynth-driver: bx-fn-eval: BX warnings treated as errors\n")
    );
    let (stdout, stderr) = eval(root, "answer", "()\n", &["--warnings-as-errors=false"], 0)?;
    assert_eq!(stdout, "bits[8]:42\n");
    assert_eq!(stderr, warning);
    Ok(())
}
