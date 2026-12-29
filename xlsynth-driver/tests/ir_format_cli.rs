// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::process::Command;

use anyhow::Result;
use xlsynth_pir::ir::IrFormat;
use xlsynth_pir::ir_parser::Parser;

const DRIVER: &str = env!("CARGO_BIN_EXE_xlsynth-driver");

const CARRY: &str = r#"package arithmetic

top fn carry(a: bits[8] id=1, b: bits[8] id=2, cin: bits[1] id=3) -> bits[1] {
  ret result: bits[1] = ext_carry_out(a, b, cin, id=5)
}
"#;

#[test]
fn round_trip_and_rewrite_apply_lowering_at_emission() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("carry.ir"), CARRY)?;
    fs::write(
        dir.path().join("select.ir"),
        r#"package arithmetic

top fn carry(a: bits[8] id=1, b: bits[8] id=2, cin: bits[1] id=3) -> bits[1] {
  chosen: bits[8] = sel(cin, cases=[a, a], id=4)
  ret result: bits[1] = ext_carry_out(chosen, b, cin, id=5)
}
"#,
    )?;

    for command in [
        &["ir-round-trip", "carry.ir"][..],
        &[
            "ir-rewrite",
            "select.ir",
            "sel(selector=p, cases=[v, v])",
            "v",
            "--must-match",
        ],
    ] {
        let emit = |flags: &[&str]| -> Result<String> {
            let output = Command::new(DRIVER)
                .current_dir(dir.path())
                .args(command)
                .args(flags)
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "{command:?} {flags:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(String::from_utf8(output.stdout)?)
        };
        assert_eq!(emit(&[])?, CARRY);
        assert_eq!(emit(&["--ir-format=pir"])?, CARRY);

        let xls = "--ir-format=xls-compatible";
        let lowered = emit(&[xls])?;
        assert_eq!(lowered, emit(&[xls, "--extension-lowering=desugar"])?);
        assert_eq!(
            xlsynth::IrPackage::parse_ir(&lowered, None)?
                .get_functions()?
                .len(),
            1
        );
        assert!(
            !Parser::new(&lowered)
                .parse_and_verify_package()?
                .uses_pir_extensions()
        );

        let wrapped = emit(&[xls, "--extension-lowering=as-ffi"])?;
        assert_eq!(
            xlsynth::IrPackage::parse_ir(&wrapped, None)?
                .get_functions()?
                .len(),
            2
        );
        assert_eq!(
            Parser::new(&wrapped)
                .parse_and_verify_package()?
                .to_string(),
            CARRY
        );
    }
    Ok(())
}

#[test]
fn native_optimizer_preserves_xls_dumps_and_recovers_extensions_for_pir() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let package = Parser::new(CARRY).parse_and_verify_package()?;
    let wrapped = package.emit_ir(IrFormat::XLS_COMPATIBLE_WITH_FFI)?;
    let native = xlsynth::IrPackage::parse_ir(&wrapped, None)?;
    let dump = xlsynth::optimize_ir(&native, "carry")?.to_string();
    fs::write(dir.path().join("wrapped.ir"), &wrapped)?;
    let optimize = |args: &[&str]| -> Result<String> {
        let output = Command::new(DRIVER)
            .current_dir(dir.path())
            .args(["ir2opt", "wrapped.ir", "--top=carry"])
            .args(args)
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(String::from_utf8(output.stdout)?)
    };
    assert_eq!(optimize(&[])?, format!("{CARRY}\n"));
    assert_eq!(optimize(&["--ir-format=pir"])?, format!("{CARRY}\n"));

    // Lowering applies only to PIR produced by the augmented optimizer.
    // The native path must retain the exact dump, including existing helpers.
    let xls = "--ir-format=xls-compatible";
    assert_eq!(optimize(&[xls])?, dump);
    for (flag, format) in [
        ("--extension-lowering=desugar", IrFormat::XLS_COMPATIBLE),
        (
            "--extension-lowering=as-ffi",
            IrFormat::XLS_COMPATIBLE_WITH_FFI,
        ),
    ] {
        assert_eq!(optimize(&[xls, flag])?, dump);
        let augmented = optimize(&["--aug-opt=true", xls, flag])?;
        assert_eq!(augmented, format!("{}\n", package.emit_ir(format)?));
        xlsynth::IrPackage::parse_ir(&augmented, None)?;
    }
    Ok(())
}

#[test]
fn pir_rejects_explicit_extension_lowering_even_when_the_format_is_implicit() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("carry.ir");
    fs::write(&file, CARRY)?;
    for format in [None, Some("--ir-format=pir")] {
        for lowering in ["desugar", "as-ffi"] {
            let output = Command::new(DRIVER)
                .arg("ir-round-trip")
                .arg(&file)
                .args(format)
                .arg(format!("--extension-lowering={lowering}"))
                .output()?;
            assert!(!output.status.success());
            assert!(output.stdout.is_empty());
            let error = String::from_utf8(output.stderr)?;
            assert!(error.contains("--extension-lowering"), "{error}");
        }
    }
    Ok(())
}

#[test]
fn range_annotations_preserve_extensions_by_default_and_support_ffi() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("carry.ir"), CARRY)?;
    let pir = Command::new(DRIVER)
        .current_dir(dir.path())
        .args(["ir-annotate-ranges", "carry.ir"])
        .output()?;
    anyhow::ensure!(
        pir.status.success(),
        "{}",
        String::from_utf8_lossy(&pir.stderr)
    );
    assert_eq!(
        Parser::new(&String::from_utf8(pir.stdout)?)
            .parse_and_verify_package()?
            .to_string(),
        CARRY
    );
    let output = Command::new(DRIVER)
        .current_dir(dir.path())
        .args([
            "ir-annotate-ranges",
            "carry.ir",
            "--ir-format=xls-compatible",
            "--extension-lowering=as-ffi",
        ])
        .output()?;
    anyhow::ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let ir = String::from_utf8(output.stdout)?;
    assert!(
        ir.lines()
            .any(|line| line.contains("invoke(") && line.contains("// range:"))
    );
    assert_eq!(
        xlsynth::IrPackage::parse_ir(&ir, None)?
            .get_functions()?
            .len(),
        2
    );
    Ok(())
}

#[test]
fn cone_filenames_and_manifest_hash_the_emitted_bytes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("carry.ir"), CARRY)?;
    for lowering in ["as-ffi", "desugar"] {
        let output = Command::new(DRIVER)
            .current_dir(dir.path())
            .args([
                "ir-fn-mffcs",
                "carry.ir",
                "--min_internal_non_literal",
                "1",
                "--output_dir",
                lowering,
                "--ir-format=xls-compatible",
                "--extension-lowering",
                lowering,
            ])
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let path = dir.path().join(lowering);
        let manifest = fs::read_to_string(path.join("manifest.jsonl"))?;
        let entry: serde_json::Value = serde_json::from_str(manifest.lines().next().unwrap())?;
        let hash = entry["sha256"].as_str().unwrap();
        let ir = fs::read_to_string(path.join(format!("{hash}.ir")))?;
        assert_eq!(xlsynth_pir::ir_utils::ir_text_sha256(&ir), hash);
        assert_eq!(
            xlsynth::IrPackage::parse_ir(&ir, None)?
                .get_functions()?
                .len(),
            if lowering == "as-ffi" { 2 } else { 1 }
        );
    }
    Ok(())
}
