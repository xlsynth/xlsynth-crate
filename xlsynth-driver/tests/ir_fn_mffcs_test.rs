// SPDX-License-Identifier: Apache-2.0

mod testdata;

use std::process::Command;

#[test]
fn ir_fn_mffcs_emits_ranked_manifest_and_outputs() {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let ir_path =
        testdata::path("ir_fn_mffcs_test/ir_fn_mffcs_emits_ranked_manifest_and_outputs/in.ir");

    let out_dir = temp_dir.path().join("mffcs_out");

    let output = Command::new(driver)
        .arg("ir-fn-mffcs")
        .arg(ir_path.as_os_str())
        .arg("--output_dir")
        .arg(out_dir.as_os_str())
        .arg("--max_mffcs")
        .arg("8")
        .arg("--min_internal_non_literal")
        .arg("2")
        .output()
        .expect("ir-fn-mffcs invocation should run");

    assert!(
        output.status.success(),
        "ir-fn-mffcs failed: status={:?}\nstdout={}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let manifest_path = out_dir.join("manifest.jsonl");
    let manifest_text = std::fs::read_to_string(&manifest_path).expect("read manifest");
    let manifest_lines: Vec<&str> = manifest_text
        .lines()
        .filter(|line| !line.is_empty())
        .collect();
    assert!(
        !manifest_lines.is_empty(),
        "expected at least one manifest line; got empty manifest"
    );

    let first: serde_json::Value =
        serde_json::from_str(manifest_lines[0]).expect("parse first manifest line");
    assert_eq!(
        first["root_text_id"].as_u64(),
        Some(7),
        "expected meatiest root first in manifest"
    );
    let sha = first["sha256"]
        .as_str()
        .expect("sha256 should be present in manifest");
    let emitted_ir_path = out_dir.join(format!("{}.ir", sha));
    assert!(
        emitted_ir_path.exists(),
        "expected emitted MFFC file to exist: {}",
        emitted_ir_path.display()
    );
}

#[test]
fn ir_fn_mffcs_backfills_when_higher_ranked_cones_are_trivial() {
    let driver = env!("CARGO_BIN_EXE_xlsynth-driver");

    let temp_dir = tempfile::tempdir().expect("create tempdir");
    let ir_path = testdata::path(
        "ir_fn_mffcs_test/ir_fn_mffcs_backfills_when_higher_ranked_cones_are_trivial/in.ir",
    );

    let out_dir = temp_dir.path().join("mffcs_out");

    let output = Command::new(driver)
        .arg("ir-fn-mffcs")
        .arg(ir_path.as_os_str())
        .arg("--output_dir")
        .arg(out_dir.as_os_str())
        .arg("--max_mffcs")
        .arg("1")
        .arg("--min_internal_non_literal")
        .arg("3")
        .output()
        .expect("ir-fn-mffcs invocation should run");

    assert!(
        output.status.success(),
        "ir-fn-mffcs failed: status={:?}\nstdout={}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );

    let manifest_path = out_dir.join("manifest.jsonl");
    let manifest_text = std::fs::read_to_string(&manifest_path).expect("read manifest");
    let manifest_lines: Vec<&str> = manifest_text
        .lines()
        .filter(|line| !line.is_empty())
        .collect();
    assert_eq!(
        manifest_lines.len(),
        1,
        "expected the emit cap to apply after trivial cones are skipped"
    );

    let first: serde_json::Value =
        serde_json::from_str(manifest_lines[0]).expect("parse first manifest line");
    assert_eq!(
        first["root_text_id"].as_u64(),
        Some(10),
        "expected the driver to backfill to the next non-trivial ranked cone"
    );
}
