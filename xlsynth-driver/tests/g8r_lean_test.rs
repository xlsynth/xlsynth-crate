// SPDX-License-Identifier: Apache-2.0

#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

use serde_json::Value;
use xlsynth_g8r::gate_builder::{GateBuilder, GateBuilderOptions};
use xlsynth_lean::prepare_equivalence_target;

fn prepare_identity(root: &Path) {
    let mut builder = GateBuilder::new("identity".to_string(), GateBuilderOptions::no_opt());
    let input = builder.add_input("a".to_string(), 1);
    builder.add_output("result".to_string(), input);
    let graph = builder.build();
    prepare_equivalence_target(&graph, &graph)
        .unwrap()
        .write_to(&root.join("target"))
        .unwrap();
}

/// Exercise the CLI and require its exit status and fresh JSON report to agree.
fn check(root: &Path, lean: &Path, args: &[&str], proof: &str, expect_success: bool) -> Value {
    let invocation = tempfile::tempdir_in(root).unwrap();
    let body = invocation.path().join("Body.lean");
    std::fs::write(&body, proof).unwrap();
    let report_path = invocation.path().join("result.json");
    let output = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .args(args)
        .arg("--target-dir")
        .arg(root.join("target"))
        .arg("--proof")
        .arg(&body)
        .arg("--lean")
        .arg(lean)
        .arg("--output-json")
        .arg(&report_path)
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&std::fs::read(report_path).unwrap()).unwrap();
    assert_eq!(
        output.status.success(),
        expect_success,
        "{output:?} {report}"
    );
    assert_eq!(report["audit_performed"], expect_success, "{report}");
    if expect_success {
        assert_eq!(report["status"], "accepted_by_lean");
        assert!(report["native_checks_replayed"].is_u64());
    } else {
        assert_eq!(report["status"], "failed");
        assert!(report.get("native_checks_replayed").is_none());
        assert!(report["error"].is_string());
    }
    report
}

#[test]
fn failed_proof_json_preserves_version_and_process_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    prepare_identity(directory.path());
    let lean = directory.path().join("lean");
    std::fs::write(
        &lean,
        r#"#!/bin/sh
if [ "$1" = "--version" ]; then
  printf 'Lean test version\n'
  exit 0
fi
if [ "$1" = "--src-deps" ]; then
  exit 0
fi
lean_source=
for lean_argument do
  lean_source=$lean_argument
done
case "$lean_source" in
  */Target.lean)
    printf 'target stdout\n'
    printf 'target stderr\n' >&2
    ;;
  */UserProof.lean)
    printf 'proof stdout\n'
    printf 'proof stderr\n' >&2
    exit 1
    ;;
esac
: > "$4" # Stand in for the compiled module at the path following -o.
exit 0
"#,
    )
    .unwrap();
    std::fs::set_permissions(&lean, std::fs::Permissions::from_mode(0o755)).unwrap();

    let report = check(
        directory.path(),
        &lean,
        &["g8r-lean-check"],
        "by rfl",
        false,
    );
    assert_eq!(report["lean_version"], "Lean test version");
    assert_eq!(report["stdout"], "target stdout\nproof stdout\n");
    assert_eq!(report["stderr"], "target stderr\nproof stderr\n");
}

#[test]
fn a_success_message_without_an_audit_result_fails() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    prepare_identity(root);
    let lean = root.join("lean");
    std::fs::write(
        &lean,
        r#"#!/bin/sh
case "$1" in
  --version) echo 'Lean test version' ;;
  --src-deps) exit 0 ;;
  --run) echo 'xlsynth: verified UserProof.equivalent' ;;
  *) : > "$4" ;;
esac
"#,
    )
    .unwrap();
    std::fs::set_permissions(&lean, std::fs::Permissions::from_mode(0o755)).unwrap();
    let report = check(root, &lean, &["g8r-lean-check"], "by rfl", false);
    assert!(
        report["error"]
            .as_str()
            .unwrap()
            .contains("native-checks-replayed.json"),
        "{report}"
    );
}

#[cfg(feature = "lean-tests")]
#[test]
fn gate_reports_require_an_audited_proof() {
    let lean = std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN");
    let dir = tempfile::tempdir().unwrap();
    prepare_identity(dir.path());
    let run = |body, ok| check(dir.path(), Path::new(&lean), &["g8r-lean-check"], body, ok);
    let rejected = run("by sorry", false);
    assert!(
        rejected["stderr"].as_str().unwrap().contains("sorryAx"),
        "{rejected}"
    );
    let accepted = run("by intro inputs; rfl", true);
    assert!(accepted["native_checks_replayed"].as_u64().unwrap() > 0);
}

#[cfg(feature = "lean-tests")]
#[test]
fn ir_reports_distinguish_replay_from_strict_checking() {
    let lean = std::env::var_os("XLSYNTH_LEAN").expect("set XLSYNTH_LEAN");
    let dir = tempfile::tempdir().unwrap();
    let ir = "package p\ntop fn c() -> bits[8] { ret z: bits[8] = literal(value=3, id=1) }";
    let pkg = xlsynth_pir::ir_parser::Parser::new(ir)
        .parse_and_validate_package()
        .unwrap();
    xlsynth_lean::prepare_ir_function_equivalence_target(&pkg, None, &pkg, None)
        .unwrap()
        .write_to(&dir.path().join("target"))
        .unwrap();
    let mut args = vec!["ir-fn-lean-check", "--proof-theorem", "proof"];
    let native = "import Target\ntheorem proof : Target.Equivalent := by native_decide";
    let replayed = check(dir.path(), Path::new(&lean), &args, native, true);
    assert_eq!(replayed["native_checks_replayed"], 1);
    args.push("--reject-native-checks");
    let rejected = check(dir.path(), Path::new(&lean), &args, native, false);
    assert!(
        rejected["stderr"]
            .as_str()
            .unwrap()
            .contains("native Boolean check rejected"),
        "{rejected}"
    );
    // The user's theorem may spell out the goal. Only the generated wrapper
    // must refer directly to Target.Equivalent.
    let kernel = "import Target\ntheorem proof : Generated.Lhs.eval = Generated.Rhs.eval := by rfl";
    let strict = check(dir.path(), Path::new(&lean), &args, kernel, true);
    assert_eq!(strict["native_checks_replayed"], 0);
}
