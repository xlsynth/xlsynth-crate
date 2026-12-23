// SPDX-License-Identifier: Apache-2.0

//! Exercise BX source, linked IR, RTL, and mapped netlists at the driver
//! boundary.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use anyhow::{Context, Result};
use prost::Message;
use tempfile::TempDir;
use xlsynth_g8r::netlist::proto::pb;
use xlsynth_pir::IrValue;
use xlsynth_pir::block_eval::BlockEvaluator;
#[cfg(feature = "iverilog-tests")]
use xlsynth_pir::ir::Block;
use xlsynth_pir::ir::{MemberType, NodePayload, Package};
use xlsynth_pir::ir_eval::eval_fn_in_package_value;
use xlsynth_pir::ir_parser::Parser;
use xlsynth_pir::ir_utils::direct_function_references;
use xlsynth_pir::validity::{self, SignalKind, ValidityMap};
use xlsynth_test_helpers::compare_golden_text;
#[cfg(feature = "iverilog-tests")]
use xlsynth_test_helpers::rtl_sim::{Icarus, Interface, LogicValue};
use xlsynth_vastly::{
    FixtureRunner, Signedness, Value4, compile_combo_module, compile_pipeline_module, eval_combo,
    plan_combo_eval,
};

fn driver(directory: &Path, arguments: &[&str]) -> std::io::Result<Output> {
    Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
        .current_dir(directory)
        .env_remove("RUST_LOG")
        .env("NO_COLOR", "1")
        .args(arguments)
        .output()
}

/// Returns successful stdout and includes the command's diagnostics on failure.
fn stdout(directory: &Path, arguments: &[&str]) -> Result<String> {
    let output = driver(directory, arguments)?;
    anyhow::ensure!(
        output.status.success(),
        "{arguments:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}

#[test]
fn bx2ir_rejects_aliased_sidecars_before_writing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let source = "pub block design(clk, x: bool) -> bool { x }";
    fs::write(root.join("design.bx"), source)?;
    let run = |rules: &str| -> Result<()> {
        let result = driver(
            root,
            &[
                "bx2ir",
                "design.bx",
                "--source-map-out",
                "map.json",
                "--validity-out",
                rules,
            ],
        )?;
        assert!(!result.status.success(), "{result:?}");
        let error = String::from_utf8(result.stderr)?;
        assert!(
            error.contains("require different paths") || error.contains("would overwrite input"),
            "{error}"
        );
        Ok(())
    };
    run("./map.json")?;
    run("./design.bx")?;
    assert!(!root.join("map.json").exists());
    assert_eq!(fs::read_to_string(root.join("design.bx"))?, source);
    fs::write(root.join("map.json"), "unchanged")?;
    fs::hard_link(root.join("map.json"), root.join("rules.json"))?;
    run("rules.json")?;
    assert_eq!(fs::read_to_string(root.join("map.json"))?, "unchanged");
    Ok(())
}

#[test]
fn bx2ir_protects_imports_before_writing_either_sidecar() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let stage = "use leaf; pub block stage(clk, x: bool) -> bool { let y = leaf::identity(x); y }";
    let leaf = "pub block identity<T>(clk, x: T) -> T { x }";
    fs::write(root.join("stage.bx"), stage)?;
    fs::write(root.join("leaf.bx"), leaf)?;
    fs::write(
        root.join("design.bx"),
        r#"use stage::stage;
pub block design(clk, v: bool, x: bool) -> bool {
    let y = stage(x);
    v && y
}
prove_validity!(design, { x when v });
"#,
    )?;
    fs::hard_link(root.join("leaf.bx"), root.join("alias.json"))?;
    #[cfg(unix)]
    std::os::unix::fs::symlink("stage.bx", root.join("link.json"))?;
    let reject = |map: &str, rules: &str| -> Result<()> {
        let result = driver(
            root,
            &[
                "bx2ir",
                "./design.bx",
                "--source-map-out",
                map,
                "--validity-out",
                rules,
            ],
        )?;
        assert!(
            !result.status.success() && result.stdout.is_empty(),
            "{result:?}"
        );
        assert!(
            std::str::from_utf8(&result.stderr)?.contains("would overwrite input"),
            "{result:?}"
        );
        assert_eq!(fs::read_to_string(root.join("stage.bx"))?, stage);
        assert_eq!(fs::read_to_string(root.join("leaf.bx"))?, leaf);
        assert!(!root.join("other.json").exists());
        Ok(())
    };
    reject("other.json", "stage.bx")?;
    reject("leaf.bx", "other.json")?;
    reject("other.json", "alias.json")?;
    #[cfg(unix)]
    reject("link.json", "other.json")?;

    // A normal output next to the imports must still work without source
    // tracking.
    let ir = stdout(root, &["bx2ir", "./design.bx", "--validity-out=other.json"])?;
    assert_eq!(ir, stdout(root, &["bx2ir", "./design.bx"])?);
    let rules: ValidityMap = serde_json::from_slice(&fs::read(root.join("other.json"))?)?;
    assert_eq!(rules["design"][0].data.name, "x");
    Ok(())
}

#[test]
fn bx2ir_protects_transitive_dslx_sources_without_source_tracking() -> Result<()> {
    let directory = multiplier_design("")?;
    let path = "source files/math/multiplier.x";
    let original = fs::read(directory.path().join(path))?;
    let args = [EFFECT_ARGS, &["--validity-out", path]].concat();
    let result = driver(directory.path(), &args)?;
    assert!(
        !result.status.success() && result.stdout.is_empty(),
        "{result:?}"
    );
    assert!(
        std::str::from_utf8(&result.stderr)?.contains("would overwrite input"),
        "{result:?}"
    );
    assert_eq!(fs::read(directory.path().join(path))?, original);
    Ok(())
}

#[test]
fn bx2ir_rejects_sidecars_aliasing_redirected_ir() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    let ir = root.join("design.ir");
    fs::write(
        root.join("design.bx"),
        "pub block design(clk, x: bool) -> bool { x }",
    )?;
    fs::write(&ir, "unchanged")?;
    for option in ["--validity-out", "--source-map-out"] {
        let result = Command::new(env!("CARGO_BIN_EXE_xlsynth-driver"))
            .current_dir(root)
            .args(["bx2ir", "design.bx", option, "./design.ir"])
            .stdout(fs::OpenOptions::new().write(true).open(&ir)?)
            .output()?;
        assert!(!result.status.success(), "{result:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains("must not refer to stdout"),
            "{result:?}"
        );
        assert_eq!(fs::read_to_string(&ir)?, "unchanged");
    }
    Ok(())
}

/// Check that the declaration leaves the hardware intact and that one
/// sidecar resolves against both the PIR and XLS-compatible output.
fn emit_with_validity(block: &str, rules: &str) -> Result<(Package, Package)> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let path = root.join("design.bx");
    fs::write(&path, block)?;
    let plain = stdout(root, &["bx2ir", "design.bx"])?;
    fs::write(&path, format!("{block}{rules}"))?;
    let ir = stdout(
        root,
        &["bx2ir", "design.bx", "--validity-out", "guards.json"],
    )?;
    assert_eq!(ir, plain);
    let json = fs::read(root.join("guards.json"))?;
    let xls = stdout(
        root,
        &[
            "bx2ir",
            "design.bx",
            "--ir-format=xls-compatible",
            "--validity-out",
            "xls.json",
        ],
    )?;
    assert_eq!(json, fs::read(root.join("xls.json"))?);
    let parse = |text: &str| -> Result<Package> {
        let mut package = Parser::new(text).parse_and_verify_package()?;
        let map: ValidityMap = serde_json::from_slice(&json)?;
        validity::attach(&mut package, map).map_err(anyhow::Error::msg)?;
        Ok(package)
    };
    Ok((parse(&ir)?, parse(&xls)?))
}

#[test]
fn bx2ir_validity_resolves_against_the_emitted_ir() -> Result<()> {
    let block = r#"
struct Response { valid: bool, data: u8 }
block capture(clk, req: (bool, u8)) -> Response {
    reg valid: bool = false;
    reg data: u8;
    valid := req.0;
    data := req.1;
    Response { valid, data }
}
pub block design(clk, req: (bool, u8)) -> Response {
    #[instance_name("capture_inst")]
    let captured = capture(req);
    captured
}
"#;
    let rules = r#"
prove_validity!(capture, {
    req.1 when req.0,
    out.data when out.valid,
    state data when valid,
});
"#;
    let (package, xls) = emit_with_validity(block, rules)?;
    // Only PIR keeps the instance source name.
    for (ir, name) in [(&package, Some("capture_inst")), (&xls, None)] {
        let top = ir.get_top_block().context("missing design")?;
        assert_eq!(top.instantiations[0].source_name.as_deref(), name);
    }
    let block = package.get_block("capture").context("missing capture")?;
    let resolved = validity::resolve(block, &block.validity).map_err(anyhow::Error::msg)?;
    let [input, output, state] = resolved.as_slice() else {
        anyhow::bail!("expected the two port rules and the declared state lemma");
    };
    assert_eq!(input.data.node, block.get_input_port("req").unwrap());
    assert_eq!(input.data.path.indices, [1]);
    assert_eq!(input.guard.path.indices, [0]);
    assert_eq!(state.data.path.kind, SignalKind::Register);
    assert_eq!(state.data.path.name, "data__1");
    assert_eq!(state.guard.path.name, "valid__1");
    assert_eq!(output.data.path.kind, SignalKind::Output);
    assert_eq!(output.data.path.name, "data");
    assert!(output.data.path.indices.is_empty());
    assert_eq!(output.data.node, state.data.node);
    assert_eq!(output.guard.node, state.guard.node);
    Ok(())
}

#[test]
fn export_bx_stdlib_supplies_transitive_imports_without_overwriting_local_edits() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let export = ["export-bx-stdlib", "--output-dir", "vendor/bx"];
    stdout(root, &export)?;
    fs::write(
        root.join("suite.bx"),
        r#"use delay_block::br_delay;

#[test]
block one_cycle() {
    reg word: u8;
    let delayed = br_delay<1>(word);
    word := 42;
    tick!();
    word := 0;
    assert_eq(delayed.out, 42);
}
"#,
    )?;
    assert_eq!(
        stdout(root, &["bx-test", "suite.bx", "--dslx-path", "vendor/bx"])?,
        "test one_cycle ... ok\n1 passed; 0 failed\n"
    );

    let dependency = root.join("vendor/bx/delay.x");
    fs::write(&dependency, "// local edits")?;
    let output = driver(root, &export)?;
    assert!(!output.status.success());
    assert_eq!(fs::read_to_string(dependency)?, "// local edits");
    Ok(())
}

#[test]
fn bx_test_runs_root_tests_with_imports_and_linked_functions() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let library = root.join("lib");
    fs::create_dir(&library)?;
    fs::write(
        library.join("math.bx"),
        r#"pub fn twice(x: u8) -> u8 { x + x }
#[test]
fn library_only() { assert!(false); }
"#,
    )?;
    fs::write(
        root.join("externs.ir"),
        r#"package arithmetic
fn triple(x: bits[8]) -> bits[8] {
    doubled: bits[8] = add(x, x)
    ret result: bits[8] = add(doubled, x)
}"#,
    )?;
    fs::write(
        root.join("suite.bx"),
        r#"use math;
extern fn triple(x: u8) -> u8;

#[test]
fn arithmetic() {
    assert_eq(math::twice(u8:129), u8:2);
    assert_eq(triple(u8:7), u8:21);
}

struct Drive { increment: u8, enable: bool }
struct Expect { total: u8 }
const CASES: (Drive, Expect)[3] = [
    (Drive { increment: u8:2, enable: true }, Expect { total: u8:2 }),
    (Drive { increment: u8:8, enable: false }, Expect { total: u8:2 }),
    (Drive { increment: u8:3, enable: true }, Expect { total: u8:5 }),
];

block counter(clk, drive: Drive) -> Expect {
    reg total_q: u8 = u8:0;
    if drive.enable {
        total_q := total_q + drive.increment;
    }
    Expect { total: total_q }
}

#[test]
block counter_steps() {
    reg drive: Drive = zero!<Drive>();
    let output = counter(drive);
    tick!(rst: true);
    assert_eq(output, Expect { total: u8:0 });
    for (to_drive, to_expect) in CASES {
        drive := to_drive;
        tick!();
        assert_eq(output, to_expect);
    }
}
"#,
    )?;
    let mut args = vec![
        "bx-test",
        "suite.bx",
        "--dslx-path=lib",
        "--link-ir=externs.ir",
    ];
    let expected = "test arithmetic ... ok\ntest counter_steps ... ok\n2 passed; 0 failed\n";
    assert_eq!(stdout(root, &args)?, expected);
    args.push("--reset-active-low");
    assert_eq!(stdout(root, &args)?, expected);
    Ok(())
}

#[test]
fn bx_quickcheck_compares_each_sample_and_reports_four_valued_outcomes() -> Result<()> {
    let directory = tempfile::tempdir()?;
    fs::write(
        directory.path().join("counter.bx"),
        r#"
enum Op : u3 { Hold = 1, Load = 5 }
struct Drive { op: Op, data: uN[71] }
block capture(clk, d: Drive) -> uN[71] {
    reg q: uN[71] = uN[71]:7;
    if d.op == Op::Load { q := d.data; }
    q
}
#[quickcheck]
block checked(trace: Drive[4]) -> bool {
    reg d: Drive = Drive { op: Op::Hold, data: uN[71]:0 };
    reg expected: uN[71] = uN[71]:7;
    let q = capture(d);
    tick!(rst: true);
    assert_eq(q, expected);
    for row in trace {
        assert!(row.op == Op::Hold || row.op == Op::Load);
        d := row;
        if row.op == Op::Load { expected := row.data; }
        tick!();
        assert_eq(q, expected);
    }
    q == expected
}
#[quickcheck]
block observes_power_up() -> bool {
    reg d: Drive = Drive { op: Op::Hold, data: uN[71]:0 };
    let q = capture(d);
    if q == uN[71]:0 { assert!(true); }
    true
}
"#,
    )?;
    let base = [
        "bx-test",
        "counter.bx",
        "--quickcheck-trials=12",
        "--seed=38",
    ];
    let concrete = "quickcheck checked: 12 concrete trials (seed 38)\ntest checked ... ok\nquickcheck observes_power_up: 12 concrete trials (seed 38)\ntest observes_power_up ... ok\n2 passed; 0 failed\n";
    let from_x = "quickcheck checked: 12 concrete trials (seed 38)\n  Vastly from X: 12 true, 0 false, 0 indeterminate\ntest checked ... ok\nquickcheck observes_power_up: 12 concrete trials (seed 38)\n  Vastly from X: 0 true, 0 false, 12 indeterminate\ntest observes_power_up ... ok\n2 passed; 0 failed\n";
    for primary in ["cranelift", "pir", "vastly"] {
        let mut args = base.to_vec();
        args.extend(["--block-backend", primary]);
        let expected = if primary == "vastly" {
            from_x
        } else {
            concrete
        };
        assert_eq!(stdout(directory.path(), &args)?, expected);
        for peer in ["cranelift", "pir", "vastly"] {
            let mut args = args.clone();
            args.extend(["--cross-check-backend", peer]);
            if peer == primary {
                let rejected = driver(directory.path(), &args)?;
                assert!(!rejected.status.success());
                assert!(
                    String::from_utf8(rejected.stderr)?
                        .contains("must differ from --block-backend")
                );
            } else {
                assert_eq!(stdout(directory.path(), &args)?, expected);
            }
        }
    }
    let mut legacy = base.to_vec();
    legacy.extend(["--reset-active-low", "--cross-check-vastly"]);
    assert_eq!(stdout(directory.path(), &legacy)?, from_x);
    legacy.extend(["--cross-check-backend", "pir"]);
    assert!(!driver(directory.path(), &legacy)?.status.success());
    Ok(())
}

#[test]
fn bx_test_prints_one_replayable_seed_for_all_randomized_properties() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("random.bx"),
        r#"#[quickcheck] fn pure(x: u8) -> bool { x == x }
#[quickcheck] block clocked(x: u8) -> bool { tick!(); x == x }
#[invariant] block stable(clk, x: u8) -> bool { x == x }
#[quickcheck] fn fails(x: u32) -> bool { x == x + 1 }
"#,
    )?;
    let mut args = vec!["bx-test", "random.bx", "--invariant-cycles=1"];
    let first = driver(root, &args)?;
    assert_eq!(first.status.code(), Some(1));
    let stdout = String::from_utf8(first.stdout)?;
    let seed: u64 = stdout
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("quickcheck pure: 1000 concrete trials (seed "))
        .and_then(|line| line.strip_suffix(')'))
        .context("missing seed")?
        .parse()?;
    assert_eq!(
        stdout,
        format!(
            r#"quickcheck pure: 1000 concrete trials (seed {seed})
test pure ... ok
quickcheck clocked: 1000 concrete trials (seed {seed})
test clocked ... ok
invariant stable: 1000 concrete trials of 1 cycles (seed {seed})
test stable ... ok
quickcheck fails: 1 concrete trials (seed {seed})
test fails ... FAILED
3 passed; 1 failed
"#
        )
    );
    let replay_flag = format!("--seed={seed}");
    args.push(&replay_flag);
    let replay = driver(root, &args)?;
    assert_eq!(replay.status, first.status);
    assert_eq!(replay.stdout, stdout.as_bytes());
    assert_eq!(replay.stderr, first.stderr);
    Ok(())
}

#[test]
fn bx_quickcheck_case_selectors_override_the_default_trial_budget() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("cases.bx"),
        r#"enum Mode : u8 { Read = 3, Write = 51 }
#[quickcheck(test_count=3)] fn counted(x: bool) -> bool { x || !x }
#[quickcheck(test_count=4)] block clocked() -> bool { tick!(); true }
#[quickcheck(exhaustive)] fn all(modes: Mode[2], x: u2) -> bool {
    for mode in modes { assert!(mode == Mode::Read || mode == Mode::Write); }
    x == x
}
#[quickcheck(exhaustive)] fn last(x: u2) -> bool { x != 3 }
"#,
    )?;
    let output = driver(
        root,
        &["bx-test", "cases.bx", "--quickcheck-trials=2", "--seed=0"],
    )?;
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        String::from_utf8(output.stdout)?,
        r#"quickcheck counted: 3 concrete trials (seed 0)
test counted ... ok
quickcheck clocked: 4 concrete trials (seed 0)
test clocked ... ok
quickcheck all: 16 exhaustive cases
test all ... ok
quickcheck last: 4 exhaustive cases
test last ... FAILED
3 passed; 1 failed
"#
    );
    assert_eq!(
        String::from_utf8(output.stderr)?,
        r#"cases.bx:8:52: test 'last': assertion failed: quickcheck property returned false
  exhaustive case 4
  inputs: [x=bits[2]:3]
xlsynth-driver: bx-test: BX tests failed
"#
    );
    Ok(())
}

#[test]
fn bx_quickcheck_replays_a_concrete_counterexample() -> Result<()> {
    let directory = tempfile::tempdir()?;
    fs::write(
        directory.path().join("replay.bx"),
        r#"block delay(clk, d: u16) -> u16 {
    reg q: u16;
    q := d;
    q
}
#[quickcheck] block fails(d: u16) -> bool {
    let q = delay(d);
    assert_eq(d, d);
    tick!();
    q != d
}
#[test] fn after() { assert!(true); }
"#,
    )?;
    let args = [
        "bx-test",
        "replay.bx",
        "--quickcheck-trials",
        "5",
        "--seed",
        "3",
    ];
    let first = driver(directory.path(), &args)?;
    assert_eq!(first.status.code(), Some(1));
    assert_eq!(first.stdout, b"quickcheck fails: 1 concrete trials (seed 3)\ntest fails ... FAILED\ntest after ... ok\n1 passed; 1 failed\n");
    let replay = driver(directory.path(), &args)?;
    assert_eq!(first.stderr, replay.stderr);
    compare_golden_text(
        &String::from_utf8(first.stderr)?,
        "tests/bx_quickcheck_counterexample.golden.txt",
    );
    let mut cross_check_args = args.to_vec();
    cross_check_args.push("--cross-check-vastly");
    let from_x = driver(directory.path(), &cross_check_args)?;
    assert_eq!(from_x.status.code(), Some(1));
    assert_eq!(from_x.stdout, b"quickcheck fails: 1 concrete trials (seed 3)\n  Vastly from X: 0 true, 1 false, 0 indeterminate\ntest fails ... FAILED\ntest after ... ok\n1 passed; 1 failed\n");
    Ok(())
}

#[test]
fn bx_test_reports_the_failed_edge_and_continues_with_the_next_test() -> Result<()> {
    let directory = tempfile::tempdir()?;
    fs::write(
        directory.path().join("failing.bx"),
        r#"block capture(clk, d: u8) -> u8 {
    reg q: u8 = u8:0;
    q := d;
    q
}

#[test]
block wrong_output() {
    reg drive: u8 = u8:0;
    let output = capture(drive);
    tick!(rst: true);
    drive := u8:42;
    tick!();
    assert_eq(output, u8:41);
}

#[test]
fn still_runs() { assert!(true); }
"#,
    )?;
    let output = driver(directory.path(), &["bx-test", "failing.bx"])?;
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        String::from_utf8(output.stdout)?,
        "test wrong_output ... FAILED\ntest still_runs ... ok\n1 passed; 1 failed\n"
    );
    compare_golden_text(
        &String::from_utf8(output.stderr)?,
        "tests/bx_test_failed_edge.golden.txt",
    );
    Ok(())
}

#[test]
fn bx_test_applies_the_bx_warning_policy() -> Result<()> {
    let directory = tempfile::tempdir()?;
    fs::write(
        directory.path().join("warning.bx"),
        r#"block identity(clk, x: u8) -> u8 { x }
#[test]
fn sanity() { assert_eq(u8:1, u8:1); }
"#,
    )?;
    let mut args = vec!["bx-test", "warning.bx"];
    let strict = driver(directory.path(), &args)?;
    assert_eq!(strict.status.code(), Some(1));
    assert!(strict.stdout.is_empty());

    args.push("--warnings-as-errors=false");
    let demoted = driver(directory.path(), &args)?;
    assert!(
        demoted.status.success(),
        "{}",
        String::from_utf8_lossy(&demoted.stderr)
    );
    assert_eq!(
        String::from_utf8(demoted.stdout)?,
        "test sanity ... ok\n1 passed; 0 failed\n"
    );
    compare_golden_text(
        &String::from_utf8(demoted.stderr)?,
        "tests/bx_test_combinational_warning.golden.txt",
    );
    Ok(())
}

const EFFECT_ARGS: &[&str] = &["bx2ir", "pipeline.bx", "--dslx-path=source files"];

/// Build a named BX callback whose transitive DSLX multiplier has the given
/// checks.
fn multiplier_design(checks: &str) -> Result<TempDir> {
    let directory = tempfile::tempdir()?;
    let sources = directory.path().join("source files/math");
    fs::create_dir_all(&sources)?;
    fs::write(
        sources.join("multiplier.x"),
        format!(
            r#"pub fn unused(x: u8) -> u8 {{
    assert!(x != u8:0, "not_on_path");
    x
}}

pub fn mul<N: u32>(x: uN[N]) -> uN[N] {{
{checks}
    x * x
}}
"#,
        ),
    )?;
    fs::write(
        sources.join("stage.x"),
        r#"import math.multiplier;
pub fn apply(x: u8) -> u8 { multiplier::mul(x) }
"#,
    )?;
    fs::write(
        directory.path().join("pipeline.bx"),
        r#"use math::stage;
block advance<In, Out, F: fn(In) -> Out>(clk, x: In) -> Out { F(x) }
pub block pipeline(clk, x: u8) -> u8 {
    let y = advance<stage::apply>(x);
    y
}
"#,
    )?;
    Ok(directory)
}

/// Return an import rejection after verifying the CLI produced no partial IR.
fn multiplier_error(directory: &TempDir) -> Result<String> {
    let output = driver(directory.path(), EFFECT_ARGS)?;
    anyhow::ensure!(
        output.status.code() == Some(1),
        "expected an import error, got {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    anyhow::ensure!(output.stdout.is_empty(), "rejected import emitted IR");
    Ok(String::from_utf8(output.stderr)?)
}

#[test]
fn bx_library_next_to_the_input_is_visible_from_another_working_directory() -> Result<()> {
    let directory = TempDir::new()?;
    let source_dir = directory.path().join("design");
    fs::create_dir(&source_dir)?;
    fs::write(
        source_dir.join("stages.bx"),
        "pub block identity<T>(clk, x: T) -> T { x }",
    )?;
    fs::write(
        source_dir.join("circuit.bx"),
        r#"
use stages;
block circuit(clk, x: u8) -> u8 { let y = stages::identity(x); y }
"#,
    )?;
    let ir = stdout(directory.path(), &["bx2ir", "design/circuit.bx"])?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    assert_eq!(
        package.get_top_block().map(|b| b.name.as_str()),
        Some("circuit")
    );
    Ok(())
}

#[test]
fn bx2ir_emits_combinational_rtl_with_only_the_declared_ports() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("adder.bx"),
        r#"struct Sum { low: u8, carry: bool }
fn wide_add(a: u8, b: u8) -> u9 { (a as u9) + (b as u9) }
#[allow(combinational_block)]
pub block adder(a: u8, b: u8) -> Sum {
    let wide = wide_add(a, b);
    Sum { low: wide as u8, carry: wide[8+:u1] }
}"#,
    )?;
    let ir = stdout(root, &["bx2ir", "adder.bx"])?;
    assert_eq!(
        ir,
        stdout(root, &["bx2ir", "adder.bx", "--ir-format=xls-compatible"])?
    );
    xlsynth::IrPackage::parse_ir(&ir, None)?;
    let pir = stdout(root, &["bx2ir", "adder.bx", "--ir-format=pir"])?;
    Parser::new(&pir).parse_and_verify_package()?;
    assert_eq!(pir, ir);
    fs::write(root.join("adder.ir"), ir)?;
    let sv = stdout(root, &["block2sv", "adder.ir"])?;
    let module = compile_combo_module(&sv).unwrap();
    assert_eq!(
        module
            .input_ports
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["a", "b"]
    );
    assert_eq!(
        module
            .output_ports
            .iter()
            .map(|p| p.name.as_str())
            .collect::<Vec<_>>(),
        ["low", "carry"]
    );
    let plan = plan_combo_eval(&module).unwrap();
    for (a, b) in [(0, 0), (2, 7), (255, 1), (255, 255), (1, 0)] {
        let inputs = [
            ("a".to_owned(), Value4::from_u64(8, Signedness::Unsigned, a)),
            ("b".to_owned(), Value4::from_u64(8, Signedness::Unsigned, b)),
        ]
        .into();
        let outputs = eval_combo(&module, &plan, &inputs).unwrap();
        assert_eq!(outputs["low"].to_u64_if_known(), Some((a + b) & 255));
        assert_eq!(outputs["carry"].to_u64_if_known(), Some((a + b) >> 8));
    }
    Ok(())
}

#[test]
fn block2sv_and_vastly_honor_the_rtl_expansion_limit() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("loop.ir"),
        r#"package loops
fn invert(i: bits[2] id=1, acc: bits[8] id=2) -> bits[8] {
  ret inverted: bits[8] = not(acc, id=3)
}
block through_loop(clk: clock, x: bits[8], out: bits[8]) {
  reg q(bits[8])
  x: bits[8] = input_port(name=x, id=4)
  result: bits[8] = counted_for(x, trip_count=2, stride=1, body=invert, id=5)
  update: () = register_write(result, register=q, id=6)
  value: bits[8] = register_read(register=q, id=7)
  out: () = output_port(value, name=out, id=8)
}"#,
    )?;
    fs::write(
        root.join("suite.bx"),
        r#"extern block through_loop(clk, x: u8) -> u8;
#[test] block sample() {
    let output = through_loop(u8:42);
    tick!();
    assert_eq(output, u8:42);
}"#,
    )?;
    // Each of the two iterations adds an index, an invoke, and an inversion.
    let small = "--max-rtl-expansion-nodes=5";
    let sufficient = "--max-rtl-expansion-nodes=6";
    let diagnostic =
        "expanding calls in block 'through_loop' exceeds the budget of 5 additional IR nodes";

    let rejected = driver(root, &["block2sv", "loop.ir", small])?;
    assert_eq!(rejected.status.code(), Some(1));
    assert!(rejected.stdout.is_empty());
    assert_eq!(
        String::from_utf8(rejected.stderr)?,
        format!("error: {diagnostic}\n")
    );
    assert_eq!(
        stdout(root, &["block2sv", "loop.ir", sufficient])?,
        stdout(root, &["block2sv", "loop.ir"])?
    );

    let passed = "test sample ... ok\n1 passed; 0 failed\n";
    let bx_args = ["bx-test", "suite.bx", "--link-ir=loop.ir"];
    let mut native = bx_args.to_vec();
    native.push(small);
    assert_eq!(stdout(root, &native)?, passed);
    native.push("--block-backend=cranelift");
    assert_eq!(stdout(root, &native)?, passed);

    native.push("--cross-check-backend=pir");
    assert_eq!(stdout(root, &native)?, passed);
    native.pop();
    native.push("--cross-check-backend=vastly");
    let rejected = driver(root, &native)?;
    assert_eq!(rejected.status.code(), Some(1));
    assert!(String::from_utf8(rejected.stderr)?.contains("exceeds the budget of 5"));

    let mut rtl = bx_args.to_vec();
    rtl.extend(["--block-backend=vastly", small]);
    let rejected = driver(root, &rtl)?;
    assert_eq!(rejected.status.code(), Some(1));
    assert_eq!(
        rejected.stdout,
        b"test sample ... FAILED\n0 passed; 1 failed\n"
    );
    assert_eq!(
        String::from_utf8(rejected.stderr)?,
        format!(
            "suite.bx:2:15: test 'sample' at tick 0: {diagnostic}\nxlsynth-driver: bx-test: BX tests failed\n"
        )
    );
    rtl.pop();
    rtl.push(sufficient);
    assert_eq!(stdout(root, &rtl)?, passed);
    Ok(())
}

#[test]
fn bx2ir_emits_rtl_for_chained_forward_registers_with_step_outputs() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(root.join("chain.bx"), include_str!("bx2ir_flow_chain.bx"))?;
    let ir = stdout(root, &["bx2ir", "chain.bx"])?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    let pipeline = package.get_top_block().context("missing pipeline block")?;
    assert_eq!(
        pipeline
            .instantiations
            .iter()
            .map(|i| (i.name.as_str(), i.block.as_str()))
            .collect::<Vec<_>>(),
        [("first", "br_flow_reg_fwd"), ("second", "br_flow_reg_fwd")]
    );
    BlockEvaluator::prepare(&package, &pipeline.name)?;
    fs::write(root.join("chain.ir"), ir)?;
    let rtl = stdout(root, &["block2sv", "chain.ir"])?;
    xlsynth_test_helpers::assert_valid_sv(&rtl);
    #[cfg(feature = "iverilog-tests")]
    check_forward_register_handshakes(&rtl, pipeline)?;
    Ok(())
}

#[test]
fn bx_test_simulates_chained_forward_registers_with_step_outputs() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(root.join("chain.bx"), include_str!("bx2ir_flow_chain.bx"))?;
    assert_eq!(
        stdout(
            root,
            &[
                "bx-test",
                "chain.bx",
                "--quickcheck-trials",
                "3",
                "--invariant-cycles",
                "5",
                "--seed",
                "38",
                "--cross-check-vastly",
            ]
        )?,
        concat!(
            "test stalled_pipeline ... ok\n",
            "quickcheck delivers_pair: 3 concrete trials (seed 38)\n",
            "  Vastly from X: 3 true, 0 false, 0 indeterminate\n",
            "test delivers_pair ... ok\n",
            "invariant ready_when_draining: 3 concrete trials of 5 cycles (seed 38)\n",
            "  Vastly from X: 3 true, 0 false, 0 indeterminate\n",
            "test ready_when_draining ... ok\n",
            "3 passed; 0 failed\n",
        )
    );
    // A mixed suite can use PIR as the comparison engine. Invariants keep
    // PIR as primary and run the same pair in reverse.
    let args = [
        "bx-test",
        "chain.bx",
        "--quickcheck-trials=3",
        "--invariant-cycles=5",
        "--seed=38",
    ];
    let expected = stdout(root, &args)?;
    for peer in ["pir", "vastly"] {
        let mut compared = args.to_vec();
        compared.extend(["--cross-check-backend", peer]);
        assert_eq!(stdout(root, &compared)?, expected);
    }
    Ok(())
}

#[test]
fn bx_quickcheck_ignores_bounds_assumptions_across_sibling_calls() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let source = concat!(
        include_str!("bx2ir_flow_chain.bx"),
        r#"
extern block checked(clk, i: u8) -> bool;
extern block discard(clk, actual: bool) -> bool;

#[quickcheck] block alongside_pipeline() -> bool {
    let output = pipeline(true, u8:11, true);
    let value = checked(u8:2);
    value && output.push_ready
}
#[quickcheck] block sibling_actual() -> bool {
    let output = pipeline(true, u8:11, true);
    let value = checked(u8:2);
    let ignored = discard(value);
    ignored && output.push_ready
}
"#
    );
    fs::write(root.join("contracts.bx"), source)?;
    fs::write(
        root.join("linked.ir"),
        r#"package linked
fn lookup(i: bits[8] id=1) -> bits[1] {
  xs: bits[1][2] = literal(value=[0, 1], id=2)
  ret pass: bits[1] = array_index(xs, indices=[i], assumed_in_bounds=true, id=3)
}
fn nested(i: bits[8] id=5) -> bits[1] {
  ret observed: bits[1] = invoke(i, to_apply=lookup, id=6)
}
fn ignore(actual: bits[1] id=7) -> bits[1] {
  ret pass: bits[1] = literal(value=1, id=8)
}
block checked(clk: clock, i: bits[8], out: bits[1]) {
  i: bits[8] = input_port(name=i, id=9)
  value: bits[1] = invoke(i, to_apply=nested, id=10)
  out: () = output_port(value, name=out, id=11)
}
block discard(clk: clock, actual: bits[1], out: bits[1]) {
  actual: bits[1] = input_port(name=actual, id=12)
  pass: bits[1] = invoke(actual, to_apply=ignore, id=13)
  out: () = output_port(pass, name=out, id=14)
}
"#,
    )?;
    let report = stdout(
        root,
        &[
            "bx-test",
            "contracts.bx",
            "--link-ir=linked.ir",
            "--quickcheck-trials=1",
            "--invariant-cycles=2",
            "--seed=38",
            "--cross-check-vastly",
        ],
    )?;
    assert_eq!(
        report.lines().last(),
        Some("5 passed; 0 failed"),
        "{report}"
    );
    Ok(())
}

/// Exercises the emitted hierarchy across reset, a full stall and simultaneous
/// push/pop.
#[cfg(feature = "iverilog-tests")]
fn check_forward_register_handshakes(rtl: &str, pipeline: &Block) -> Result<()> {
    let mut sim = Icarus::new(rtl, Interface::from_block(pipeline, None)?)?;
    // Observe each handshake before its clock edge. The payload has no reset
    // value.
    for (rst, valid, data, ready, expected_ready, expected_head) in [
        (1, 0, 0, 0, None, None),
        (0, 1, 11, 0, Some(1), None),
        (0, 1, 22, 0, Some(1), None),
        (0, 1, 33, 0, Some(0), Some(11)),
        (0, 1, 33, 1, Some(1), Some(11)),
        (0, 0, 0, 1, Some(1), Some(22)),
        (0, 0, 0, 1, Some(1), Some(33)),
        (0, 0, 0, 1, Some(1), None),
    ] {
        let inputs = [
            ("rst", 1, rst),
            ("push_valid", 1, valid),
            ("push_data", 8, data),
            ("pop_ready", 1, ready),
        ]
        .map(|(name, width, value)| (name.into(), LogicValue::from_u64(width, value)))
        .into();
        if let Some(expected_ready) = expected_ready {
            let outputs = sim.evaluate(&inputs)?.outputs;
            assert_eq!(
                outputs["push_ready"].to_u64_if_known(),
                Some(expected_ready)
            );
            assert_eq!(
                outputs["pop_valid"].to_u64_if_known(),
                Some(u64::from(expected_head.is_some()))
            );
            if let Some(head) = expected_head {
                assert_eq!(outputs["pop_data"].to_u64_if_known(), Some(head));
            }
        }
        sim.cycle(&inputs)?;
    }
    Ok(())
}

#[test]
fn block2fn_distinguishes_tuple_fields_when_collapsing_a_register() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let source = r#"fn pair(a: u8, b: u8) -> (u8, u8) { (a, b) }
block delay(clk, x: u8) -> u8 {
    reg q: u8;
    q := pair(x, q).0;
    q
}"#;
    let emit = |bx: &str| -> Result<()> {
        fs::write(root.join("delay.bx"), bx)?;
        let ir = stdout(root, &["bx2ir", "delay.bx"])?;
        let package = Parser::new(&ir).parse_and_verify_package()?;
        let block = package.get_top_block().context("missing delay block")?;
        assert_eq!(direct_function_references(block), BTreeSet::from(["pair"]));
        fs::write(root.join("delay.ir"), ir)?;
        Ok(())
    };
    let args = ["block2fn", "--block_ir", "delay.ir"];

    // Only the first field drives the register, so collapsing it yields x.
    emit(source)?;
    let ir = stdout(root, &args)?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    let function = package.get_top_fn().context("missing delay function")?;
    assert!(direct_function_references(function).is_empty());
    for x in 0..=255 {
        let input = IrValue::make_ubits(8, x)?;
        let result = eval_fn_in_package_value(&package, function, std::slice::from_ref(&input));
        assert_eq!(result, input);
    }

    // Selecting the second field really does feed q back into itself.
    emit(&source.replace("pair(x, q).0", "pair(x, q).1"))?;
    let output = driver(root, &args)?;
    assert!(!output.status.success(), "{output:?}");
    let error = String::from_utf8(output.stderr)?;
    assert!(error.contains("cycle detected"), "{error}");
    Ok(())
}

#[test]
fn bx2ir_preserves_independent_bit_ranges_after_exposing_tuple_feedback() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("chain.bx"),
        r#"fn pair(a: u1, b: u4) -> (u1, u4) { (a, b) }
#[allow(combinational_block)]
block relay(clk, d: u4) -> u4 { d }

pub block chain(clk, seed: u1) -> u4 {
    let d: u4;
    let q = relay(d);
    d = q[0+:u3] ++ pair(seed, q).0;
    q
}

#[test] block check_chain() {
    let result = chain(u1:1);
    tick!();
    assert_eq(result, u4:15);
}"#,
    )?;

    // The helper hides the source of bit 0. Each higher bit then takes
    // the preceding bit through the same instance.
    let ir = stdout(root, &["bx2ir", "chain.bx"])?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    let block = package.get_top_block().context("missing chain block")?;
    assert_eq!(block.instantiations.len(), 1);
    assert!(direct_function_references(block).is_empty());
    fs::write(root.join("chain.ir"), ir)?;
    stdout(root, &["block2sv", "chain.ir"])?;
    for backend in ["cranelift", "pir", "vastly"] {
        stdout(root, &["bx-test", "chain.bx", "--block-backend", backend])?;
    }

    // Exporting to upstream XLS needs an explicit conversion to a flat
    // schedule.
    let rejected = driver(root, &["bx2ir", "chain.bx", "--ir-format=xls-compatible"])?;
    assert!(!rejected.status.success());
    assert!(rejected.stdout.is_empty());
    let error = String::from_utf8(rejected.stderr)?;
    assert!(error.contains("block-legalize"), "{error}");

    let flat = stdout(
        root,
        &["block-legalize", "chain.ir", "--ir-format=xls-compatible"],
    )?;
    xlsynth::IrPackage::parse_ir(&flat, None)?;
    fs::write(root.join("flat.ir"), flat)?;
    let ir = stdout(root, &["block2fn", "--block_ir", "flat.ir"])?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    let function = package.get_top_fn().context("missing chain function")?;
    for (seed, expected) in [(0, 0), (1, 15)] {
        let input = IrValue::make_ubits(1, seed)?;
        let result = eval_fn_in_package_value(&package, function, &[input]);
        assert_eq!(result, IrValue::make_ubits(4, expected)?);
    }
    Ok(())
}

#[test]
fn ir_block_eval_schedules_feedback_through_a_selected_helper_result() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("feedback.bx"),
        r#"struct StepResult { next: u8, output: (u8,) }
extern fn step(alt: bool, d: u8, q: u8) -> StepResult;

block choose(clk, alt: bool, d: u8) -> u8 {
    reg q: u8 = u8:0;
    let result = step(alt, d, q);
    q := result.next;
    result.output.0
}

pub block feedback(clk, alt: bool) -> u8 {
    let d: u8;
    let y = choose(alt, d);
    d = y;
    y
}"#,
    )?;
    fs::write(
        root.join("helpers.ir"),
        r#"package helpers
fn step(alt: bits[1], d: bits[8], q: bits[8]) -> (bits[8], (bits[8])) {
    flipped: bits[8] = not(q)
    output0: (bits[8]) = tuple(q)
    output1: (bits[8]) = tuple(flipped)
    keep: (bits[8], (bits[8])) = tuple(d, output0)
    flip: (bits[8], (bits[8])) = tuple(d, output1)
    ret selected: (bits[8], (bits[8])) = sel(alt, cases=[keep, flip])
}"#,
    )?;
    let ir = stdout(root, &["bx2ir", "feedback.bx", "--link-ir=helpers.ir"])?;
    // Upstream XLS must see that the output depends on q and alt even
    // though step also returns d for the next register value.
    xlsynth::IrPackage::parse_ir(&ir, None)?;
    fs::write(root.join("feedback.ir"), ir)?;
    fs::write(
        root.join("inputs.irvals"),
        "{rst: bits[1]:0, alt: bits[1]:1}\n{rst: bits[1]:0, alt: bits[1]:0}\n{rst: bits[1]:0, alt: bits[1]:1}\n",
    )?;
    let outputs = stdout(
        root,
        &[
            "ir-block-eval",
            "feedback.ir",
            "--input-irvals=inputs.irvals",
            "--initial-state-all-zeros",
        ],
    )?;
    assert_eq!(outputs, "bits[8]:255\nbits[8]:255\nbits[8]:0\n");
    Ok(())
}

#[test]
fn clockless_library_blocks_compose_under_both_kinds_of_parent() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("parts.bx"),
        r#"#[allow(combinational_block)]
block bias() -> u8 { u8:3 }
pub block offset(x: u8) -> u8 {
    let extra = bias();
    x + extra
}"#,
    )?;
    fs::write(
        root.join("design.bx"),
        r#"use parts;
#[allow(combinational_block)]
block passthrough<T>(x: T) -> T { x }
pub block offset_reg(clk, x: u8) -> u8 {
    let value = passthrough(x);
    let adjusted = parts::offset(value);
    reg q: u8 = u8:0;
    q := adjusted;
    q
}
#[test]
block reacts_to_drive() {
    reg x: u8 = u8:2;
    let live = parts::offset(x);
    let saved = offset_reg(x);
    tick!(rst: true);
    assert_eq(live, u8:5);
    assert_eq(saved, u8:0);
    x := u8:255;
    assert_eq(live, u8:2);
    assert_eq(saved, u8:0);
    tick!();
    assert_eq(saved, u8:2);
}"#,
    )?;
    let ir = stdout(root, &["bx2ir", "design.bx"])?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    let stage = package.get_top_block().unwrap();
    assert_eq!(stage.clock_port_name(), Some("clk"));
    for instance in &stage.instantiations {
        let child = package.get_block(&instance.block).unwrap();
        assert_eq!(child.clock_port_name(), None);
        assert!(child.reset.is_none());
    }
    fs::write(root.join("design.ir"), ir)?;
    stdout(root, &["block2sv", "design.ir"])?;
    assert_eq!(
        stdout(root, &["bx-test", "design.bx"])?,
        "test reacts_to_drive ... ok\n1 passed; 0 failed\n"
    );
    Ok(())
}

#[test]
fn bx2ir_reports_each_combinational_block_once_across_source_files() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let library = "pub block invert(clk, x: u8) -> u8 { !x }";
    let source = r#"use ops;
block passthrough(clk, x: u8) -> u8 { x }
pub block circuit(clk, x: u8) -> u8 {
    let first = ops::invert(x);
    let second = ops::invert(first);
    second
}
"#;
    fs::write(root.join("ops.bx"), library)?;
    fs::write(root.join("circuit.bx"), source)?;
    let demoted = driver(root, &["bx2ir", "circuit.bx", "--warnings-as-errors=false"])?;
    let warnings = String::from_utf8(demoted.stderr)?;
    assert!(demoted.status.success(), "{warnings}");
    compare_golden_text(&warnings, "tests/bx2ir_combinational_warnings.golden.txt");

    let strict = driver(root, &["bx2ir", "circuit.bx"])?;
    assert_eq!(strict.status.code(), Some(1));
    assert!(strict.stdout.is_empty());
    assert_eq!(
        String::from_utf8(strict.stderr)?,
        format!("{warnings}xlsynth-driver: bx2ir: BX warnings treated as errors\n")
    );

    fs::write(
        root.join("ops.bx"),
        format!("#[allow(combinational_block)]\n{library}"),
    )?;
    fs::write(
        root.join("circuit.bx"),
        source.replace(
            "block passthrough",
            "#[allow(combinational_block)]\nblock passthrough",
        ),
    )?;
    let suppressed = driver(root, &["bx2ir", "circuit.bx", "--warnings-as-errors"])?;
    assert!(
        suppressed.status.success(),
        "{}",
        String::from_utf8_lossy(&suppressed.stderr)
    );
    assert!(suppressed.stderr.is_empty());
    assert_eq!(suppressed.stdout, demoted.stdout);
    Ok(())
}

#[test]
fn bx2gv_applies_the_bx_warning_policy_before_writing_the_netlist() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(root.join("cells.lib"), MAPPING_CELLS)?;
    stdout(root, &["lib2proto", "cells.lib", "--output=cells.proto"])?;
    fs::write(
        root.join("design.bx"),
        r#"
block invert(clk, d: bool) -> bool { !d }
pub block capture(clk, d: bool) -> bool {
    reg q: bool;
    let inv = invert(d);
    q := inv;
    q
}
"#,
    )?;
    let mut args = vec![
        "bx2gv",
        "design.bx",
        "--liberty-proto=cells.proto",
        "-o",
        "mapped.pb",
    ];
    let strict = driver(root, &args)?;
    assert_eq!(strict.status.code(), Some(1));
    assert!(strict.stdout.is_empty());
    assert!(!root.join("mapped.pb").try_exists()?);
    args.push("--warnings-as-errors=false");
    let demoted = driver(root, &args)?;
    let warnings = String::from_utf8(demoted.stderr)?;
    assert!(demoted.status.success(), "{warnings}");
    assert_eq!(
        String::from_utf8(strict.stderr)?,
        format!("{warnings}xlsynth-driver: bx2gv: BX warnings treated as errors\n")
    );
    assert!(demoted.stdout.is_empty());
    let netlist = pb::Netlist::decode(fs::read(root.join("mapped.pb"))?.as_slice())?;
    assert_eq!(netlist.modules.len(), 1);
    Ok(())
}

#[test]
fn transitive_runtime_width_assertions_point_at_the_multiplier() -> Result<()> {
    let directory = multiplier_design(
        r#"    assert!(N >= u32:2, "min_width");
    assert!(N <= u32:32, "max_width");"#,
    )?;
    compare_golden_text(
        &multiplier_error(&directory)?,
        "tests/bx2ir_import_width_assertions.golden.txt",
    );
    Ok(())
}

#[test]
fn transitive_assertion_in_a_for_loop_points_at_the_callee() -> Result<()> {
    let directory = multiplier_design(r#"    assert!(N >= u32:2, "min_width");"#)?;
    for body in [
        "for (_, acc) in u32:0..u32:1 { multiplier::mul(acc) }(x)",
        r#"let y = for (_, acc) in u32:0..u32:1 {
        let next = multiplier::mul(acc);
        next
    }(x);
    y"#,
    ] {
        fs::write(
            directory.path().join("source files/math/stage.x"),
            format!(
                r#"import math.multiplier;
pub fn apply(x: u8) -> u8 {{
    {body}
}}
"#,
            ),
        )?;
        compare_golden_text(
            &multiplier_error(&directory)?,
            "tests/bx2ir_import_loop_assertion.golden.txt",
        );
    }
    Ok(())
}

#[test]
fn uncertain_loop_effect_order_keeps_the_verified_call_path() -> Result<()> {
    let directory = multiplier_design("")?;
    for body in [
        "for (_, acc) in u32:0..u32:1 { checked(acc) }(seed(x))",
        "for (_, acc) in u32:0..u32:0 { checked(acc) }(x)",
        "for (_, acc) in u32:0..u32:1 { if false { seed(acc) } else { checked(acc) } }(x)",
        r#"for (_, acc) in u32:0..u32:1 {
        let y: uN[seed(u8:8) as u32] = checked(acc);
        y
    }(x)"#,
        r#"let y: uN[seed(u8:8) as u32] = for (_, acc) in u32:0..u32:1 { checked(acc) }(x);
    y"#,
        r#"for (_, acc) in u32:0..u32:1 {
        assert_fmt!(acc != u8:0, "seed {}", seed(u8:1));
        checked(acc)
    }(x)"#,
    ] {
        fs::write(
            directory.path().join("source files/math/multiplier.x"),
            format!(
                r#"fn seed(x: u8) -> u8 {{
    assert!(x != u8:0, "seed");
    x
}}
fn checked(x: u8) -> u8 {{
    assert!(x != u8:0, "body");
    x
}}
pub fn mul(x: u8) -> u8 {{
    {body}
}}
"#
            ),
        )?;
        compare_golden_text(
            &multiplier_error(&directory)?,
            "tests/bx2ir_import_implicit_token_path.golden.txt",
        );
    }
    Ok(())
}

#[test]
fn first_effect_follows_dslx_call_order() -> Result<()> {
    let directory = multiplier_design(r#"    assert!(N >= u32:2, "min_width");"#)?;
    let call = "    let y = multiplier::mul(x);";
    let assertion = r#"    assert!(x != u8:0, "stage_check");"#;
    for (first, second, expected_location) in [
        (call, assertion, "source files/math/multiplier.x:7:5"),
        (assertion, call, "source files/math/stage.x:7:5"),
        (
            r#"    assert!(multiplier::mul(x) != u8:0, "stage_check");"#,
            "    let y = x;",
            "source files/math/multiplier.x:7:5",
        ),
        (
            "    let y = checked(x);",
            "    let _ = for (_, checked) in u32:0..u32:1 { checked }(y);",
            "source files/math/stage.x:3:5",
        ),
    ] {
        fs::write(
            directory.path().join("source files/math/stage.x"),
            format!(
                r#"import math.multiplier;
fn checked(x: u8) -> u8 {{
    assert!(x != u8:0, "helper");
    x
}}
pub fn apply(x: u8) -> u8 {{
{first}
{second}
    y
}}
"#
            ),
        )?;
        let error = multiplier_error(&directory)?;
        let first_location = error
            .lines()
            .find_map(|line| line.trim().strip_prefix("--> "));
        assert_eq!(first_location, Some(expected_location), "{error}");
    }
    Ok(())
}

#[test]
fn compile_time_width_checks_use_native_dslx_validation() -> Result<()> {
    let pure = multiplier_design(
        r#"    const_assert!(N >= u32:2);
    const_assert!(N <= u32:32);"#,
    )?;
    let ir = stdout(pure.path(), EFFECT_ARGS)?;
    assert_eq!(
        Parser::new(&ir).parse_and_verify_package()?.top,
        Some(("pipeline".into(), MemberType::Block)),
    );

    let invalid = multiplier_design("    const_assert!(N >= u32:16);")?;
    let error = multiplier_error(&invalid)?;
    assert!(
        error.contains("source files/math/multiplier.x:7:5-7:32"),
        "{error}"
    );
    assert!(error.contains("const_assert! failure"), "{error}");
    assert!(error.contains("N: u32:8"), "{error}");
    Ok(())
}

#[test]
fn imported_coverage_reports_its_call_path() -> Result<()> {
    let directory = multiplier_design(r#"    cover!("nonzero", x != uN[N]:0);"#)?;
    compare_golden_text(
        &multiplier_error(&directory)?,
        "tests/bx2ir_import_cover.golden.txt",
    );
    Ok(())
}

#[test]
fn effect_in_an_anonymous_map_reports_the_verified_dslx_path() -> Result<()> {
    let map = r#"    let _ = map([x], |a: uN[N]| { assert!(a == uN[N]:0, "lambda"); a });"#;
    for later in ["", r#"    assert!(N >= u32:2, "later_width_check");"#] {
        let directory = multiplier_design(&format!("{map}\n{later}"))?;
        compare_golden_text(
            &multiplier_error(&directory)?,
            "tests/bx2ir_import_implicit_token_path.golden.txt",
        );
    }
    Ok(())
}

#[test]
fn compile_time_invocations_can_contribute_to_an_implicit_token() -> Result<()> {
    let directory = multiplier_design("")?;
    for (extra_param, statement) in [
        ("", r#"const K = assert!(true, "constant");"#),
        ("", "const_assert!(helper(u8:1) != u8:0);"),
        ("", "let _ = id<{helper(u8:1) as u32}>(x as u8);"),
        (", M: u32 = {helper(u8:1) as u32}", ""),
    ] {
        fs::write(
            directory.path().join("source files/math/multiplier.x"),
            format!(
                r#"fn helper(x: u8) -> u8 {{ assert!(x != u8:0, "helper_data"); x }}
fn id<K: u32>(x: u8) -> u8 {{ x }}
pub fn mul<N: u32{extra_param}>(x: uN[N]) -> u8 {{
    {statement}
    assert!(N > u32:0, "later_width");
    helper(x as u8)
}}"#,
            ),
        )?;
        compare_golden_text(
            &multiplier_error(&directory)?,
            "tests/bx2ir_import_implicit_token_path.golden.txt",
        );
    }
    Ok(())
}

#[test]
fn repeated_builtin_or_callee_cannot_blame_a_later_width_assertion() -> Result<()> {
    let check_diagnostic = |directory: &TempDir, later_line: usize| -> Result<()> {
        let error = multiplier_error(directory)?;
        let first_location = error
            .lines()
            .find_map(|line| line.trim().strip_prefix("--> "));
        let later_check = format!("source files/math/multiplier.x:{later_line}:5");
        assert_ne!(first_location, Some(later_check.as_str()), "{error}");
        assert!(!error.contains("const_assert!("), "{error}");
        assert!(
            error.contains("math.stage::apply -> math.multiplier::mul"),
            "{error}"
        );
        Ok(())
    };
    let earlier_loop = r#"    let _ = for (_, acc): (u32, uN[N]) in u32:0..u32:1 {
        assert!(acc != uN[N]:0, "loop_data");
        acc
    }(x);"#;
    let width_check = r#"    assert!(N >= u32:2, "later_width");"#;
    let loop_case = multiplier_design(&format!("{earlier_loop}\n{width_check}"))?;
    check_diagnostic(&loop_case, 11)?;
    let call_case = multiplier_design("")?;
    for (formals, first_call, last_call) in [
        ("<K: u32>", "helper<{N + u32:1}>(x as u8)", "helper<N>(y)"),
        ("", "((helper))(x as u8)", "helper(y)"),
        ("", "map([x as u8], (helper))[u32:0]", "helper(y)"),
    ] {
        fs::write(
            call_case.path().join("source files/math/multiplier.x"),
            format!(
                r#"fn helper{formals}(x: u8) -> u8 {{
    assert!(x != u8:0, "helper_data");
    x
}}
pub fn mul<N: u32>(x: uN[N]) -> u8 {{
    let y = {first_call};
    assert!(N >= u32:2, "later_width");
    {last_call}
}}"#
            ),
        )?;
        check_diagnostic(&call_case, 7)?;
    }
    Ok(())
}

#[test]
fn a_runtime_guard_on_a_transitive_call_suppresses_the_compile_time_hint() -> Result<()> {
    let directory = multiplier_design(r#"    assert!(N >= u32:16, "min_width");"#)?;
    fs::write(
        directory.path().join("source files/math/stage.x"),
        r#"import math.multiplier;
pub fn apply(x: u8) -> u8 { if x != u8:0 { multiplier::mul(x) } else { x } }"#,
    )?;
    let error = multiplier_error(&directory)?;
    assert!(
        error.contains("source files/math/multiplier.x:7:5"),
        "{error}"
    );
    assert!(!error.contains("const_assert!("), "{error}");
    Ok(())
}

#[test]
fn implicit_token_diagnostic_handles_nested_tuple_patterns() -> Result<()> {
    let directory = tempfile::tempdir()?;
    fs::write(
        directory.path().join("effects.x"),
        r#"pub fn inner(x: ((u8,), u8)) -> u8 {
    let ((a,), b) = x;
    assert!(a == b, "x");
    a + b
}
"#,
    )?;
    fs::write(
        directory.path().join("pipeline.bx"),
        "use effects; pub block pipeline(clk, x: ((u8,), u8)) -> u8 { effects::inner(x) }",
    )?;
    let output = driver(directory.path(), &["bx2ir", "pipeline.bx", "--dslx-path=."])?;
    let error = String::from_utf8(output.stderr)?;
    assert_eq!(output.status.code(), Some(1), "{error}");
    assert!(error.contains("requires an implicit token"), "{error}");
    Ok(())
}

#[test]
fn data_dependent_assertions_and_failures_report_the_original_operation() -> Result<()> {
    for (checks, operation) in [
        (
            r#"    assert!(x != uN[N]:0, "nonzero_data");"#,
            r#"assert!(x != uN[N]:0, "nonzero_data")"#,
        ),
        (
            r#"    if x == uN[N]:0 { fail!("zero_data", x) } else { x };"#,
            r#"fail!("zero_data", x)"#,
        ),
        (
            r#"    if x != uN[N]:0 { assert!(N >= u32:2, "guarded"); x } else { x };"#,
            r#"assert!(N >= u32:2, "guarded")"#,
        ),
    ] {
        let directory = multiplier_design(checks)?;
        let error = multiplier_error(&directory)?;
        assert!(
            error.contains("source files/math/multiplier.x:7:"),
            "{error}"
        );
        assert!(error.contains(operation), "{error}");
        // Each assertion predicate or its execution depends on runtime input x.
        assert!(!error.contains("const_assert!("), "{error}");
    }
    Ok(())
}

#[test]
fn imported_dslx_counted_loop_runs_at_the_bx_register_boundary() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::create_dir(root.join("empty"))?;
    fs::create_dir(root.join("library"))?;
    fs::write(
        root.join("library/arithmetic.x"),
        r#"pub fn fold(x: u8) -> u8 {
    for (i, acc): (u32, u8) in u32:0..u32:3 { acc * 2 + (i as u8) }(x)
}"#,
    )?;
    fs::write(
        root.join("design.bx"),
        r#"use arithmetic::fold;
fn reduce(x: u8) -> u8 { fold(x) }
block registered_sum(clk, x: u8) -> u8 {
    reg q: u8;
    q := reduce(x);
    q
}
#[test] block reduction() {
    reg x: u8;
    let result = registered_sum(x);
    x := u8:7;
    tick!();
    assert_eq(result, u8:60);
}"#,
    )?;
    let ir = stdout(
        root,
        &["bx2ir", "design.bx", "--dslx-path", "empty;library"],
    )?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    assert_eq!(package.name, "design");
    assert_eq!(
        package.top,
        Some(("registered_sum".into(), MemberType::Block))
    );
    let block = package.get_top_block().context("missing registered_sum")?;
    let helper = package.get_fn("reduce").context("missing BX helper")?;
    let fold = package
        .get_fn("__arithmetic__fold")
        .context("missing DSLX helper")?;
    assert_eq!(
        direct_function_references(block),
        BTreeSet::from([helper.name.as_str()])
    );
    assert_eq!(
        direct_function_references(helper),
        BTreeSet::from([fold.name.as_str()])
    );
    assert!(
        fold.nodes
            .iter()
            .any(|node| matches!(node.payload, NodePayload::CountedFor { trip_count: 3, .. }))
    );

    fs::write(root.join("design.ir"), ir)?;
    // Direct gate lowering also needs the retained callees and loop body.
    stdout(root, &["ir2g8r", "design.ir"])?;
    let rtl = stdout(root, &["block2sv", "design.ir"])?;
    let module = compile_pipeline_module(&rtl).unwrap();
    let mut runner = FixtureRunner::new(&module).unwrap();
    let x = runner.port_bindings().input_with_width("x", 8).unwrap();
    let mut previous = None;
    for (input, expected) in [(7, 60), (255, 252)] {
        let edge = runner
            .step_cycle_with_drive(&mut [], |drive| drive.set_u64(&x, input))
            .unwrap();
        assert_eq!(edge.pre_outputs["out"].to_u64_if_known(), previous);
        assert_eq!(edge.outputs["out"].to_u64_if_known(), Some(expected));
        previous = Some(expected);
    }
    assert_eq!(
        stdout(
            root,
            &["bx-test", "design.bx", "--dslx-path", "empty;library"]
        )?,
        "test reduction ... ok\n1 passed; 0 failed\n"
    );
    Ok(())
}

#[test]
fn inferred_dslx_struct_can_share_its_name_with_functions_and_constants() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(root.join("wire.x"), "pub struct Leaf { z: u8 }")?;
    fs::write(
        root.join("factory.x"),
        "import wire; pub fn make(x: u8) -> (wire::Leaf,) { (wire::Leaf { z: x },) }",
    )?;
    fs::write(
        root.join("design.bx"),
        r#"use decoy; use factory;
#[allow(combinational_block)]
block b(clk, x: u8) -> u8 { factory::make(x).0.z }"#,
    )?;
    // The generated type probe for decoy::Leaf fails. The subsequent probe
    // for wire::Leaf must still see an intact DSLX inference graph.
    for decoy in ["pub fn Leaf(x: u8) -> u8 { x }", "pub const Leaf = u32:2;"] {
        fs::write(root.join("decoy.x"), decoy)?;
        let ir = stdout(root, &["bx2ir", "design.bx"])?;
        let package = Parser::new(&ir).parse_and_verify_package()?;
        assert!(package.get_fn("__factory__make").is_some());
    }
    Ok(())
}

#[test]
fn dslx_path_replaces_the_configured_import_directories() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::create_dir(root.join("configured"))?;
    fs::create_dir(root.join("empty"))?;
    fs::write(
        root.join("tools.toml"),
        r#"[toolchain.dslx]
dslx_path = ["configured"]
"#,
    )?;
    fs::write(
        root.join("configured/custom_math.x"),
        "pub fn twice(x: u8) -> u8 { x + x }",
    )?;
    fs::write(
        root.join("math_pipe.bx"),
        r#"use custom_math;
#[allow(combinational_block)]
block math_pipe(clk, x: u8) -> u8 { custom_math::twice(x) }"#,
    )?;

    let mut args = vec!["--toolchain=tools.toml", "bx2ir", "math_pipe.bx"];
    let ir = stdout(root, &args)?;
    Parser::new(&ir).parse_and_verify_package()?;

    args.push("--dslx-path=empty");
    let output = driver(root, &args)?;
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("custom_math"), "{stderr}");
    Ok(())
}

#[test]
fn extern_function_links_into_the_dslx_package() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("arithmetic.x"),
        "pub fn twice(x: u8) -> u8 { x + x }",
    )?;
    fs::write(
        root.join("arithmetic.ir"),
        stdout(root, &["dslx2ir", "--dslx_input_file=arithmetic.x"])?,
    )?;
    fs::write(
        root.join("doubler.bx"),
        r#"extern fn arithmetic::twice(x: u8) -> u8;
#[allow(combinational_block)]
block doubler(clk, x: u8) -> u8 { arithmetic::twice(x) }"#,
    )?;
    let actual = stdout(root, &["bx2ir", "doubler.bx", "--link-ir=arithmetic.ir"])?;
    assert_eq!(actual, include_str!("bx2ir_linked.golden.ir"));

    // Handwritten XLS source can leave the parameter and add IDs implicit.
    fs::write(
        root.join("arithmetic.ir"),
        r#"package arithmetic
file_number 0 "arithmetic.x"
fn __arithmetic__twice(x: bits[8]) -> bits[8] {
  ret sum: bits[8] = add(x, x, pos=[(0,0,28)])
}"#,
    )?;
    let from_source = stdout(root, &["bx2ir", "doubler.bx", "--link-ir=arithmetic.ir"])?;
    let package = xlsynth::IrPackage::parse_ir(&from_source, None)?;
    let twice = package.get_function("__arithmetic__twice")?;
    assert_eq!(
        twice.interpret(&[xlsynth::XlsIrValue::make_ubits(8, 21)?])?,
        xlsynth::XlsIrValue::make_ubits(8, 42)?
    );
    Ok(())
}

#[test]
fn top_override_and_reset_flags_apply_to_a_standalone_module() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("blocks.bx"),
        r#"#[allow(combinational_block)]
pub block passthrough(clk, x: u8) -> u8 { x }
block delay(clk, x: u8) -> u8 {
    reg q: u8 = 0;
    q := x;
    q
}"#,
    )?;
    let default_ir = stdout(root, &["bx2ir", "blocks.bx"])?;
    let package = Parser::new(&default_ir).parse_and_verify_package()?;
    assert_eq!(package.top, Some(("passthrough".into(), MemberType::Block)));
    let default_reset = package
        .get_block("delay")
        .context("missing delay")?
        .reset
        .as_ref()
        .context("missing reset")?;
    assert!(!default_reset.active_low);
    assert!(!default_reset.asynchronous);

    let ir = stdout(
        root,
        &[
            "bx2ir",
            "blocks.bx",
            "--top=delay",
            "--reset-active-low",
            "--reset-asynchronous=true",
        ],
    )?;
    let package = Parser::new(&ir).parse_and_verify_package()?;
    assert_eq!(package.top, Some(("delay".into(), MemberType::Block)));
    let top = package.get_top_block().context("missing top")?;
    let reset = top.reset.as_ref().context("missing reset")?;
    assert!(reset.active_low);
    assert!(reset.asynchronous);
    Ok(())
}

// Verifies: BX emits five files and this counter's equations match saved IR.
// Catches: Reusing a directory or creating one for an unknown block.
#[test]
fn bx_to_lean_emits_the_selected_block_and_preserves_existing_output() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("design.bx"),
        r#"#[allow(combinational_block)]
pub block passthrough(clk, x: u8) -> u8 { x }
struct Outputs { seen: u8, valid: bool }
block counter(clk, x: u8) -> Outputs {
    reg count: u8 = 0;
    count := x;
    Outputs { seen: count, valid: true }
}"#,
    )?;
    let options = ["design.bx", "--top=counter", "--reset-active-low"];
    let args = [&["bx-to-lean"][..], &options, &["--output-dir=lean"]].concat();
    assert!(stdout(root, &args)?.is_empty());
    let mut files = fs::read_dir(root.join("lean"))?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.sort();
    assert_eq!(
        files,
        [
            "Generated.lean",
            "ReadableCorrespondence.lean",
            "ReadableGenerated.lean",
            "ReadableRepresentation.lean",
            "ReadableTypes.lean",
        ]
    );
    fs::write(
        root.join("saved.ir"),
        stdout(root, &[&["bx2ir"][..], &options].concat())?,
    )?;
    assert_eq!(
        fs::read_to_string(root.join("lean/Generated.lean"))?.replace("import ReadableTypes\n", ""),
        stdout(root, &["ir-block-to-lean", "saved.ir"])?
    );
    fs::write(root.join("lean/Generated.lean"), "keep")?;
    assert!(!driver(root, &args)?.status.success());
    assert_eq!(
        fs::read_to_string(root.join("lean/Generated.lean"))?,
        "keep"
    );
    let missing = driver(
        root,
        &[
            "bx-to-lean",
            "design.bx",
            "--top=unknown",
            "--output-dir=missing",
        ],
    )?;
    assert!(!missing.status.success());
    assert!(String::from_utf8(missing.stderr)?.contains("unknown"));
    assert!(!root.join("missing").try_exists()?);
    Ok(())
}

/// Both commands must reuse the register even when importing it changes its
/// IR symbol and assertion location. The update and predicate must still match.
#[test]
fn lean_projects_share_a_checked_child_with_saved_ir() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let reg = r#"pub block Reg(clk, d: bool) -> bool {
    reg q: bool = false;
    assert!(d, "valid");
    q := d;
    q
}"#;
    let parent = r#"use ip::parts;
pub block Parent(clk, x: bool) -> bool {
    let stage = parts::Reg(x);
    stage
}"#;
    fs::create_dir(root.join("ip"))?;
    fs::write(root.join("ip/parts.bx"), reg)?;
    fs::write(root.join("design.bx"), parent)?;
    stdout(
        root,
        &[
            "bx-to-lean",
            "ip/parts.bx",
            "--project-dir=lean",
            "--bx-module=ip.parts",
        ],
    )?;
    let project = root.join("lean");
    let reg_path = project.join("XlsRaw/Reg.lean");
    let raw_reg = fs::read_to_string(&reg_path)?;
    let typed_reg = fs::read(project.join("XlsTyped/Reg.lean"))?;
    assert!(!project.join("XlsRaw/Parent.lean").exists());

    let saved = stdout(root, &["bx2ir", "design.bx"])?;
    let package = Parser::new(&saved).parse_and_validate_package()?;
    let linked = &package.get_top_block().unwrap().instantiations[0].block;
    fs::write(root.join("saved.ir"), &saved)?;
    fs::write(root.join("leaf.lean"), "keep")?;
    let single = driver(
        root,
        &["ir-block-to-lean", "saved.ir", "--output=leaf.lean"],
    )?;
    assert!(!single.status.success());
    assert!(String::from_utf8(single.stderr)?.contains("--project-dir"));
    assert_eq!(fs::read_to_string(root.join("leaf.lean"))?, "keep");

    let save_ir = [
        "ir-block-to-lean",
        "saved.ir",
        "--project-dir=lean",
        "--block-name",
    ];
    let collision = driver(
        root,
        &[&save_ir[..], &[&format!("{linked}=Parent")]].concat(),
    )?;
    assert!(!collision.status.success());
    assert!(!project.join("XlsRaw/Parent.lean").exists());
    stdout(root, &[&save_ir[..], &[&format!("{linked}=Reg")]].concat())?;
    assert!(project.join("XlsRaw/Parent.lean").is_file());
    let save_bx = ["bx-to-lean", "design.bx", "--project-dir=lean"];
    stdout(root, &save_bx)?;
    assert!(project.join("XlsTyped/Parent.lean").is_file());
    assert!(saved.contains("assertion failed at"));
    assert!(
        raw_reg
            .lines()
            .any(|line| line.trim_start().starts_with("-- index=")
                && line.ends_with("; label=valid"))
    );

    // Parent's own equations still match. Its imported dependency does not.
    fs::write(
        root.join("design.bx"),
        format!("{parent}\nblock Second(clk, x: bool) -> bool {{ let p = Parent(x); p }}"),
    )?;
    for changed_reg in [
        reg.replace("q := d;", "q := !d;"),
        reg.replace("assert!(d,", "assert!(q,"),
    ] {
        fs::write(root.join("ip/parts.bx"), changed_reg)?;
        let changed = driver(root, &[&save_bx[..], &["--top=Second"]].concat())?;
        assert!(!changed.status.success());
        let diagnostic = String::from_utf8(changed.stderr)?;
        assert!(diagnostic.contains("Reg.lean"), "{diagnostic}");
        assert_eq!(fs::read_to_string(&reg_path)?, raw_reg);
        assert_eq!(fs::read(project.join("XlsTyped/Reg.lean"))?, typed_reg);
        assert!(!project.join("XlsRaw/Second.lean").exists());
        assert!(!project.join("XlsTyped/Second.lean").exists());
    }
    Ok(())
}

#[test]
fn ambiguous_and_missing_top_fail_without_emitting_ir() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("choices.bx"),
        r#"block a(clk, x: u8) -> u8 { x }
block b(clk, x: u8) -> u8 { x + x }"#,
    )?;
    for (arguments, diagnostic) in [
        (vec!["bx2ir", "choices.bx"], "--top"),
        (vec!["bx2ir", "choices.bx", "--top=absent"], "absent"),
    ] {
        let output = driver(root, &arguments)?;
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr)?;
        assert!(stderr.contains(diagnostic), "{stderr}");
    }
    Ok(())
}

// Verifies: Lean keeps struct fields from DSLX linked through its import path.
// Catches: Lost DSLX field names or acceptance of conflicting link inputs.
#[test]
fn bx_to_lean_links_externs_from_a_checked_dslx_module() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::create_dir(root.join("modules"))?;
    fs::write(
        root.join("modules/packet.x"),
        "pub struct Packet { octet: u8, tag: u8 }",
    )?;
    fs::write(
        root.join("math.x"),
        "import packet; pub fn second(request: packet::Packet) -> u8 { request.tag }",
    )?;
    fs::write(
        root.join("design.bx"),
        r#"extern fn math::second(request: (u8, u8)) -> u8;
block delay(clk, x: u8, y: u8) -> u8 {
    reg q: u8;
    q := math::second((x, y));
    q
}"#,
    )?;
    let args = [
        "bx-to-lean",
        "design.bx",
        "--link-dslx=math.x",
        "--dslx-path=modules",
        "--output-dir=model",
    ];
    assert!(stdout(root, &args)?.is_empty());
    let types = fs::read_to_string(root.join("model/ReadableTypes.lean"))?;
    for field in ["octet", "tag"] {
        assert!(types.contains(field), "missing DSLX field {field}: {types}");
    }
    let both = driver(root, &[&args[..], &["--link-ir=saved.ir"]].concat())?;
    assert_eq!(both.status.code(), Some(2));
    let error = String::from_utf8(both.stderr)?;
    assert!(
        error.contains("--link-ir") && error.contains("--link-dslx"),
        "{error}"
    );
    Ok(())
}

#[test]
fn mapped_protobuf_matches_the_staged_pipeline_with_synchronous_reset_and_enable() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::create_dir(root.join("modules"))?;
    fs::write(
        root.join("modules/math.x"),
        "pub fn invert(x: u2) -> u2 { !x }",
    )?;
    fs::write(
        root.join("pipeline.bx"),
        r#"use math;
block pipeline(clk, x: u2, en: bool) -> u2 {
    reg q: u2 = 0;
    if en { q := math::invert(x); }
    q
}"#,
    )?;
    fs::write(root.join("cells.lib"), MAPPING_CELLS)?;
    stdout(root, &["lib2proto", "cells.lib", "--output=cells.proto"])?;
    let bx_options = ["pipeline.bx", "--dslx-path=modules", "--reset-active-low"];
    let map_options = ["--liberty-proto=cells.proto", "--module-name=mapped"];

    fs::write(
        root.join("pipeline.ir"),
        stdout(root, &[&["bx2ir"][..], &bx_options].concat())?,
    )?;
    fs::write(
        root.join("pipeline.opt.ir"),
        stdout(root, &["ir2opt", "pipeline.ir", "--top=pipeline"])?,
    )?;
    fs::write(
        root.join("pipeline.g8r"),
        stdout(
            root,
            &[
                "ir2g8r",
                "pipeline.opt.ir",
                "--enable-formal-array-alias-analysis=false",
            ],
        )?,
    )?;
    stdout(
        root,
        &[
            &["g8r2gv", "pipeline.g8r", "--strategy=area"][..],
            &map_options,
            &["-o", "staged.pb"],
        ]
        .concat(),
    )?;
    let staged = fs::read(root.join("staged.pb"))?;

    let direct = [&["bx2gv"][..], &bx_options, &map_options].concat();
    let mut file_args = direct.clone();
    file_args.extend(["-o", "direct.pb"]);
    assert!(stdout(root, &file_args)?.is_empty());
    assert_eq!(fs::read(root.join("direct.pb"))?, staged);
    let mut stdout_args = direct.clone();
    stdout_args.push("--netlist-format=pb");
    let output = driver(root, &stdout_args)?;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, staged);
    let netlist = pb::Netlist::decode(staged.as_slice())?;
    let [module] = netlist.modules.as_slice() else {
        anyhow::bail!("expected one mapped module")
    };
    assert_eq!(module.name, "mapped");
    assert_eq!(
        module
            .instances
            .iter()
            .filter(|instance| netlist.interfaces[instance.interface as usize].cell == "DFF")
            .count(),
        2
    );

    let mut async_args = direct;
    async_args.extend(["--reset-asynchronous", "-o", "async.pb"]);
    let output = driver(root, &async_args)?;
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!root.join("async.pb").try_exists()?);
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("asynchronous reset"), "{stderr}");
    Ok(())
}

const MAPPING_CELLS: &str = r#"library(test) {
  cell(BUF) { area: 1; pin(A) { direction: input; }
    pin(Y) { direction: output; function: "A"; } }
  cell(INV) { area: 1; pin(A) { direction: input; }
    pin(Y) { direction: output; function: "!A"; } }
  cell(NAND2) { area: 2; pin(A) { direction: input; } pin(B) { direction: input; }
    pin(Y) { direction: output; function: "!(A & B)"; } }
  cell(DFF) { area: 3; pin(D) { direction: input; } pin(CLK) { direction: input; clock: true; }
    pin(Q) { direction: output; function: "IQ"; }
    ff(IQ,IQN) { clocked_on: "CLK"; next_state: "D"; } }
}"#;

#[test]
fn bx_child_register_uses_parent_clock_despite_linked_port_name() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    fs::write(
        root.join("delay.ir"),
        r#"package cells
block delay(CK: clock, d: bits[1], out: bits[1]) {
  reg q(bits[1])
  d: bits[1] = input_port(name=d, id=1)
  register_write.2: () = register_write(d, register=q, id=2)
  register_read.3: bits[1] = register_read(register=q, id=3)
  out: () = output_port(register_read.3, name=out, id=4)
}"#,
    )?;
    fs::write(
        root.join("parent.bx"),
        r#"extern block delay(clk, d: bool) -> bool;
block parent(clk, x: bool) -> bool {
    let delayed = delay(x);
    delayed
}"#,
    )?;
    fs::write(root.join("cells.lib"), MAPPING_CELLS)?;
    stdout(root, &["lib2proto", "cells.lib", "--output=cells.proto"])?;
    stdout(
        root,
        &[
            "bx2gv",
            "parent.bx",
            "--link-ir=delay.ir",
            "--liberty-proto=cells.proto",
            "-o",
            "parent.pb",
        ],
    )?;
    let netlist = pb::Netlist::decode(fs::read(root.join("parent.pb"))?.as_slice())?;
    let [module] = netlist.modules.as_slice() else {
        anyhow::bail!("expected one flattened module")
    };
    let [flop] = module.instances.as_slice() else {
        anyhow::bail!("expected one mapped register")
    };
    let interface = &netlist.interfaces[flop.interface as usize];
    assert_eq!(interface.cell, "DFF");
    let clock_pin = interface
        .pins
        .iter()
        .position(|pin| pin == "CLK")
        .context("DFF is missing CLK")?;
    let clock_net = flop.nets[clock_pin];
    assert_eq!(module.nets[clock_net as usize].name, "clk");
    assert!(module.ports.iter().any(|port| port.net == clock_net));
    Ok(())
}

/// Check the source projection against the original files and the IR that
/// codegen actually emits. This checks all entries, including ambiguous starts.
fn assert_complete_source_projection(
    root: &Path,
    package: &Package,
    map: &xlsynth_codegen::SourceMap,
) -> Result<()> {
    assert_eq!(map.file_numbers.len(), package.file_table.id_to_path.len());
    for (number, path) in &map.file_numbers {
        assert_eq!(package.file_table.id_to_path.get(number), Some(path));
    }
    for range in &map.sources {
        let source = fs::read_to_string(root.join(&range.file))?;
        assert_eq!(
            source.get(range.start_byte..range.end_byte),
            Some(range.expression.as_str())
        );
        let position = |offset| {
            let prefix = &source[..offset];
            let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
            let column = offset - prefix.rfind('\n').map_or(0, |i| i + 1) + 1;
            (line, column)
        };
        assert_eq!(position(range.start_byte), (range.line, range.column));
        assert_eq!(position(range.end_byte), (range.end_line, range.end_column));
    }

    for signal in &map.signals {
        let block = package
            .get_block(&signal.module)
            .expect("mapped module exists");
        let node = block
            .nodes
            .iter()
            .find(|n| n.text_id == signal.node_id)
            .expect("mapped node exists");
        assert_eq!(signal.positions, node.pos.as_deref().unwrap_or_default());
        // A simple catalog scan is the oracle: include every matching range,
        // once, and no range from a different location or file.
        let expected: Vec<_> = map
            .sources
            .iter()
            .enumerate()
            .filter_map(|(id, range)| {
                signal
                    .positions
                    .iter()
                    .any(|pos| {
                        range.file_number == pos.fileno
                            && map.file_numbers.get(&pos.fileno) == Some(&range.file)
                            && range.line.checked_sub(1) == Some(pos.lineno)
                            && range.column.checked_sub(1) == Some(pos.colno)
                    })
                    .then_some(id)
            })
            .collect();
        assert_eq!(
            signal.source_ids, expected,
            "{} node {}",
            signal.module, signal.node_id
        );
    }

    // No IR node in an emitted module may silently disappear from the map.
    for member in &package.members {
        if let xlsynth_pir::ir::PackageMember::Block(block) = member
            && map.signals.iter().any(|s| s.module == block.name)
        {
            for node in &block.nodes {
                if !matches!(node.payload, NodePayload::Nil) {
                    assert!(
                        map.signals
                            .iter()
                            .any(|s| s.module == block.name && s.node_id == node.text_id),
                        "missing {} node {}",
                        block.name,
                        node.text_id
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn bx_ranges_follow_a_guarded_helper_call_into_emitted_sv() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let helper = r#"pub fn combine(a: bool, b: bool) -> bool {
    // One µop
    let both = a &&
        b;
    both
}
"#;
    let design = r#"use logic;
block latch(clk, en: bool, a: bool, b: bool) -> bool {
    reg pending: bool;
    if en {
        if a {
            pending := logic::combine(a, b);
        }
    }
    pending
}
pub block controller(clk, en: bool, x: bool, y: bool) -> bool {
    let q = latch(en, x, y);
    let w: bool;
    w = q;
    w
}
"#;
    fs::write(root.join("logic.bx"), helper)?;
    fs::write(root.join("design.bx"), design)?;
    // Linked IR can reference file numbers with no declaration. BX must
    // allocate around them so those positions stay unresolved.
    fs::write(
        root.join("linked.ir"),
        r#"package linked
file_number 1 "linked.x"
fn unused(x: bits[1] id=1) -> bits[1] {
  ret n: bits[1] = not(x, id=2, pos=[(0,0,0)])
}
"#,
    )?;
    let plain_ir = stdout(root, &["bx2ir", "design.bx", "--link-ir", "linked.ir"])?;
    let traced_ir = stdout(
        root,
        &[
            "bx2ir",
            "design.bx",
            "--link-ir",
            "linked.ir",
            "--source-map-out",
            "ranges.json",
        ],
    )?;
    let package = Parser::new(&traced_ir)
        .parse_package()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    assert!(!package.file_table.id_to_path.contains_key(&0));
    assert_eq!(package.file_table.id_to_path[&1], "linked.x");
    let codegen_package = xlsynth_codegen::inline_invokes_for_codegen(package, None)?;
    fs::write(root.join("plain.ir"), plain_ir)?;
    // Standard XLS positions work without the optional BX expression catalog.
    let positioned_ir = stdout(
        root,
        &[
            "bx2ir",
            "design.bx",
            "--link-ir",
            "linked.ir",
            "--source-positions",
        ],
    )?;
    assert_eq!(positioned_ir, traced_ir);
    fs::write(root.join("traced.ir"), traced_ir)?;
    stdout(
        root,
        &[
            "block2sv",
            "traced.ir",
            "--source-map-out",
            "positions.json",
        ],
    )?;
    let positioned: xlsynth_codegen::SourceMap =
        serde_json::from_slice(&fs::read(root.join("positions.json"))?)?;
    assert!(positioned.sources.is_empty());
    assert!(
        positioned
            .signals
            .iter()
            .any(|s| s.positions.iter().any(|pos| {
                positioned
                    .file_numbers
                    .get(&pos.fileno)
                    .is_some_and(|path| path == "logic.bx")
            }))
    );
    let sv = |ir, separate, catalog: Option<&str>| {
        let mut args = vec!["block2sv", ir, "--separate-lines", separate];
        if let Some(catalog) = catalog {
            args.extend(["--source-map-in", catalog, "--source-map-out", "sv.json"]);
        }
        stdout(root, &args)
    };
    for separate in ["true", "false"] {
        let plain = sv("plain.ir", separate, None)?;
        let traced = sv("traced.ir", separate, Some("ranges.json"))?;
        assert_eq!(plain, traced);

        let map: xlsynth_codegen::SourceMap =
            serde_json::from_slice(&fs::read(root.join("sv.json"))?)?;
        assert_complete_source_projection(root, &codegen_package, &map)?;
        let signals = &map.signals;
        let ranges = |signal: &xlsynth_codegen::SignalSource| {
            signal
                .source_ids
                .iter()
                .map(|&id| &map.sources[id])
                .collect::<Vec<_>>()
        };
        let helper_signal = signals
            .iter()
            .find(|s| ranges(s).iter().any(|r| r.file == "logic.bx"))
            .unwrap();
        assert_eq!(helper_signal.module, "latch");
        let expr = helper_signal.expression.as_deref().unwrap();
        if separate == "true" {
            assert!(
                traced
                    .lines()
                    .any(|line| line.trim() == format!("assign {expr} = a & b;"))
            );
        } else {
            assert!(traced.contains(expr), "{expr}: {traced}");
        }
        let origins = ranges(helper_signal);
        assert_eq!(origins.len(), 2);
        assert_eq!(origins[0].expression, "logic::combine(a, b)");
        assert_eq!(origins[1].expression, "a &&\n        b");
        assert_eq!(
            (
                origins[1].line,
                origins[1].column,
                origins[1].end_line,
                origins[1].end_column
            ),
            (3, 16, 4, 10)
        );

        // The write includes both guards; the read points at the declaration.
        let pending: Vec<_> = signals
            .iter()
            .filter(|s| s.expression.as_deref() == Some("pending"))
            .map(|s| {
                ranges(s)
                    .iter()
                    .map(|r| r.expression.as_str())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(
            pending,
            [
                vec!["reg pending: bool"],
                vec!["en", "a", "logic::combine(a, b)"]
            ]
        );

        let enable = signals
            .iter()
            .find(|s| {
                s.module == "latch"
                    && s.expression.is_some()
                    && ranges(s)
                        .iter()
                        .map(|r| r.expression.as_str())
                        .eq(["en", "a"])
            })
            .unwrap();
        assert_eq!(
            ranges(enable)
                .iter()
                .map(|r| r.expression.as_str())
                .collect::<Vec<_>>(),
            ["en", "a"]
        );
        let driven = signals
            .iter()
            .find(|s| {
                s.module == "controller" && ranges(s).iter().any(|r| r.expression == "let w: bool")
            })
            .unwrap();
        assert!(ranges(driven).iter().any(|r| r.expression == "q"));

        let wire = signals
            .iter()
            .find(|s| s.module == "controller" && s.expression.as_deref() == Some("q_out"))
            .unwrap();
        assert_eq!(ranges(wire)[0].expression, "latch(en, x, y)");
    }
    // The same design compiled without positions must report unavailable
    // provenance.
    fs::write(root.join("empty.json"), "[]")?;
    sv("plain.ir", "false", Some("empty.json"))?;
    let map: xlsynth_codegen::SourceMap = serde_json::from_slice(&fs::read(root.join("sv.json"))?)?;
    assert!(!map.signals.is_empty());
    assert!(
        map.signals
            .iter()
            .all(|signal| signal.source_ids.is_empty())
    );
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_requires_a_unique_or_explicit_top() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let source = r#"
pub block safe(clk, v: bool, x: bool) -> bool {
    reg q: bool = false;
    q := v && x;
    q
}
pub block leaky(clk, v: bool, x: bool) -> bool {
    reg q: bool = false;
    q := v || x;
    q
}
prove_validity!(safe, { x when v });
prove_validity!(leaky, { x when v });
"#;
    let args = ["bx-prove-validity", "design.bx"];
    let select_safe = ["bx-prove-validity", "design.bx", "--top=safe"];
    for ambiguous in [source.to_owned(), source.replace("pub block", "block")] {
        fs::write(root.join("design.bx"), ambiguous)?;
        let result = driver(root, &args)?;
        assert!(
            !result.status.success() && result.stdout.is_empty(),
            "{result:?}"
        );
        assert!(
            std::str::from_utf8(&result.stderr)?.contains("no unique top block; specify --top"),
            "{result:?}"
        );
        let proved = stdout(root, &select_safe)?;
        assert!(proved.contains("validity safe ... proved"), "{proved}");
    }
    // The unique public block wins even when it is second. An explicit
    // selection overrides it, without checking the other block's contract.
    fs::write(
        root.join("design.bx"),
        source.replace("pub block safe", "block safe"),
    )?;
    let result = driver(root, &args)?;
    assert!(!result.status.success());
    assert!(std::str::from_utf8(&result.stdout)?.contains("validity leaky ... DISPROVED"));
    let proved = stdout(root, &select_safe)?;
    assert!(proved.contains("validity safe ... proved"), "{proved}");
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_checks_observations_from_a_shared_reset() -> Result<()> {
    let directory = tempfile::tempdir()?;
    let root = directory.path();
    let source = r#"
struct Response { valid: bool, data: u8 }
block capture(clk, req: (bool, u8)) -> Response {
    reg valid: bool = false;
    reg data: u8;
    valid := req.0;
    data := req.1;
    Response { valid, data }
}
prove_validity!(capture, { req.1 when req.0, out.data when out.valid });
"#;
    let run = |text: &str| -> Result<Output> {
        fs::write(root.join("capture.bx"), text)?;
        Ok(driver(root, &["bx-prove-validity", "capture.bx"])?)
    };
    let missing = run(source.split_once("prove_validity!").unwrap().0)?;
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("has no prove_validity! rules"),
        "{missing:?}"
    );
    let with_assertion = source.replace(
        "valid := req.0;",
        "valid := req.0; assert!(req.0 == req.0, \"identity\");",
    );
    let good = run(&with_assertion)?;
    assert!(good.status.success(), "{good:?}");
    assert_eq!(
        std::str::from_utf8(&good.stdout)?,
        "validity capture ... proved at k=1\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
    );
    let active_low = driver(
        root,
        &[
            "bx-prove-validity",
            "capture.bx",
            "--top=capture",
            "--reset-active-low",
        ],
    )?;
    assert!(active_low.status.success(), "{active_low:?}");
    assert_eq!(active_low.stdout, good.stdout);
    for (bad, cycle) in [
        (with_assertion.replace("req.0 == req.0", "req.0"), 0),
        (source.replace("valid := req.0", "valid := !req.0"), 1),
        (
            source.replace("valid := req.0", "valid := req.0 || (req.1 == u8:0)"),
            1,
        ),
        (
            source.replace(
                "Response { valid, data }",
                "Response { valid, data: req.1 }",
            ),
            1,
        ),
    ] {
        let result = run(&bad)?;
        assert!(!result.status.success());
        assert!(
            String::from_utf8_lossy(&result.stdout).contains("validity capture ... DISPROVED")
                && String::from_utf8_lossy(&result.stderr).contains(&format!("at cycle {cycle}:"))
                && String::from_utf8_lossy(&result.stderr).contains("left_req=")
                && String::from_utf8_lossy(&result.stderr).contains("right_req="),
            "{result:?}"
        );
    }
    Ok(())
}

#[cfg(feature = "has-bitwuzla")]
enum ValidityOutcome {
    Proved,
    LeakAt(usize),
}

#[cfg(feature = "has-bitwuzla")]
use ValidityOutcome::{LeakAt, Proved};

#[cfg(feature = "has-bitwuzla")]
fn check_validity_case(source: &str, expected: ValidityOutcome) -> Result<()> {
    let directory = tempfile::tempdir()?;
    fs::write(directory.path().join("design.bx"), source)?;
    let result = driver(
        directory.path(),
        &["bx-prove-validity", "design.bx", "--top=design"],
    )?;
    let output = std::str::from_utf8(&result.stdout)?;
    let trace = std::str::from_utf8(&result.stderr)?;
    match expected {
        Proved => assert!(
            result.status.success() && output.contains("validity design ... proved"),
            "{output}{trace}"
        ),
        LeakAt(cycle) => {
            assert!(
                !result.status.success() && output.contains("validity design ... DISPROVED"),
                "{output}{trace}"
            );
            assert!(
                trace.contains(&format!("at cycle {cycle}: property is false")),
                "{trace}"
            );
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_distinguishes_ports_with_the_same_input_guard() -> Result<()> {
    let source = r#"
#[allow(combinational_block)]
pub block design(clk, v: bool, x: bool) -> (bool, bool) {
    (v, x)
}
prove_validity!(design, { out.1 when v, x when v });
"#;
    check_validity_case(source, Proved)?;
    // Without the output mask, the invalid payload is observable.
    check_validity_case(&source.replace("out.1 when v, ", ""), LeakAt(0))?;
    // The mask cannot hide a leak into the first output. Omitting the
    // input rule weakens the proof by forcing both copies of x to agree.
    let leaky = source.replace("(v, x)", "(v || x, x)");
    check_validity_case(&leaky, LeakAt(0))?;
    check_validity_case(&leaky.replace(", x when v", ""), Proved)
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_keeps_enum_siblings_legal_on_the_initial_reset_edge() -> Result<()> {
    let source = r#"
enum Op : u2 { Idle = 0, Run = 3 }
struct Request { op: Op, valid: bool, data: bool }
pub block design(clk, req: Request) -> bool {
    reg started: bool = false;
    reg saved: bool;
    let reserved = req.op != Op::Idle && req.op != Op::Run;
    saved := req.data && (req.valid || reserved);
    started := true;
    !started && saved
}
prove_validity!(design, { req.data when req.valid });
"#;
    // Only the unreset register's load on the reset edge can be observed.
    check_validity_case(source, Proved)?;
    check_validity_case(
        &source.replace(
            "req.op != Op::Idle && req.op != Op::Run",
            "req.op == Op::Run",
        ),
        LeakAt(0),
    )
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_allows_undeclared_enum_bits_only_in_invalid_payloads() -> Result<()> {
    let source = r#"
enum Op : u2 { Idle = 0, Run = 3 }
pub block design(clk, valid: bool, ops: Op[2]) -> bool {
    let op = ops[u32:1];
    let reserved = op != Op::Idle && op != Op::Run;
    if valid { assert!(!reserved, "valid_encoding"); }
    valid && reserved
}
prove_validity!(design, { ops when valid });
"#;
    check_validity_case(source, Proved)?;
    // Only an undeclared encoding with valid low can expose this leak.
    check_validity_case(&source.replace("valid && reserved", "reserved"), LeakAt(0))
}

#[test]
fn validity_checks_stale_outputs_through_helper_calls() -> Result<()> {
    let block = r#"
fn pass(x: bool) -> bool { x }
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := true;
    if load { saved := x; }
    (pass(ready), pass(saved))
}
"#;
    check_port_contract(block)
}

/// Wiring is not a declaration. Both sidecars contain just the ports, and
/// a difference in the power-up payload can still reveal a reachable bug.
fn check_port_contract(block: &str) -> Result<()> {
    let rules = "prove_validity!(design, { x when load, out.1 when out.0 });";
    let (package, _) = emit_with_validity(block, rules)?;
    let design = package.get_top_block().context("missing design")?;
    let [input, output] = design.validity.as_slice() else {
        anyhow::bail!("expected only the two declared port rules");
    };
    assert_eq!(input.data.kind, SignalKind::Input);
    assert_eq!(output.data.kind, SignalKind::Output);
    #[cfg(feature = "has-bitwuzla")]
    {
        let source = format!("{block}{rules}");
        check_validity_case(&source, LeakAt(1))?;
        check_validity_case(&source.replace("ready := true", "ready := load"), Proved)?;
    }
    Ok(())
}

#[test]
fn validity_checks_stale_outputs_through_a_masked_payload() -> Result<()> {
    let block = r#"
pub block design(clk, load: bool, x: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := true;
    if load { saved := x; }
    (ready, (saved && x) || (saved && !x))
}
"#;
    check_port_contract(block)
}

#[test]
fn validity_checks_a_gated_comparison_without_adding_register_guards() -> Result<()> {
    let block = r#"
pub block design(clk, load: bool, x: u8, y: u8) -> (bool, bool) {
    reg ready: bool = false;
    reg left: u8;
    reg right: u8;
    ready := load;
    if load { left := x; right := y; }
    (ready, left == right)
}
"#;
    let rules = r#"
prove_validity!(design, {
    x when load,
    y when load,
    out.1 when out.0,
});
"#;
    let (package, _) = emit_with_validity(block, rules)?;
    let design = package.get_top_block().context("missing design")?;
    let [left, right, output] = design.validity.as_slice() else {
        anyhow::bail!("expected only the three declared port rules");
    };
    assert_eq!(left.data.name, "x");
    assert_eq!(right.data.name, "y");
    assert_eq!(output.data.kind, SignalKind::Output);
    #[cfg(feature = "has-bitwuzla")]
    {
        let source = format!("{block}{rules}");
        check_validity_case(&source, Proved)?;
        // Resetting ready high can expose stale operands without a load.
        check_validity_case(&source.replace("= false;", "= true;"), LeakAt(0))?;
    }
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_checks_uncovered_operands_instead_of_assuming_equality() -> Result<()> {
    let source = r#"
pub block design(clk, load: bool, x: bool, y: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg a: bool;
    reg b: bool;
    ready := true;
    if load { a := x; b := y; }
    (ready, a != b)
}
prove_validity!(design, { out.1 when out.0 });
"#;
    check_validity_case(source, LeakAt(1))?;
    check_validity_case(&source.replace("ready := true", "ready := load"), Proved)
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_reports_a_false_state_lemma_even_when_the_ports_agree() -> Result<()> {
    let block = r#"struct Response { ready: bool, data: u8 }
pub block design(clk, v: bool, x: u8) -> Response {
    reg ready: bool = true;
    reg armed: bool = false;
    reg data: u8;
    ready := v;
    armed := true;
    data := x;
    Response { ready: ready && armed, data }
}
"#;
    let rules = r#"prove_validity!(design, {
    x when v,
    out.data when out.ready,
});
"#;
    // On reset ready is set, but data can capture an invalid x. Only
    // the output's armed bit masks that first sample.
    let source = format!("{block}{rules}");
    check_validity_case(&source, Proved)?;
    check_validity_case(
        &source.replace("ready && armed", "ready || armed"),
        LeakAt(0),
    )?;

    // Asking to prove the state lemma explicitly must report its BX
    // spelling and location, not the uniquified physical register names.
    let declared = source.replace("x when v", "state data when ready, x when v");
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("design.bx"), declared)?;
    let bad = driver(dir.path(), &["bx-prove-validity", "design.bx"])?;
    assert!(!bad.status.success(), "{bad:?}");
    let trace = std::str::from_utf8(&bad.stderr)?;
    assert!(trace.contains("design.bx:12:5:"), "{trace}");
    assert!(
        trace.contains("at cycle 0: lemma 'state data when ready' is false"),
        "{trace}"
    );
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_observes_resetless_power_up_only_through_the_ports() -> Result<()> {
    let source = r#"
pub block design(clk, v: bool, x: u8) -> u8 {
    reg old: u8;
    old := x;
    if v { x } else { old }
}
prove_validity!(design, { x when v, out when v });
"#;
    // The two old values can differ, but are never observed. Selecting the
    // old value even once when v is high exposes independent power-up bits.
    check_validity_case(source, Proved)?;
    check_validity_case(&source.replace("if v", "if !v"), LeakAt(0))
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_constrains_inputs_even_on_the_initial_reset_edge() -> Result<()> {
    let source = r#"
pub block design(clk, v: bool, x: u8) -> (bool, u8) {
    reg ready: bool = true;
    reg saved: u8;
    ready := v;
    saved := x;
    (ready, saved)
}
prove_validity!(design, { out.1 when out.0 });
"#;
    // Reset sets ready and captures a shared x into the unreset register.
    check_validity_case(source, Proved)?;
    // Either permitting distinct x on that edge or letting saved hold an
    // independent power-up value can expose a mismatch at cycle zero.
    check_validity_case(
        &source.replace("out.1 when out.0", "x when v, out.1 when out.0"),
        LeakAt(0),
    )?;
    check_validity_case(
        &source.replace("saved := x;", "if v { saved := x; }"),
        LeakAt(0),
    )
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_state_lemma_checks_the_guard_even_for_equal_payloads() -> Result<()> {
    let block = r#"
pub block design(clk, v: bool, x: bool) -> bool {
    reg item: (bool, bool) = (false, false);
    item := (v, x);
    if v { x } else { item.1 }
}
"#;
    let ports = "prove_validity!(design, { x when v, out when v });";
    let declared = ports.replace("x when v", "state item.1 when item.0, x when v");
    emit_with_validity(block, &declared)?;
    check_validity_case(&format!("{block}{declared}"), Proved)?;
    let broken = block.replace("item := (v, x)", "item := (x, false)");
    check_validity_case(&format!("{broken}{ports}"), Proved)?;
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("design.bx"), format!("{broken}{declared}"))?;
    let bad = driver(dir.path(), &["bx-prove-validity", "design.bx"])?;
    assert!(!bad.status.success(), "{bad:?}");
    let trace = std::str::from_utf8(&bad.stderr)?;
    assert!(
        trace.contains("at cycle 1: lemma 'state item.1 when item.0' is false"),
        "{trace}"
    );
    // Flattening keeps the child's metadata, but its false lemma is not
    // an obligation or an assumption of the selected parent.
    let child = format!("{broken}{declared}").replace("design", "child");
    let parent = r#"
pub block design(clk, v: bool, x: bool) -> bool {
    let result = child(v, x);
    result
}
"#;
    check_validity_case(&format!("{child}{parent}{ports}"), Proved)
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_induction_can_exclude_an_unreachable_cycle() -> Result<()> {
    let source = r#"
pub block design(clk, v: bool, x: bool) -> (bool, bool) {
    reg ready: bool = false;
    reg saved: bool;
    ready := ready;
    saved := x;
    (ready, saved)
}
prove_validity!(design, { x when v, out.1 when out.0 });
"#;
    // With ready high the equal copies can alternate saved forever,
    // then diverge on an invalid x. Reset cannot reach that loop. There
    // are only two different agreeing pairs with ready high.
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("design.bx"), source)?;
    let result = driver(
        dir.path(),
        &["bx-prove-validity", "design.bx", "--max-depth=3"],
    )?;
    assert!(result.status.success(), "{result:?}");
    assert!(std::str::from_utf8(&result.stdout)?.contains("... proved at k=3"));
    check_validity_case(
        &source.replace("ready := ready", "ready := ready || !v"),
        LeakAt(1),
    )
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_distinguishes_an_open_step_from_a_reachable_replay_leak() -> Result<()> {
    let source = r#"
pub block replay(clk, v: bool, again: bool, x: u8) -> (bool, u8) {
    reg ready: bool = false;
    reg pending: bool = false;
    reg saved: u8;
    ready := v || pending;
    pending := v && again;
    if v || !pending { saved := x; }
    (ready, saved)
}
prove_validity!(replay, { x when v, out.1 when out.0 });
"#;
    let dir = tempfile::tempdir()?;
    for active_low in [false, true] {
        let run = |text: &str, options: &[&str]| -> Result<Output> {
            fs::write(dir.path().join("replay.bx"), text)?;
            let mut args = vec!["bx-prove-validity", "replay.bx"];
            args.extend_from_slice(options);
            if active_low {
                args.push("--reset-active-low");
            }
            Ok(driver(dir.path(), &args)?)
        };
        // An arbitrary pair can have pending && !ready. No initialized
        // trajectory can reach it. The first open step is NOT a failure.
        let open = run(source, &["--max-depth=1"])?;
        assert!(!open.status.success(), "{open:?}");
        assert!(std::str::from_utf8(&open.stdout)?.contains("... INCONCLUSIVE"));
        assert!(std::str::from_utf8(&open.stderr)?.contains("step remains open at k=1"));
        let good = run(source, &[])?;
        assert!(good.status.success(), "{good:?}");
        assert_eq!(
            std::str::from_utf8(&good.stdout)?,
            "validity replay ... proved at k=2\n1 proved; 0 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
        );

        // Accepting a replay request on an invalid input makes the same
        // failure reachable, but only after two sampled edges.
        let broken = source.replace("v && again", "again");
        let bounded = run(&broken, &["--mode=bmc", "--max-depth=2"])?;
        assert!(bounded.status.success(), "{bounded:?}");
        assert_eq!(
            std::str::from_utf8(&bounded.stdout)?,
            "validity replay ... passed 2 bounded cycles\n0 proved; 1 bounded; 0 disproved; 0 inconclusive; 0 errors\n"
        );
        for mode in ["--mode=induction", "--mode=bmc"] {
            let bad = run(&broken, &[mode, "--max-depth=3"])?;
            assert!(!bad.status.success(), "{bad:?}");
            assert!(std::str::from_utf8(&bad.stdout)?.contains("... DISPROVED"));
            let trace = std::str::from_utf8(&bad.stderr)?;
            assert!(trace.contains("at cycle 2: property is false"), "{trace}");
            // BX traces print logical assertion, not the physical reset level.
            assert!(
                trace
                    .lines()
                    .any(|line| line.contains("initial reset edge:")
                        && line.ends_with("rst=true]")),
                "{trace}"
            );
        }
        let uninitialized = run(&source.replace(" = false;", ";"), &[])?;
        let trace = std::str::from_utf8(&uninitialized.stderr)?;
        assert!(!uninitialized.status.success(), "{uninitialized:?}");
        assert!(trace.contains("at cycle 0: property is false"), "{trace}");
        assert!(!trace.contains("initial reset edge:"), "{trace}");
    }
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_can_use_a_checked_state_lemma_for_a_stalled_output() -> Result<()> {
    let block = r#"
pub block design(clk, advance: bool, v: bool, x: u8) -> (bool, u8) {
    reg ready: bool = false;
    reg saved: u8;
    if advance { ready := v; }
    if advance && v { saved := x; }
    (ready && advance, saved)
}
"#;
    let ports = "prove_validity!(design, { x when v, out.1 when out.0 });";
    let declared = ports.replace("x when v", "state saved when ready, x when v");
    let dir = tempfile::tempdir()?;
    let run = |text: String, depth: &str| -> Result<Output> {
        fs::write(dir.path().join("design.bx"), text)?;
        Ok(driver(
            dir.path(),
            &["bx-prove-validity", "design.bx", "--max-depth", depth],
        )?)
    };
    // A stall can hide an inconsistent pair for the previous sample.
    let open = run(format!("{block}{ports}"), "1")?;
    assert!(!open.status.success(), "{open:?}");
    assert!(std::str::from_utf8(&open.stdout)?.contains("... INCONCLUSIVE"));
    let proved = run(format!("{block}{declared}"), "1")?;
    assert!(proved.status.success(), "{proved:?}");
    assert!(std::str::from_utf8(&proved.stdout)?.contains("... proved at k=1"));
    // Even coincident enables must not silently add a state lemma.
    let same_enable = block.replace("advance && v", "advance");
    let shallow = run(format!("{same_enable}{ports}"), "1")?;
    assert!(!shallow.status.success(), "{shallow:?}");
    assert_eq!(shallow.stdout, open.stdout);
    let deeper = run(format!("{same_enable}{ports}"), "2")?;
    assert!(deeper.status.success(), "{deeper:?}");
    assert!(std::str::from_utf8(&deeper.stdout)?.contains("... proved at k=2"));
    // A false lemma must not exclude an actual failure from the base.
    let bad_enable = block.replace("advance && v", "advance && !v");
    let broken = run(format!("{bad_enable}{declared}"), "2")?;
    assert!(!broken.status.success(), "{broken:?}");
    assert!(std::str::from_utf8(&broken.stdout)?.contains("... DISPROVED"));
    assert!(
        std::str::from_utf8(&broken.stderr)?.contains("lemma 'state saved when ready' is false")
    );
    Ok(())
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_checks_a_delayed_accumulator_from_the_input_contract_alone() -> Result<()> {
    let source = r#"
pub block design(clk, valid_in: bool, data_in: u8) -> u8 {
    reg pending: bool = false;
    reg payload_q: u8;
    reg total: u8 = u8:0;
    pending := valid_in;
    payload_q := data_in + u8:1;
    if pending { total := total + payload_q; }
    total
}
prove_validity!(design, { data_in when valid_in });
"#;
    check_validity_case(source, Proved)?;
    check_validity_case(&source.replace("if pending", "if !pending"), LeakAt(1))?;
    check_validity_case(
        &source.replace("pending := valid_in", "pending := !valid_in"),
        LeakAt(2),
    )
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_tracks_each_nested_stage_through_bubbles() -> Result<()> {
    let source = r#"
block hold(clk, item: (bool, u8)) -> (bool, u8) {
    reg saved: (bool, u8);
    saved := item;
    saved
}
prove_validity!(hold, {
    item.1 when item.0,
    out.1 when out.0,
    state saved.1 when saved.0,
});

block pipeline(clk, item: (bool, u8)) -> (bool, u8) {
    let first = hold(item);
    let second = hold(first);
    second
}

pub block design(clk, item: (bool, u8)) -> (bool, u8) {
    let result = pipeline(item);
    result
}
"#;
    // Imported register guards must not substitute for a top-level contract.
    let directory = tempfile::tempdir()?;
    fs::write(directory.path().join("design.bx"), source)?;
    let missing = driver(
        directory.path(),
        &["bx-prove-validity", "design.bx", "--top=design"],
    )?;
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("has no prove_validity! rules"),
        "{missing:?}"
    );
    let contract =
        format!("{source}prove_validity!(design, {{ item.1 when item.0, out.1 when out.0 }});");
    // Neither copy can rely on an uninitialized valid bit. Resetting the
    // stages makes induction possible without changing the port rules.
    check_validity_case(&contract, LeakAt(0))?;
    let initialized = contract.replace(
        "reg saved: (bool, u8);",
        "reg saved: (bool, u8) = (false, u8:0);",
    );
    check_validity_case(&initialized, Proved)?;
    // A child declaration cannot mask the parent's unguarded output.
    check_validity_case(
        &initialized.replace("item.0, out.1 when out.0", "item.0"),
        LeakAt(2),
    )
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_rejects_stale_child_data_becoming_valid_without_a_load() -> Result<()> {
    // Inputs always agree. Only the invalid child's old data can differ.
    check_validity_case(
        r#"
block hold(clk, load: bool, x: u8) -> (bool, u8) {
    reg valid: bool = false;
    reg data: u8;
    valid := true;
    if load { data := x; }
    (valid, data)
}
prove_validity!(hold, { out.1 when out.0 });

pub block design(clk, load: bool, x: u8) -> (bool, u8) {
    let result = hold(load, x);
    result
}
prove_validity!(design, { out.1 when out.0 });
"#,
        LeakAt(1),
    )
}

#[test]
#[cfg(feature = "has-bitwuzla")]
fn validity_rejects_invalid_input_corrupting_an_unguarded_accumulator() -> Result<()> {
    // Both outputs initially agree. The invalid update leaks one cycle later.
    check_validity_case(
        r#"
pub block design(clk, valid: bool, data: u8) -> u8 {
    reg total: u8 = u8:0;
    total := if valid { total } else { total + data };
    total
}
prove_validity!(design, { data when valid });
"#,
        LeakAt(1),
    )
}
